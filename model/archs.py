"""CNN-arkitekturer for brannsegmentering, fra grunne til dype, til sammenligning av F1 mot Jetson-latens.

Alle tar (B, 13, 128, 128) standardiserte bånd inn og gir (B, 1, 128, 128) logit per piksel ut, så
trening og evaluering (server/cloudscout.py), eksport (edge/export_onnx.py) og målingen på Jetson
(edge/run_pipeline.py) virker uendret for alle. Bare operasjoner TensorRT 8.2 støtter: Conv (også
depthwise), ConvTranspose, MaxPool, BatchNorm, ReLU, Add og Concat.

Importeres uten sideeffekter (cloudscout.py trener ved import, så modellene bor her):
    sys.path.insert(0, "..");  from archs import build, count_macs
    model = build("unet")                    # eller build("cloudscout", depth=4), build("mobilenet_unet", width=0.5)

| ARCH            | Idé                                                                     |
|-----------------|-------------------------------------------------------------------------|
| fcn_shallow     | to 3x3-konvolusjoner uten nedskalering: minste fornuftige nett          |
| cloudscout      | encoder–decoder fra Φ-Sat-1 (Giuffrida et al. 2021), `depth` nivåer     |
|                 | (`width` ganger kanaltallene, f.eks. 0.5 eller 2)                       |
| cloudscout_wide | cloudscout med 4x så mange kanaler                                      |
| mobilenet_unet  | MobileNetV2-blokker (depthwise-separable) i encoderen, lett decoder     |
|                 | (`width` = breddemultiplikatoren α fra MobileNetV2)                     |
| unet            | klassisk U-Net (Ronneberger et al. 2015), 64-512 kanaler, BatchNorm     |
| resnet_unet     | ResNet-18-encoder (fra bunnen, 13 bånd inn) med U-Net-decoder           |
|                 | (`width` ganger kanaltallene også for unet og resnet_unet)              |
| dilated_fcn     | kontekstnett (Yu & Koltun 2016): dilaterte 3x3 på 64 x 64, ingen pooling |
| mobilenet_aspp  | MobileNetV2-encoder til 16 x 16 + ASPP (DeepLabv3, Chen et al. 2017)    |
|                 | i stedet for siste nedskalering, lett U-Net-decoder                     |

Dilatert Conv er også trygt i TensorRT 8.2 (bare `dilations`-attributtet på Conv i ONNX).
"""

import torch
import torch.nn as nn

N_BANDS = 13


# --- CloudScout (flyttet uendret fra server/cloudscout.py; navnene på lagene må stå, ellers passer ikke
# gamle vekter som cloudscout_best_d4_s0.pt) ---
class CloudScout(nn.Module):
    """Encoder–decoder med `depth` nedskaleringsnivåer; depth=3 er nettverket fra artikkelen.

    Ned: 3x3-konvolusjon per nivå (16, 32, 64, og 64 for ekstra nivåer) med max-pooling mellom.
    Opp: transponert konvolusjon og konkatenering med encoderlaget av samme størrelse.
    `width` ganger alle kanaltall (cloudscout_wide = 4).
    """

    def __init__(self, depth=3, width=1):
        super().__init__()
        widths = [max(1, round(c * width)) for c in ([16, 32] + [64] * depth)[:depth]]
        self.pool = nn.MaxPool2d(2)
        self.enc = nn.ModuleList(nn.Conv2d(c_in, c_out, 3, padding=1)
                                 for c_in, c_out in zip([N_BANDS] + widths[:-1], widths))
        self.bottom = nn.Conv2d(widths[-1], widths[-1], 3, padding=1)
        self.up = nn.ModuleList(nn.ConvTranspose2d(c, c, 2, stride=2) for c in widths)
        self.dec = nn.ModuleList(nn.Conv2d(2 * c, widths[max(i - 1, 0)], 3, padding=1) for i, c in enumerate(widths))
        self.out = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, conv in enumerate(self.enc):                      # 128 -> 64 -> 32 ved depth=3
            x = torch.relu(conv(x if i == 0 else self.pool(x)))
            skips.append(x)
        x = torch.relu(self.bottom(self.pool(x)))                # flaskehals (16 x 16 ved 128 px og depth=3)
        for i in reversed(range(len(skips))):
            x = torch.relu(self.up[i](x))
            x = torch.relu(self.dec[i](torch.cat([x, skips[i]], dim=1)))   # konkatenering med encoderlaget
        return self.out(x)                                       # logit per piksel


class FCNShallow(nn.Module):
    """To 3x3-konvolusjoner (16 kanaler) og 1x1 ut, full oppløsning hele veien. Reseptivt felt 5 px."""

    def __init__(self, width=16):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(N_BANDS, width, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(width, 1, 1))

    def forward(self, x):
        return self.net(x)


# --- Byggeklosser ---
def conv_bn(c_in, c_out, k=3, stride=1, groups=1, act=True, dilation=1):
    layers = [nn.Conv2d(c_in, c_out, k, stride, dilation * (k // 2), dilation, groups=groups, bias=False),
              nn.BatchNorm2d(c_out)]
    return nn.Sequential(*layers, nn.ReLU()) if act else nn.Sequential(*layers)


class DoubleConv(nn.Sequential):
    """(3x3-konvolusjon, BatchNorm, ReLU) x 2, som i U-Net."""

    def __init__(self, c_in, c_out):
        super().__init__(conv_bn(c_in, c_out), conv_bn(c_out, c_out))


class UpBlock(nn.Module):
    """Transponert konvolusjon (x2), konkatenering med skip-laget, så `block(c_up + c_skip, c_out)`."""

    def __init__(self, c_in, c_skip, c_out, block=DoubleConv):
        super().__init__()
        self.up = nn.ConvTranspose2d(c_in, c_in // 2, 2, stride=2)
        self.conv = block(c_in // 2 + c_skip, c_out)

    def forward(self, x, skip):
        return self.conv(torch.cat([self.up(x), skip], dim=1))


# --- U-Net ---
class UNet(nn.Module):
    """Klassisk U-Net med `depth` nedskaleringer. Flaskehalsen holdes på widths[-1] kanaler (ikke dobbelt),
    så 64-128-256-512 gir ~18,9 M parametre i stedet for 31 M."""

    def __init__(self, widths=(64, 128, 256, 512), width=1.0):
        super().__init__()
        widths = tuple(max(8, round(c * width)) for c in widths)
        self.pool = nn.MaxPool2d(2)
        self.enc = nn.ModuleList(DoubleConv(c_in, c_out) for c_in, c_out in zip((N_BANDS,) + widths[:-1], widths))
        self.bottom = DoubleConv(widths[-1], widths[-1])
        ups, c = [], widths[-1]
        for c_skip in reversed(widths):
            ups.append(UpBlock(c, c_skip, c_skip))
            c = c_skip
        self.ups = nn.ModuleList(ups)
        self.out = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, enc in enumerate(self.enc):                       # 128, 64, 32, 16
            x = enc(x if i == 0 else self.pool(x))
            skips.append(x)
        x = self.bottom(self.pool(x))                            # 8 x 8
        for up, skip in zip(self.ups, reversed(skips)):
            x = up(x, skip)
        return self.out(x)


# --- MobileNetV2-encoder ---
class InvertedResidual(nn.Module):
    """MobileNetV2-blokk: 1x1 utvidelse (x t), 3x3 depthwise, 1x1 projeksjon; residual når formen er lik.
    ReLU i stedet for ReLU6 (blir Clip i ONNX; ReLU er det tryggeste for TensorRT 8.2)."""

    def __init__(self, c_in, c_out, stride, t=6):
        super().__init__()
        hidden = c_in * t
        layers = [conv_bn(c_in, hidden, 1)] if t != 1 else []
        layers += [conv_bn(hidden, hidden, 3, stride, groups=hidden), conv_bn(hidden, c_out, 1, act=False)]
        self.block = nn.Sequential(*layers)
        self.residual = stride == 1 and c_in == c_out

    def forward(self, x):
        return x + self.block(x) if self.residual else self.block(x)


class SepConv(nn.Sequential):
    """Depthwise-separable konvolusjon: 3x3 depthwise + 1x1 pointwise (lett decoder-blokk)."""

    def __init__(self, c_in, c_out):
        super().__init__(conv_bn(c_in, c_in, 3, groups=c_in), conv_bn(c_in, c_out, 1))


def mobilenet_ch(width):
    """Kanaltall ganget med α, rundet til multiplum av 8 som _make_divisible i MobileNetV2."""
    return lambda c: max(8, int(c * width + 4) // 8 * 8)


def mobilenet_encoder(cfg, width):
    """Stamme (3x3, stride 1) og MobileNetV2-stadier etter `cfg` = [(t, kanaler, blokker, stride), ...]."""
    ch = mobilenet_ch(width)
    stem, stages, c = conv_bn(N_BANDS, ch(32)), [], ch(32)
    for t, c_out, n, s in cfg:
        c_out = ch(c_out)
        stages.append(nn.Sequential(*(InvertedResidual(c if i == 0 else c_out, c_out, s if i == 0 else 1, t)
                                      for i in range(n))))
        c = c_out
    return stem, nn.ModuleList(stages)


class MobileNetUNet(nn.Module):
    """MobileNetV2-encoder (stegene fra artikkelen til og med 160 kanaler) og U-Net-decoder med SepConv.

    Stammen har stride 1 (ikke 2 som i MobileNetV2), så første skip-lag har full oppløsning og vi ikke
    mister de minste brannene: 128 (16) -> 64 (24) -> 32 (32) -> 16 (64, 96) -> 8 (160).
    """

    # (t, kanaler, antall blokker, stride) som i MobileNetV2 tabell 2
    CFG = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2)]

    def __init__(self, width=1.0):
        super().__init__()
        c16, c24, c32, c96, c160 = (mobilenet_ch(width)(c) for c in (16, 24, 32, 96, 160))
        self.stem, self.stages = mobilenet_encoder(self.CFG, width)
        # skip-lag: utgangen av stadium 0 (16 @ 128), 1 (24 @ 64), 2 (32 @ 32), 4 (96 @ 16)
        self.skip_ids = (0, 1, 2, 4)
        self.ups = nn.ModuleList([UpBlock(c160, c96, c96, SepConv), UpBlock(c96, c32, c32, SepConv),
                                  UpBlock(c32, c24, c24, SepConv), UpBlock(c24, c16, c16, SepConv)])
        self.out = nn.Conv2d(c16, 1, 1)

    def forward(self, x):
        x, skips = self.stem(x), []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i in self.skip_ids:
                skips.append(x)
        for up, skip in zip(self.ups, reversed(skips)):
            x = up(x, skip)
        return self.out(x)


class ASPP(nn.Module):
    """Atrous spatial pyramid pooling (DeepLabv3) uten global-pooling-grenen: 1x1 og dilaterte 3x3 i parallell,
    konkatenert og projisert med 1x1. Ser flere skalaer på én gang uten å nedskalere mer."""

    def __init__(self, c_in, c_out, rates=(2, 4, 6)):
        super().__init__()
        self.branches = nn.ModuleList([conv_bn(c_in, c_out, 1)] +
                                      [conv_bn(c_in, c_out, 3, dilation=r) for r in rates])
        self.project = conv_bn(c_out * (1 + len(rates)), c_out, 1)

    def forward(self, x):
        return self.project(torch.cat([b(x) for b in self.branches], dim=1))


class MobileNetASPP(nn.Module):
    """MobileNetV2-encoder til og med 96 kanaler @ 16 x 16 (siste nedskalering til 8 x 8 droppet), ASPP der,
    og samme lette decoder som MobileNetUNet: 16 (ASPP) -> 32 -> 64 -> 128 med skip fra encoderen."""

    CFG = MobileNetUNet.CFG[:5]

    def __init__(self, width=1.0):
        super().__init__()
        c16, c24, c32, c96 = (mobilenet_ch(width)(c) for c in (16, 24, 32, 96))
        self.stem, self.stages = mobilenet_encoder(self.CFG, width)
        self.aspp = ASPP(c96, c96)
        self.ups = nn.ModuleList([UpBlock(c96, c32, c32, SepConv), UpBlock(c32, c24, c24, SepConv),
                                  UpBlock(c24, c16, c16, SepConv)])
        self.out = nn.Conv2d(c16, 1, 1)

    def forward(self, x):
        x, skips = self.stem(x), []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i in (0, 1, 2):                                   # 16 @ 128, 24 @ 64, 32 @ 32
                skips.append(x)
        x = self.aspp(x)                                         # 96 @ 16
        for up, skip in zip(self.ups, reversed(skips)):
            x = up(x, skip)
        return self.out(x)


class DilatedFCN(nn.Module):
    """Kontekstnett (Yu & Koltun 2016): én nedskalering til 64 x 64, så dilaterte 3x3-konvolusjoner med
    dilatasjon 1, 2, 4, 8, 16, 1 uten pooling. Reseptivt felt ~130 px (hele patchen) uten å miste mer enn 2x
    oppløsning; ett skip fra full oppløsning i decoderen. Motsatsen til U-Net: kontekst via dilatasjon, ikke nedskalering."""

    DILATIONS = (1, 2, 4, 8, 16, 1)

    def __init__(self, width=1.0):
        super().__init__()
        c = max(8, round(32 * width))
        self.stem = conv_bn(N_BANDS, c // 2)                     # 128 x 128, skip
        self.down = conv_bn(c // 2, c, stride=2)                 # 64 x 64
        self.context = nn.Sequential(*(conv_bn(c, c, dilation=d) for d in self.DILATIONS))
        self.up = UpBlock(c, c // 2, c // 2)
        self.out = nn.Conv2d(c // 2, 1, 1)

    def forward(self, x):
        s = self.stem(x)
        return self.out(self.up(self.context(self.down(s)), s))


# --- ResNet-18-encoder ---
class BasicBlock(nn.Module):
    """ResNet BasicBlock: to 3x3-konvolusjoner med snarvei (1x1 når formen endres)."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.body = nn.Sequential(conv_bn(c_in, c_out, 3, stride), conv_bn(c_out, c_out, act=False))
        self.short = (nn.Identity() if stride == 1 and c_in == c_out
                      else conv_bn(c_in, c_out, 1, stride, act=False))

    def forward(self, x):
        return torch.relu(self.body(x) + self.short(x))


class ResNetUNet(nn.Module):
    """ResNet-18 (2-2-2-2 BasicBlocks, 64-512 kanaler) trent fra bunnen, med U-Net-decoder.

    ImageNet-vekter brukes ikke: de har 3 bånd inn, vi har 13. Stammen er 3x3 med stride 1 fulgt av
    max-pooling (ikke 7x7/2 + pool som originalen), så 128 px blir 64 -> 32 -> 16 -> 8 i lag 1-4.
    """

    def __init__(self, widths=(64, 128, 256, 512), width=1.0):
        super().__init__()
        widths = w0, w1, w2, w3 = tuple(max(8, round(c * width)) for c in widths)
        self.stem = conv_bn(N_BANDS, widths[0])                  # 128 x 128, skip 0
        self.pool = nn.MaxPool2d(2)
        layers, c = [], widths[0]
        for i, w in enumerate(widths):
            stride = 1 if i == 0 else 2
            layers.append(nn.Sequential(BasicBlock(c, w, stride), BasicBlock(w, w)))
            c = w
        self.layers = nn.ModuleList(layers)                      # 64, 32, 16, 8
        self.ups = nn.ModuleList([UpBlock(w3, w2, w2), UpBlock(w2, w1, w1),
                                  UpBlock(w1, w0, w0), UpBlock(w0, w0, w0 // 2)])
        self.out = nn.Conv2d(w0 // 2, 1, 1)

    def forward(self, x):
        x = self.stem(x)
        skips = [x]
        x = self.pool(x)
        for layer in self.layers:
            x = layer(x)
            skips.append(x)
        skips.pop()                                              # siste lag er flaskehalsen, ikke et skip
        for up, skip in zip(self.ups, reversed(skips)):
            x = up(x, skip)
        return self.out(x)


ARCHS = ("fcn_shallow", "cloudscout", "cloudscout_wide", "mobilenet_unet", "unet", "resnet_unet", "dilated_fcn",
         "mobilenet_aspp")


def build(arch="cloudscout", depth=3, width=1.0):
    """Lager modellen `arch`; `depth` gjelder bare cloudscout*, `width` alle unntatt fcn_shallow."""
    if arch == "cloudscout":
        return CloudScout(depth, width)
    if arch == "cloudscout_wide":
        return CloudScout(depth, width=4 * width)
    if arch == "fcn_shallow":
        if width != 1:
            raise ValueError("WIDTH gjelder ikke fcn_shallow")
        return FCNShallow()
    nets = {"mobilenet_unet": MobileNetUNet, "unet": UNet, "resnet_unet": ResNetUNet, "dilated_fcn": DilatedFCN,
            "mobilenet_aspp": MobileNetASPP}
    if arch not in nets:
        raise ValueError(f"ukjent ARCH {arch!r}; velg en av {', '.join(ARCHS)}")
    return nets[arch](width=width)


def label(arch, depth=3, width=1.0):
    """Kort navn til figurer og tabeller, f.eks. 'cloudscout d4', 'mobilenet_unet w0.5' eller 'unet'."""
    name = f"{arch} d{depth}" if arch.startswith("cloudscout") else arch
    return name + (f" w{width:g}" if width != 1 else "")


def count_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def count_macs(model, size=128):
    """Multiply-accumulates for én patch (13 x size x size), talt fra Conv- og ConvTranspose-lagene.
    BatchNorm, ReLU og pooling er ikke med (de er få prosent, og BatchNorm foldes inn i TensorRT)."""
    macs = []

    def hook(m, inp, out):
        kk = m.kernel_size[0] * m.kernel_size[1]
        if isinstance(m, nn.ConvTranspose2d):                    # hver inn-verdi sprer seg til kk * c_out/g ut-verdier
            macs.append(inp[0].numel() * kk * m.out_channels // m.groups)
        else:                                                    # hver ut-verdi samler kk * c_in/g inn-verdier
            macs.append(out.numel() * kk * m.in_channels // m.groups)

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d))]
    was_training = model.training
    model.eval()
    model(torch.zeros(1, N_BANDS, size, size, device=next(model.parameters()).device))
    model.train(was_training)
    for h in hs:
        h.remove()
    return int(sum(macs))
