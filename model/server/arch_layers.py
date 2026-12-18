"""Lag-for-lag-oversikt over CNN-arkitekturene i archs.py, til tabellen i vedlegget (07_appendix.typ).

Bygger hver arkitektur (grunnbredde), sender én tom 13 x 128 x 128-patch gjennom og registrerer hver
enhet i den rekkefølgen den kjøres: type, kjerne, stride og utgangsform. En enhet er en hel blokk der
archs.py har en (DoubleConv, InvertedResidual, BasicBlock, SepConv, ASPP, conv_bn), ellers et enkelt
Conv/ConvTranspose/MaxPool-lag. Like blokker etter hverandre slås sammen til én rad med antall.
Ingen vekter lastes; formene avhenger bare av arkitekturen.

Skriver ../results/arch_layers.json. Kopier til thesis/thesis_text/images/ for tabellen.
Kjør fra model/server/ (på GPU-serveren, ikke lokalt):  ../../.venv/bin/python arch_layers.py
"""

import json
import sys

import torch
import torch.nn as nn

sys.path.insert(0, "..")
import archs
from archs import build, count_macs, count_params

# (navn i tabellen, arch, depth)
MODELS = [
    ("FCN (shallow)", "fcn_shallow", 3),
    ("CloudScout d4", "cloudscout", 4),
    ("Dilated FCN", "dilated_fcn", 3),
    ("MobileNet-U-Net", "mobilenet_unet", 3),
    ("MobileNet-ASPP", "mobilenet_aspp", 3),
    ("U-Net", "unet", 3),
    ("ResNet-U-Net", "resnet_unet", 3),
]

BLOCKS = (archs.DoubleConv, archs.InvertedResidual, archs.BasicBlock, archs.SepConv, archs.ASPP)


def is_conv_bn(m):
    return (type(m) is nn.Sequential and len(m) >= 2
            and isinstance(m[0], nn.Conv2d) and isinstance(m[1], nn.BatchNorm2d))


def is_unit(m):
    return isinstance(m, BLOCKS + (nn.Conv2d, nn.ConvTranspose2d, nn.MaxPool2d)) or is_conv_bn(m)


def k2(v):
    v = v if isinstance(v, int) else v[0]
    return f"{v}×{v}"


def describe(m, skip, relu):
    """(lag, kjerne, stride) for én enhet. `relu`: modellen tar ReLU etter vanlige Conv/ConvTranspose
    i forward (CloudScout, FCN) i stedet for i en conv_bn-blokk."""
    s = lambda v: v if isinstance(v, int) else v[0]
    sk = " (+ skip)" if skip else ""
    if isinstance(m, archs.DoubleConv):
        return "2 × (conv + BN + ReLU)" + sk, "3×3", 1
    if isinstance(m, archs.InvertedResidual):
        dw = [c for c in m.modules() if isinstance(c, nn.Conv2d) and c.groups > 1][0]
        t = dw.in_channels // m.block[0][0].in_channels if len(m.block) == 3 else 1
        res = ", residual" if m.residual else ""
        return f"Inverted residual (t = {t}{res})", "1×1, 3×3 dw, 1×1", s(dw.stride)
    if isinstance(m, archs.BasicBlock):
        return "Residual block (2 × conv + BN)", "3×3", s(m.body[0][0].stride)
    if isinstance(m, archs.SepConv):
        return "Separable conv" + sk, "3×3 dw, 1×1", 1
    if isinstance(m, archs.ASPP):
        rates = ", ".join(str(s(b[0].dilation)) for b in m.branches[1:])
        return f"ASPP: 1×1 + 3×3 dilated {rates}", "1×1, 3×3", 1
    if isinstance(m, nn.MaxPool2d):
        return "Max pool", k2(m.kernel_size), s(m.stride)
    if isinstance(m, nn.ConvTranspose2d):
        return "Transposed conv" + (" + ReLU" if relu else "") + " (up)", k2(m.kernel_size), s(m.stride)
    conv = m[0] if is_conv_bn(m) else m
    name = "Conv"
    if conv.groups > 1 and conv.groups == conv.in_channels:
        name = "Depthwise conv"
    d = s(conv.dilation)
    if d > 1:
        name += f", dilation {d}"
    if is_conv_bn(m):
        name += " + BN" + (" + ReLU" if len(m) == 3 else "")
    elif relu:
        name += " + ReLU"
    return name + sk, k2(conv.kernel_size), s(conv.stride)


def trace(model):
    names = {m: n for n, m in model.named_modules()}
    units = [m for m in model.modules() if is_unit(m)]
    # Bare enheter som ikke ligger inni en annen enhet
    top = [m for m in units if not any(m is not u and any(c is m for c in u.modules()) for u in units)]
    # Konvolusjonen rett etter en transponert konvolusjon i en UpBlock tar inn konkateneringen med skip-laget
    ups = {id(m.conv) for m in model.modules() if isinstance(m, archs.UpBlock)}
    # CloudScout-dekoderen konkatenerer også før hver dec-konvolusjon
    ups |= {id(m) for n, m in model.named_modules() if n.startswith("dec.")}
    rows = []
    relu = isinstance(model, (archs.CloudScout, archs.FCNShallow))

    def hook(m, inp, out):
        layer, kernel, stride = describe(m, id(m) in ups, relu)
        _, c, h, w = out.shape
        rows.append({"layer": layer, "kernel": kernel, "stride": stride, "in": inp[0].shape[1],
                     "out": f"{h} × {w} × {c}", "module": names[m]})

    hs = [m.register_forward_hook(hook) for m in top]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, archs.N_BANDS, 128, 128))
    for h in hs:
        h.remove()
    rows[-1]["layer"] = "Conv (output logit)"                   # siste 1x1 har ingen ReLU

    # Like rader etter hverandre (samme lag, kjerne, stride, inn- og utform) slås sammen
    merged = []
    for r in rows:
        if merged and all(merged[-1][k] == r[k] for k in ("layer", "kernel", "stride", "in", "out")):
            merged[-1]["n"] += 1
        else:
            merged.append({**r, "n": 1})
    return merged


out = []
for label, arch, depth in MODELS:
    model = build(arch, depth)
    rows = trace(model)
    out.append({"name": label, "arch": arch, "depth": depth, "params": count_params(model),
                "macs": count_macs(model), "rows": rows})
    print(f"{label}: {len(rows)} rader, {count_params(model):,} parametre")
    for r in rows:
        n = f" × {r['n']}" if r["n"] > 1 else ""
        print(f"    {r['layer'] + n:45s} {r['kernel']:18s} /{r['stride']}  {r['in']:4d} -> {r['out']}")

with open("../results/arch_layers.json", "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
print("-> ../results/arch_layers.json")
