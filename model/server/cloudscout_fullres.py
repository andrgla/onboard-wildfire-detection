"""CloudScout-segmentering av brann i full oppløsning (512x512, ingen nedskalering) med augmentering.

Samme nettverk og treningsoppsett som cloudscout.py, men:
- leser patchene direkte fra Sen2Fire-zip (sen2fire_dataset.py) og lagrer standardiserte
  float16-arrayer i ../data/fullres_*.npy (første kjøring; senere kjøringer bruker cachen)
- tilfeldig flipping og 90-graders rotasjon av bilde og maske sammen, på GPU (AUG=1 som standard)
- piksel-metrikker beregnes på hver 4. piksel i begge retninger (full maske er ~100 M piksler)

Fasiten i Sen2Fire kommer fra MODIS active fire (1 km-rutenett, ~99 px ved 10 m, forskjøvet i hver patch), så den er
grov og blokkete sammenlignet med bildet. Piksel-metrikkene er derfor bare en nedre grense;
hovedmetrikken er per ~1 km-celle (snitt-sannsynlighet mot hard celle-etikett; cellene følger fasitens
egne kanter), i tillegg til per patch. Early stopping skjer på val celle-AP, og terskelen velges på val
(høyest celle-F1) og brukes uendret på test.

Kjør fra model/server/:  CUDA_VISIBLE_DEVICES=0 LR=0.01 python cloudscout_fullres.py
Miljøvariabler: LR (0.01), EPOCHS (100), BATCH (8), POS_WEIGHT (full | sqrt | none), LOSS (pixel | cell),
                AUG (1 | 0), SEED (0), PATIENCE (4), DEPTH (3), TAG (lr<LR>), PREP_ONLY=1 (bare lag cachen)
"""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.colors import ListedColormap
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sen2fire_dataset import SPLITS, load_patches  # noqa: E402

DATA = Path("../data")
CLIP = [1, 99.99]    # som i preprocess.py
SUB = 4              # metrikker på hver SUB-te piksel
CELL = 24.75         # celle i det subsamplede rutenettet: 24.75 * SUB = 99 px ved 10 m = 1 km (MODIS-rutenettet)


# --- Forbehandling i full oppløsning (cachet) ---
def build_cache():
    raw = {}
    for split, scenes in SPLITS.items():
        imgs, masks, fire = [], [], []
        for _, image, mask in load_patches(scenes):
            imgs.append(np.nan_to_num(image).astype(np.float16))
            masks.append(mask)
            fire.append(mask.any())
        raw[split] = (np.stack(imgs), np.stack(masks), np.array(fire, dtype=np.uint8))
        print(f"{split}: {raw[split][0].shape}", flush=True)
    x = raw["train"][0]
    sample = x[::5].astype(np.float32)[:, :, ::4, ::4].transpose(1, 0, 2, 3).reshape(x.shape[1], -1)
    lo, hi = np.percentile(sample, CLIP, axis=1)
    lo, hi = lo[None, :, None, None], hi[None, :, None, None]
    clipped = np.clip(sample.reshape(x.shape[1], -1), lo[0, :, 0, 0][:, None], hi[0, :, 0, 0][:, None])
    mean = clipped.mean(axis=1)[None, :, None, None]
    std = clipped.std(axis=1)[None, :, None, None] + 1e-6
    for split, (img, mask, fire) in raw.items():
        for i in range(0, len(img), 64):                         # i biter, for å spare minne
            b = np.clip(img[i:i + 64].astype(np.float32), lo, hi)
            img[i:i + 64] = ((b - mean) / std).astype(np.float16)
        np.save(DATA / f"fullres_{split}.npy", img)
        np.save(DATA / f"fullres_{split}_mask.npy", mask)
        np.save(DATA / f"fullres_{split}_fire.npy", fire)


if not (DATA / "fullres_test_fire.npy").exists():
    build_cache()
if os.environ.get("PREP_ONLY"):
    sys.exit(0)

X = {s: np.load(DATA / f"fullres_{s}.npy", mmap_mode="r") for s in SPLITS}
M = {s: np.load(DATA / f"fullres_{s}_mask.npy", mmap_mode="r") for s in SPLITS}
y = {s: np.load(DATA / f"fullres_{s}_fire.npy") for s in SPLITS}
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device {device}, brannpiksler: " + ", ".join(f"{s} {np.mean(M[s][:, ::8, ::8]):.2%}" for s in M), flush=True)

# --- Størrelser og innstillinger ---
n_bands = 13
n_patterns_conv1 = 16
n_patterns_conv2 = 32
n_patterns_conv3 = 64
LR = float(os.environ.get("LR", 0.01))       # artikkelen bruker 0.01 (PyTorch sin Adadelta-standard er 1.0)
EPOCHS = int(os.environ.get("EPOCHS", 100))
BATCH = int(os.environ.get("BATCH", 8))
PATIENCE = int(os.environ.get("PATIENCE", 4))   # early stopping på val celle-AP (støyete med lr 1.0)
POS_WEIGHT = os.environ.get("POS_WEIGHT", "full")   # vekt på brann i tapet: full (neg/pos), sqrt (kvadratroten), none (1)
LOSS = os.environ.get("LOSS", "pixel")              # pixel: tap per piksel; cell: tap per ~1 km-celle (snitt-logit)
AUG = int(os.environ.get("AUG", 1))                 # 1 = tilfeldig 90-graders rotasjon og flipping under trening
SEED = int(os.environ.get("SEED", 0))
DEPTH = int(os.environ.get("DEPTH", 3))      # nedskaleringsnivåer; reseptivt felt i flaskehalsen 38/78/158 px
                                             # for 3/4/5 nivåer = 0,4/0,8/1,6 km ved 10 m (128 px-skriptet: 1,5 km)
TAG = os.environ.get("TAG", f"lr{LR}")
NAME = f"cloudscout_fullres_{TAG}"
assert POS_WEIGHT in ("full", "sqrt", "none") and LOSS in ("pixel", "cell")
torch.manual_seed(SEED); np.random.seed(SEED)


# --- Modell (identisk med cloudscout.py) ---
class CloudScout(nn.Module):
    """Encoder–decoder med `depth` nedskaleringsnivåer; depth=3 er nettverket fra artikkelen.

    Ned: 3x3-konvolusjon per nivå (16, 32, 64, og 64 for ekstra nivåer) med max-pooling mellom.
    Opp: transponert konvolusjon og konkatenering med encoderlaget av samme størrelse.
    """

    def __init__(self, depth=DEPTH):
        super().__init__()
        widths = ([n_patterns_conv1, n_patterns_conv2] + [n_patterns_conv3] * depth)[:depth]
        self.pool = nn.MaxPool2d(2)
        self.enc = nn.ModuleList(nn.Conv2d(c_in, c_out, 3, padding=1)
                                 for c_in, c_out in zip([n_bands] + widths[:-1], widths))
        self.bottom = nn.Conv2d(widths[-1], widths[-1], 3, padding=1)
        self.up = nn.ModuleList(nn.ConvTranspose2d(c, c, 2, stride=2) for c in widths)
        self.dec = nn.ModuleList(nn.Conv2d(2 * c, widths[max(i - 1, 0)], 3, padding=1) for i, c in enumerate(widths))
        self.out = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, conv in enumerate(self.enc):                      # 512 -> 256 -> 128 ved depth=3
            x = torch.relu(conv(x if i == 0 else self.pool(x)))
            skips.append(x)
        x = torch.relu(self.bottom(self.pool(x)))                # flaskehals (64 x 64 ved depth=3, 16 x 16 ved depth=5)
        for i in reversed(range(len(skips))):
            x = torch.relu(self.up[i](x))
            x = torch.relu(self.dec[i](torch.cat([x, skips[i]], dim=1)))   # konkatenering med encoderlaget
        return self.out(x)                                       # logit per piksel


model = CloudScout().to(device)


def batch(split, idx):
    idx = np.sort(idx)
    return (torch.from_numpy(np.asarray(X[split][idx])).to(device).float(),
            torch.from_numpy(np.asarray(M[split][idx])).to(device).float().unsqueeze(1))


def augment(xb, mb):
    """Samme tilfeldige flipping og 90-graders rotasjon på bilde og maske."""
    k = int(torch.randint(4, (1,)))
    xb, mb = torch.rot90(xb, k, (2, 3)), torch.rot90(mb, k, (2, 3))
    if torch.rand(1) < 0.5:
        xb, mb = xb.flip(3), mb.flip(3)
    return xb, mb


@torch.no_grad()
def predict(split, idx=None):
    """Sannsynligheter og masker, subsamplet med SUB (nok til metrikker og kurver)."""
    model.eval()
    idx = np.arange(len(X[split])) if idx is None else np.asarray(idx)
    p, m = [], []
    for i in range(0, len(idx), BATCH):
        xb, mb = batch(split, idx[i:i + BATCH])
        p.append(torch.sigmoid(model(xb))[:, :, ::SUB, ::SUB].cpu())
        m.append(mb[:, :, ::SUB, ::SUB].cpu())
    return torch.cat(p).numpy(), torch.cat(m).numpy().astype(np.uint8)


def cell_grid(edges, n, size=CELL):
    """Cellegrenser langs én akse: fasitens egne kanter, og stripper uten kant deles i celler på ~size px."""
    pts = [0]
    for e in edges:                                                          # kanter 1-2 px fra hverandre = samme kant
        if e - pts[-1] >= size / 10:
            pts.append(e)
    if len(pts) > 1 and n - pts[-1] < size / 10:
        pts.pop()
    pts.append(n)
    bounds = [0]
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(1, round((b - a) / size))
        bounds += [a + (b - a) * j / k for j in range(1, k + 1)]
    return np.unique(np.round(bounds).astype(int))


def grid(m, size=CELL):
    """(H, W) maske -> rad- og kolonnegrenser for cellene."""
    ys = cell_grid(np.flatnonzero(np.diff(m, axis=0).any(axis=1)) + 1, m.shape[0], size)
    xs = cell_grid(np.flatnonzero(np.diff(m, axis=1).any(axis=0)) + 1, m.shape[1], size)
    return ys, xs


def cells(p, m, size=CELL):
    """(H, W) sannsynlighet og maske -> snitt-sannsynlighet, hard etikett og rad-/kolonnegrenser per celle.

    Fasiten er et ~1 km-rutenett som ligger forskjøvet i hver patch, så cellene følger fasitens egne kanter.
    """
    ys, xs = grid(m, size)
    area = np.outer(np.diff(ys), np.diff(xs))
    mean = lambda a: np.add.reduceat(np.add.reduceat(a.astype(np.float32), ys[:-1], axis=0), xs[:-1], axis=1) / area
    return mean(p), mean(m) >= 0.5, ys, xs                                   # >= halvparten brenner


def cell_pool(p, m, size=CELL):
    """(N, 1, H, W) sannsynlighet og maske -> (N * celler,) snitt-sannsynlighet og hard etikett per celle."""
    out = [cells(pi, mi, size) for pi, mi in zip(np.asarray(p)[:, 0], np.asarray(m)[:, 0])]
    return (np.concatenate([o[0].ravel() for o in out]),
            np.concatenate([o[1].ravel() for o in out]).astype(np.uint8))


def cell_ids(m, size=CELL):
    """(H, W) maske -> (H, W) celle-id per piksel (samme celler som cells()) og antall celler."""
    ys, xs = grid(m, size)
    r = np.repeat(np.arange(len(ys) - 1), np.diff(ys))
    c = np.repeat(np.arange(len(xs) - 1), np.diff(xs))
    return r[:, None] * (len(xs) - 1) + c[None, :], (len(ys) - 1) * (len(xs) - 1)


def cell_logits(logit, mb, size=CELL):
    """(B, 1, H, W) logits og maske -> snitt-logit og hard etikett per celle i batchen (til celle-tapet).

    Cellene regnes fra den (eventuelt augmenterte) masken, så de følger rotasjon og flipping automatisk.
    """
    ids, n = [], 0
    for mi in mb[:, 0].cpu().numpy():
        ci, k = cell_ids(mi, size)
        ids.append(ci + n); n += k
    ids = torch.from_numpy(np.stack(ids)).to(logit.device).view(-1)
    zeros = lambda: torch.zeros(n, device=logit.device)
    count = zeros().index_add_(0, ids, torch.ones_like(logit).reshape(-1))
    lc = zeros().index_add_(0, ids, logit.reshape(-1)) / count
    yc = (zeros().index_add_(0, ids, mb.reshape(-1)) / count >= 0.5).float()   # >= halvparten brenner
    return lc, yc


def evaluate(split):
    """Sannsynlighet og maske per (subsamplet) piksel, per celle og per patch for en hel split."""
    p, m = predict(split)
    pc, mc = cell_pool(p, m)
    k = int(round(CELL))                                 # fast rutenett, så patch-scoren ikke vet hvor fasiten er
    patch = nn.functional.avg_pool2d(torch.from_numpy(p), k).amax(dim=(1, 2, 3)).numpy()   # mest brennende celle
    return p, m, pc, mc, patch


def best_threshold(y_true, score):
    """Terskelen som gir høyest F1 (velges på val, brukes uendret på test)."""
    pr, rc, th = precision_recall_curve(y_true, score)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[np.argmax(f1[:-1])])


# --- Trening ---
if LOSS == "pixel":
    n_fire = sum(float(M["train"][i].sum()) for i in range(len(M["train"])))
    ratio = (float(np.prod(M["train"].shape)) - n_fire) / n_fire              # brannpiksler er sjeldne
else:
    m_sub = np.asarray(M["train"][:, ::SUB, ::SUB])[:, None]
    _, mc_train = cell_pool(m_sub, m_sub)
    ratio = float((1 - mc_train).sum() / mc_train.sum())                     # brannceller er også sjeldne
pos_weight = torch.tensor({"full": ratio, "sqrt": ratio ** 0.5, "none": 1.0}[POS_WEIGHT], device=device)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
opt = torch.optim.Adadelta(model.parameters(), lr=LR)
best_ap, best_state, best_epoch, wait = -1.0, None, 0, 0
print(f"{NAME}: LOSS={LOSS}  POS_WEIGHT={POS_WEIGHT} ({pos_weight.item():.1f})  AUG={AUG}  LR={LR}  SEED={SEED}  "
      f"DEPTH={DEPTH} ({sum(p.numel() for p in model.parameters())} parametre)", flush=True)

for epoch in range(EPOCHS):
    model.train()
    train_loss, order = 0.0, np.random.permutation(len(X["train"]))
    steps = len(order) // BATCH
    for i in range(steps):
        xb, mb = batch("train", order[i * BATCH:(i + 1) * BATCH])
        if AUG:
            xb, mb = augment(xb, mb)
        logit = model(xb)
        loss = loss_fn(*cell_logits(logit, mb, CELL * SUB)) if LOSS == "cell" else loss_fn(logit, mb)
        opt.zero_grad(); loss.backward(); opt.step()
        train_loss += loss.item() / steps
    p, m, pc, mc, patch = evaluate("val")
    ap = average_precision_score(mc, pc)
    print(f"epoch {epoch + 1:3d}  train {train_loss:.3f}  val piksel AUROC {roc_auc_score(m.ravel(), p.ravel()):.3f}  "
          f"celle AUROC {roc_auc_score(mc, pc):.3f}  celle AP {ap:.3f}  patch AUROC {roc_auc_score(y['val'], patch):.3f}",
          flush=True)
    if ap > best_ap:
        best_ap, best_epoch, wait = ap, epoch + 1, 0
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f"early stopping etter epoch {epoch + 1} (beste: epoch {best_epoch})")
            break

model.load_state_dict(best_state)
torch.save(best_state, f"../weights/{NAME}.pt")

# --- Terskel fra val, metrikker for val og test ---
ev = {s: evaluate(s) for s in ["val", "test"]}
thr = best_threshold(ev["val"][3], ev["val"][2])
patch_thr = best_threshold(y["val"], ev["val"][4])
results = {"name": NAME, "config": {"LOSS": LOSS, "POS_WEIGHT": POS_WEIGHT, "pos_weight": pos_weight.item(),
                                    "AUG": AUG, "LR": LR, "SEED": SEED, "PATIENCE": PATIENCE, "DEPTH": DEPTH},
           "best_epoch": best_epoch, "epochs_run": epoch + 1, "thr": thr, "patch_thr": patch_thr}
for s, (p, m, pc, mc, patch) in ev.items():
    pred = pc >= thr
    prec, rec, f1, _ = precision_recall_fscore_support(mc, pred, average="binary", zero_division=0)
    r = {"pixel_auroc": roc_auc_score(m.ravel(), p.ravel()), "cell_auroc": roc_auc_score(mc, pc),
         "cell_ap": average_precision_score(mc, pc), "cell_f1": f1, "cell_prec": prec, "cell_rec": rec,
         "cell_f1_05": f1_score(mc, pc > 0.5, zero_division=0),
         "pred_fire_frac": pred.mean(), "true_fire_frac": mc.mean(),               # andel celler predikert vs. faktisk brann
         "patch_auroc": roc_auc_score(y[s], patch), "patch_ap": average_precision_score(y[s], patch),
         "patch_f1": f1_score(y[s], patch >= patch_thr, zero_division=0)}
    results[s] = {k: float(v) for k, v in r.items()}
    print(f"{s}: " + "  ".join(f"{k} {v:.3f}" for k, v in results[s].items()), flush=True)
os.makedirs("../results", exist_ok=True)
os.makedirs("../images/training/fullres", exist_ok=True)
with open(f"../results/{NAME}.json", "w") as f:
    json.dump(results, f, indent=1)

# --- ROC- og PR-kurver per piksel (heltrukket) og per ~1 km-celle (stiplet) ---
fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.5))
for (split, (p, m, pc, mc, _)), c in zip(ev.items(), ["C0", "C1"]):
    for unit, (pu, mu), ls in [("piksel", (p.ravel(), m.ravel()), "-"), ("celle", (pc, mc), "--")]:
        fpr, tpr, _ = roc_curve(mu, pu)
        pr, rc, _ = precision_recall_curve(mu, pu)
        ax_roc.plot(fpr, tpr, c=c, ls=ls, label=f"{split} {unit} (AUROC {roc_auc_score(mu, pu):.3f})")
        ax_pr.plot(rc, pr, c=c, ls=ls, label=f"{split} {unit} (AP {average_precision_score(mu, pu):.3f})")

ax_roc.plot([0, 1], [0, 1], "k:", lw=0.8, label="tilfeldig")
ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC-kurve (full oppløsning)")
ax_pr.set(xlabel="Recall", ylabel="Precision", title="PR-kurve")
for ax in (ax_roc, ax_pr):
    ax.legend(loc="best"); ax.grid(alpha=0.3)
plt.tight_layout(); fig.savefig(f"../images/training/fullres/{NAME}_curves.png", dpi=150); plt.close(fig)


# --- Eksempler: RGB | sannsynlighet | fasit | per ~1 km-celle, over lav-kontrast gråtone (cyan = fasit, gul = val-terskel) ---
def to_display_rgb(patch):
    """(3, H, W) standardiserte bånd -> (H, W, 3) i [0, 1] via persentil-strekking."""
    rgb = patch.transpose(1, 2, 0)
    lo, hi = np.percentile(rgb, [2, 98], axis=(0, 1))
    return np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)


fire_frac = np.array([M["val"][i].mean() for i in range(len(M["val"]))])
candidates = np.where(fire_frac > 0.05)[0]
idx = candidates[np.linspace(0, len(candidates) - 1, 4).astype(int)]
xb, mb = batch("val", idx)
with torch.no_grad():
    model.eval()
    pred = torch.sigmoid(model(xb))[:, 0].cpu().numpy()
fire_cmap = ListedColormap(["none", "#d62728"])
k = CELL * SUB                                                               # cellestørrelse i full oppløsning
fig, axes = plt.subplots(len(idx), 4, figsize=(12, 3 * len(idx)))
for row, i, pi, mi, xi in zip(axes, idx, pred, mb[:, 0].cpu().numpy(), xb.cpu().numpy()):
    rgb = to_display_rgb(xi[[3, 2, 1]])                                      # B4, B3, B2
    grey = 0.35 + 0.3 * rgb @ np.array([0.299, 0.587, 0.114])               # lav kontrast, så overleggene synes
    pc, _, ys, xs = cells(pi, mi, k)
    cp = np.repeat(np.repeat(pc, np.diff(ys), axis=0), np.diff(xs), axis=1)
    for ax, title in zip(row, ["RGB", "Sannsynlighet", "Fasit", "Celle ~1 km"]):
        if title == "RGB":
            ax.imshow(rgb)
        else:
            ax.imshow(grey, cmap="gray", vmin=0, vmax=1)
        if title == "Sannsynlighet":
            ax.imshow(pi, cmap="Reds", vmin=0, vmax=1, alpha=0.7 * pi)
        elif title == "Fasit":
            ax.imshow(mi, cmap=fire_cmap, vmin=0, vmax=1, alpha=0.6)
        elif title == "Celle ~1 km":
            ax.imshow(cp, cmap="Reds", vmin=0, vmax=1, alpha=0.7 * cp)
        if title in ("Sannsynlighet", "Celle ~1 km") and (cp >= thr).any() and not (cp >= thr).all():
            ax.contour((cp >= thr).astype(float), [0.5], colors="y", linewidths=1.2)   # celler over val-terskelen
        if title != "RGB":
            ax.contour(mi, [0.5], colors="c", linewidths=1)
        ax.set_title(f"{title} (val {i})"); ax.axis("off")
fig.suptitle(f"{NAME}: cyan = fasit, gul = celler over val-terskel {thr:.2f}")
plt.tight_layout(); fig.savefig(f"../images/training/fullres/{NAME}_examples.png", dpi=150); plt.close(fig)
print(f"-> ../weights/{NAME}.pt, ../images/training/fullres/{NAME}_*.png, ../results/{NAME}.json")
