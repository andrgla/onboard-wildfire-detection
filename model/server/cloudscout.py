"""CloudScout-lignende segmentering av brann per piksel (Giuffrida et al. 2021, Φ-Sat-1).

Encoder–decoder (U-Net-stil): 3x3-konvolusjoner og max-pooling ned, transponerte
konvolusjoner opp, og konkatenering mellom lag av samme størrelse. BCE-tap og AdaDelta som i
artikkelen. Samme kode som notebooks/cloudscout.ipynb, men uten skjerm: figurene lagres i
../images/training/13band/, vektene i ../weights/ og metrikkene i ../results/<navn>.json.

Fasiten i Sen2Fire kommer fra MODIS active fire (1 km-rutenett, ~99 px ved 10 m, forskjøvet i hver patch), så den er
grov og blokkete sammenlignet med bildet. Piksel-metrikkene er derfor bare en nedre grense;
hovedmetrikken er per ~1 km-celle (snitt-sannsynlighet mot hard celle-etikett; cellene følger fasitens
egne kanter), i tillegg til per patch. Early stopping skjer på val celle-AP, og terskelen velges på val
(høyest celle-F1) og brukes uendret på test.

Kjør fra model/server/:  CUDA_VISIBLE_DEVICES=0 python cloudscout.py
Kort testkjøring:        EPOCHS=2 python cloudscout.py
Miljøvariabler: LR (0.01), EPOCHS (100), POS_WEIGHT (full | sqrt | none), LOSS (pixel | cell | pixel_wass),
                WASS_LAMBDA (1), WASS_BLUR (0.05) (bare for pixel_wass, se wass_loss()),
                AUG (0 | 1), SEED (0), PATIENCE (4), DEPTH (3), WIDTH (1), TAG (navn på utfilene: cloudscout_<TAG>),
                ARCH (cloudscout; andre arkitekturer i ../archs.py, til F1-mot-latens-sammenligningen)
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.colors import ListedColormap
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, "..")
from archs import ARCHS, build, count_macs, count_params  # noqa: E402

# --- Data ---
d = np.load("../data/preprocessed.npz")
if os.environ.get("SWAP", "0") == "1":   # bytt val og test: scene 4 velger epoke og terskel, scene 3 er test
    _sw = {"val": "test", "test": "val"}
    d = {_sw.get(k.split("_")[0], k.split("_")[0]) + k[len(k.split("_")[0]):]: d[k] for k in d.files}
    print("SWAP=1: val = scene 4, test = scene 3", flush=True)
t = lambda k, dt: torch.tensor(d[k], dtype=dt)
X = {s: t(s, torch.float32) for s in ["train", "val", "test"]}
M = {s: t(s + "_mask", torch.float32).unsqueeze(1) for s in ["train", "val", "test"]}   # (N, 1, 128, 128)
y = {s: d[s + "_fire"] for s in ["train", "val", "test"]}                                # brann i patchen?
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
loader = DataLoader(TensorDataset(X["train"], M["train"]), batch_size=16, shuffle=True)
print(f"device {device}, brannpiksler: " + ", ".join(f"{s} {M[s].mean():.2%}" for s in M))

# --- Størrelser og innstillinger ---
LR = float(os.environ.get("LR", 0.01))       # artikkelen bruker 0.01 (PyTorch sin Adadelta-standard er 1.0)
EPOCHS = int(os.environ.get("EPOCHS", 100))
PATIENCE = int(os.environ.get("PATIENCE", 4))   # early stopping på val celle-AP (støyete med lr 1.0)
CELL = 24.75                                 # ~1 km = 99 px ved 10 m = 24.75 px ved 40 m (MODIS-rutenettet til fasiten)
POS_WEIGHT = os.environ.get("POS_WEIGHT", "full")   # vekt på brann i tapet: full (neg/pos), sqrt (kvadratroten), none (1)
LOSS = os.environ.get("LOSS", "pixel")              # pixel: tap per piksel; cell: tap per ~1 km-celle (snitt-logit)
                                                    # pixel_wass: pixel + WASS_LAMBDA * Sinkhorn-divergens (wass_loss)
WASS_LAMBDA = float(os.environ.get("WASS_LAMBDA", 1.0))   # vekt på Wasserstein-leddet
WASS_BLUR = float(os.environ.get("WASS_BLUR", 0.05))      # entropi-skala i patch-bredder (0.05 = ~6 px = ~250 m)
WASS_GRID = 32                                            # brannkartene nedskaleres til 32 x 32 før transporten
AUG = int(os.environ.get("AUG", 0))                 # 1 = tilfeldig 90-graders rotasjon og flipping under trening
SEED = int(os.environ.get("SEED", 0))
DEPTH = int(os.environ.get("DEPTH", 3))      # nedskaleringsnivåer; reseptivt felt i flaskehalsen 18/38/78/158 px
                                             # for 2/3/4/5 nivåer (38 px = 1,5 km ved 40 m)
ARCH = os.environ.get("ARCH", "cloudscout")  # se ../archs.py: fcn_shallow, cloudscout, cloudscout_wide, mobilenet_unet,
                                             # unet, resnet_unet (DEPTH gjelder bare cloudscout*)
WIDTH = float(os.environ.get("WIDTH", 1))    # kanalmultiplikator for cloudscout* og mobilenet_unet (../archs.py)
TAG = os.environ.get("TAG", "")
NAME = f"cloudscout_{TAG}" if TAG else "cloudscout"
assert POS_WEIGHT in ("full", "sqrt", "none") and LOSS in ("pixel", "cell", "pixel_wass") and ARCH in ARCHS
torch.manual_seed(SEED); np.random.seed(SEED)


# --- Modell (arkitekturene ligger i ../archs.py) ---
model = build(ARCH, DEPTH, WIDTH).to(device)
PARAMS, MACS = count_params(model), count_macs(model)


@torch.no_grad()
def predict(x):
    model.eval()
    return torch.cat([model(b.to(device)).cpu() for b in x.split(64)])


def augment(xb, mb):
    """Samme tilfeldige flipping og 90-graders rotasjon på bilde og maske."""
    k = int(torch.randint(4, (1,)))
    xb, mb = torch.rot90(xb, k, (2, 3)), torch.rot90(mb, k, (2, 3))
    if torch.rand(1) < 0.5:
        xb, mb = xb.flip(3), mb.flip(3)
    return xb, mb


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


def wass_loss(logit, mb):
    """Sinkhorn-divergens (tilnærmet Wasserstein-1, debiasert) mellom predikert og fasitens brannfordeling.

    Fasiten er MODIS-blokker på ~1 km som ikke følger de faktiske brannpikslene, og BCE straffer en prediksjon
    3 px ved siden av blokka like hardt som en 100 px unna. Transportavstanden straffer etter hvor langt massen
    må flyttes. Bare patcher med brann (uten masse er transporten udefinert); begge kart nedskaleres til
    WASS_GRID x WASS_GRID og normaliseres til sum 1, så leddet måler *hvor* brannen er, mens BCE tar *hvor mye*.
    Avstand i patch-bredder (enhetskvadrat), så 0.1 = ~13 px = ~500 m forskyvning.
    """
    fire = mb.flatten(1).amax(1) > 0
    if not fire.any():
        return logit.new_zeros(())
    k = mb.shape[-1] // WASS_GRID

    def dist(q):                                                             # +1e-6: ingen null-vekter (log i Sinkhorn)
        q = nn.functional.avg_pool2d(q, k).flatten(1) + 1e-6
        return q / q.sum(1, keepdim=True)

    a, b = dist(torch.sigmoid(logit[fire])), dist(mb[fire])
    pts = WASS_XY.expand(len(a), -1, -1).contiguous()
    return sinkhorn(a, pts, b, pts).mean()


def evaluate(split):
    """Sannsynlighet og maske per piksel, per celle og per patch for en hel split."""
    p = torch.sigmoid(predict(X[split])).numpy()
    m = M[split].numpy().astype(np.uint8)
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
if LOSS in ("pixel", "pixel_wass"):
    ratio = ((1 - M["train"]).sum() / M["train"].sum()).item()               # brannpiksler er sjeldne
else:
    _, mc_train = cell_pool(M["train"].numpy(), M["train"].numpy())
    ratio = float((1 - mc_train).sum() / mc_train.sum())                     # brannceller er også sjeldne
pos_weight = torch.tensor({"full": ratio, "sqrt": ratio ** 0.5, "none": 1.0}[POS_WEIGHT], device=device)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
if LOSS == "pixel_wass":
    from geomloss import SamplesLoss                                         # pip install geomloss (bare på serveren)
    sinkhorn = SamplesLoss("sinkhorn", p=1, blur=WASS_BLUR, scaling=0.8)
    g = (torch.arange(WASS_GRID, device=device) + 0.5) / WASS_GRID          # cellesentre i enhetskvadratet
    WASS_XY = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).view(1, -1, 2)
opt = torch.optim.Adadelta(model.parameters(), lr=LR)
best_ap, best_state, best_epoch, wait = -1.0, None, 0, 0
print(f"{NAME}: LOSS={LOSS}" + (f" (lambda {WASS_LAMBDA:g}, blur {WASS_BLUR:g})" if LOSS == "pixel_wass" else "")
      + f"  POS_WEIGHT={POS_WEIGHT} ({pos_weight.item():.1f})  AUG={AUG}  LR={LR}  SEED={SEED}  "
      f"ARCH={ARCH}  DEPTH={DEPTH}  WIDTH={WIDTH:g} ({PARAMS} parametre, {MACS / 1e6:.0f} M MAC per patch)", flush=True)

for epoch in range(EPOCHS):
    model.train()
    train_loss = train_wass = 0.0
    for xb, mb in loader:
        xb, mb = xb.to(device), mb.to(device)
        if AUG:
            xb, mb = augment(xb, mb)
        logit = model(xb)
        loss = loss_fn(*cell_logits(logit, mb)) if LOSS == "cell" else loss_fn(logit, mb)
        if LOSS == "pixel_wass":
            w = wass_loss(logit, mb)
            loss = loss + WASS_LAMBDA * w
            train_wass += w.item() / len(loader)
        opt.zero_grad(); loss.backward(); opt.step()
        train_loss += loss.item() / len(loader)
    p, m, pc, mc, patch = evaluate("val")
    ap = average_precision_score(mc, pc)
    print(f"epoch {epoch + 1:3d}  train {train_loss:.3f}" + (f" (wass {train_wass:.3f})" if LOSS == "pixel_wass" else "")
          + f"  val piksel AUROC {roc_auc_score(m.ravel(), p.ravel()):.3f}  "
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
                                    "AUG": AUG, "LR": LR, "SEED": SEED, "PATIENCE": PATIENCE, "DEPTH": DEPTH,
                                    "ARCH": ARCH, "WIDTH": WIDTH, "params": PARAMS, "macs": MACS,
                                    **({"WASS_LAMBDA": WASS_LAMBDA, "WASS_BLUR": WASS_BLUR, "WASS_GRID": WASS_GRID}
                                       if LOSS == "pixel_wass" else {})},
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
os.makedirs("../images/training/13band", exist_ok=True)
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
ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC-kurve")
ax_pr.set(xlabel="Recall", ylabel="Precision", title="PR-kurve")
for ax in (ax_roc, ax_pr):
    ax.legend(loc="best"); ax.grid(alpha=0.3)
plt.tight_layout(); fig.savefig(f"../images/training/13band/{NAME}_curves.png", dpi=150); plt.close(fig)


# --- Eksempler: RGB | sannsynlighet | fasit | per ~1 km-celle, over lav-kontrast gråtone (cyan = fasit, gul = val-terskel) ---
def to_display_rgb(patch):
    """(3, 128, 128) standardiserte bånd -> (128, 128, 3) i [0, 1] via persentil-strekking."""
    rgb = patch.transpose(1, 2, 0)
    lo, hi = np.percentile(rgb, [2, 98], axis=(0, 1))
    return np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)


fire_frac = M["val"].mean(dim=(1, 2, 3)).numpy()
candidates = np.where(fire_frac > 0.05)[0]
idx = candidates[np.linspace(0, len(candidates) - 1, 4).astype(int)]
p = torch.sigmoid(predict(X["val"][idx])).numpy()[:, 0]
fire_cmap = ListedColormap(["none", "#d62728"])
fig, axes = plt.subplots(len(idx), 4, figsize=(12, 3 * len(idx)))
for row, (i, pi) in zip(axes, zip(idx, p)):
    rgb = to_display_rgb(X["val"][i, [3, 2, 1]].numpy())                     # B4, B3, B2
    grey = 0.35 + 0.3 * rgb @ np.array([0.299, 0.587, 0.114])               # lav kontrast, så overleggene synes
    mi = M["val"][i, 0].numpy()
    pc, _, ys, xs = cells(pi, mi)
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
plt.tight_layout(); fig.savefig(f"../images/training/13band/{NAME}_examples.png", dpi=150); plt.close(fig)
print(f"-> ../weights/{NAME}.pt, ../images/training/13band/{NAME}_*.png, ../results/{NAME}.json")
