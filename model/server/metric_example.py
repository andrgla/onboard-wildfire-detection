"""Finner et utsnitt av testscenen som viser forskjellen på streng celle-F1, F1 innen 1 km og partiell OT.

Trener ingenting: laster ../weights/<RUN>.pt, setter sammen val- og testscenen som eval_spatial.py, velger terskel på
val (streng celle-F1) og leter i testscenen etter vinduer på N x N celler (~én patch) som har både treff, falske
alarmer og bom, helst noen rett ved siden av fasiten (straffes av streng F1, godtas innen 1 km). De beste vinduene
lagres for figuren i metric_example_fig.py (kjøres lokalt på Mac-en).

Kjør fra model/server/:  CUDA_VISIBLE_DEVICES=0 ../../.venv/bin/python metric_example.py
Miljøvariabler: RUN (cloudscout_arch_mobilenet_aspp_w0.5_s0), N (5 celler), TOP (8 vinduer),
                MODE (f1 = forskjell streng F1 / F1 ≤1 km, standard; ot = mange predikerte celler som flyttes av partiell
                OT, med ulike avstander og få umatchede)
Ut: ../results/metric_example.npz (MODE=ot: ../results/metric_example_ot.npz)
"""

import json
import os
import re
import sys

import numpy as np
import torch
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, "..")
from archs import build  # noqa: E402

RUN = os.environ.get("RUN", "cloudscout_arch_mobilenet_aspp_w0.5_s0")
N = int(os.environ.get("N", 5))
TOP = int(os.environ.get("TOP", 8))
MODE = os.environ.get("MODE", "f1")
assert MODE in ("f1", "ot"), MODE
CELL, PX_KM = 24.75, 0.04
STRIDE, SIZE = 96, 128
SCENES = {"val": (3, 14, 36), "test": (4, 21, 24)}
device = "cuda" if torch.cuda.is_available() else "cpu"


# --- Kopiert fra eval_spatial.py (som kjører hele evalueringen ved import) ---
def cell_grid(edges, n, size=CELL):
    pts = [0]
    for e in edges:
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


def cells(p, m, size=CELL):
    ys = cell_grid(np.flatnonzero(np.diff(m, axis=0).any(axis=1)) + 1, m.shape[0], size)
    xs = cell_grid(np.flatnonzero(np.diff(m, axis=1).any(axis=0)) + 1, m.shape[1], size)
    area = np.outer(np.diff(ys), np.diff(xs))
    mean = lambda a: np.add.reduceat(np.add.reduceat(a.astype(np.float64), ys[:-1], axis=0), xs[:-1], axis=1) / area
    return mean(p), mean(m) >= 0.5, ys, xs


def patch_positions(scene, rows, cols):
    names = sorted(f"scene{scene}/scene_{scene}_patch_{r}_{c}.npz"
                   for r in range(1, rows + 1) for c in range(1, cols + 1))
    return [tuple(map(int, re.search(r"patch_(\d+)_(\d+)\.npz", n).groups())) for n in names]


def mosaic(a, pos, rows, cols, reduce="mean"):
    H, W = STRIDE * (rows - 1) + SIZE, STRIDE * (cols - 1) + SIZE
    acc, cnt = np.zeros((H, W)), np.zeros((H, W))
    for ai, (r, c) in zip(a, pos):
        y, x = (r - 1) * STRIDE, (c - 1) * STRIDE
        acc[y:y + SIZE, x:x + SIZE] += ai
        cnt[y:y + SIZE, x:x + SIZE] += 1
    out = acc / cnt
    return out >= 0.5 if reduce == "label" else out


def dilate(a, r):
    return a if r == 0 else ndimage.binary_dilation(a, np.ones((2 * r + 1, 2 * r + 1), bool))


def f1_tol(pred, true, r):
    prec = (pred & dilate(true, r)).sum() / max(pred.sum(), 1)
    rec = (true & dilate(pred, r)).sum() / max(true.sum(), 1)
    return 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0


def best_threshold(y_true, score):
    pr, rc, th = precision_recall_curve(y_true, score)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[np.argmax(f[:-1])])


def ot_moves(pred, true, cy, cx, tau=1.5):
    """Partiell OT som i eval_spatial.py: avstander for matchede par og antall umatchede celler."""
    P, T = np.argwhere(pred), np.argwhere(true)
    nP, nT = len(P), len(T)
    D = np.linalg.norm(np.stack([cy[P[:, 0]], cx[P[:, 1]]], 1)[:, None]
                       - np.stack([cy[T[:, 0]], cx[T[:, 1]]], 1)[None], axis=2)
    C = np.block([[D, np.full((nP, nP), tau)], [np.full((nT, nT), tau), np.zeros((nT, nP))]])
    ri, ci = linear_sum_assignment(C)
    real = (ri < nP) & (ci < nT)
    return D[ri[real], ci[real]], nP + nT - 2 * real.sum()


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([torch.sigmoid(model(torch.from_numpy(b).float().to(device))).cpu()
                      for b in np.array_split(x, int(np.ceil(len(x) / 64)))]).numpy()[:, 0]


# --- Modell og scener ---
cfg = json.load(open(f"../results/{RUN}.json"))["config"]
model = build(cfg.get("ARCH", "cloudscout"), cfg.get("DEPTH", 3), cfg.get("WIDTH", 1.0)).to(device)
model.load_state_dict(torch.load(f"../weights/{RUN}.pt", map_location=device))
npz = np.load("../data/preprocessed.npz")
S = {}
for split, (scene, rows, cols) in SCENES.items():
    x = npz[split]
    pos = patch_positions(scene, rows, cols)
    m = mosaic(npz[split + "_mask"].astype(float), pos, rows, cols, reduce="label")
    prob = mosaic(predict(model, x), pos, rows, cols)
    pc, true, ys, xs = cells(prob, m)
    S[split] = dict(x=x, pos=pos, rows=rows, cols=cols, mask=m, prob=prob, pc=pc, true=true, ys=ys, xs=xs)
thr = best_threshold(S["val"]["true"].ravel(), S["val"]["pc"].ravel())
t = S["test"]
pred, true = t["pc"] >= thr, t["true"]
print(f"{RUN}: terskel {thr:.3f}, test celle-F1 {f1_tol(pred, true, 0):.3f}, F1 ≤1 km {f1_tol(pred, true, 1):.3f} "
      f"(sammenlign med ../results/spatial/{RUN}.json)", flush=True)

# --- Gråtone/RGB for testscenen (sann farge B4, B3, B2, 2–98-persentil) ---
rgb = np.stack([mosaic(t["x"][:, b], t["pos"], t["rows"], t["cols"]) for b in (3, 2, 1)], -1)
lo, hi = np.percentile(rgb, [2, 98], axis=(0, 1))
rgb = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)

# --- Vinduer på N x N celler ---
cand = []
H, W = pred.shape
for i in range(H - N + 1):
    for j in range(W - N + 1):
        p, g = pred[i:i + N, j:j + N], true[i:i + N, j:j + N]
        tp, fp, fn = (p & g).sum(), (p & ~g).sum(), (~p & g).sum()
        if tp == 0 or fp == 0 or fn == 0 or not 3 <= g.sum() <= 12 or (MODE == "ot" and p.sum() > 12):
            continue
        near_fp = (p & ~g & dilate(g, 1)).sum()          # straffes av streng F1, godtas innen 1 km
        near_fn = (g & ~p & dilate(p, 1)).sum()
        far = (p & ~dilate(g, 1)).sum() + (g & ~dilate(p, 1)).sum()
        f0, f1 = f1_tol(p, g, 0), f1_tol(p, g, 1)
        score = (near_fp > 0) + (near_fn > 0) + 0.5 * (far > 0) + (f1 - f0)
        if MODE == "ot":
            cy = (t["ys"][i:i + N] + t["ys"][i + 1:i + N + 1]) / 2 * PX_KM
            cx = (t["xs"][j:j + N] + t["xs"][j + 1:j + N + 1]) / 2 * PX_KM
            d, unm = ot_moves(p, g, cy, cx)
            moved = d[(d > 0.5) & (d < 2.9)]                 # flyttet minst én celle, ikke på grensen 2τ
            score = len(moved) + 0.5 * len(np.unique(np.round(moved, 1))) - 0.5 * unm
        cand.append((score, i, j, f0, f1, int(tp), int(fp), int(fn), int(far)))
cand.sort(key=lambda c: -c[0])
chosen = []
for c in cand:                                          # ikke overlappende vinduer
    if all(abs(c[1] - o[1]) >= N or abs(c[2] - o[2]) >= N for o in chosen):
        chosen.append(c)
    if len(chosen) == TOP:
        break

out = {"thr": thr, "run": RUN, "n": len(chosen)}
for k, (score, i, j, f0, f1, tp, fp, fn, far) in enumerate(chosen):
    y0, y1, x0, x1 = t["ys"][i], t["ys"][i + N], t["xs"][j], t["xs"][j + N]
    out.update({f"{k}_rgb": rgb[y0:y1, x0:x1].astype(np.float32), f"{k}_prob": t["prob"][y0:y1, x0:x1].astype(np.float32),
                f"{k}_mask": t["mask"][y0:y1, x0:x1], f"{k}_ys": t["ys"][i:i + N + 1] - y0,
                f"{k}_xs": t["xs"][j:j + N + 1] - x0, f"{k}_score": t["pc"][i:i + N, j:j + N],
                f"{k}_true": true[i:i + N, j:j + N], f"{k}_origin": np.array([y0, x0, i, j])})
    print(f"vindu {k}: celle ({i},{j}) px ({y0},{x0})  TP {tp} FP {fp} FN {fn} langt unna {far}  "
          f"F1 streng {f0:.2f} / ≤1 km {f1:.2f}", flush=True)
fn_out = "../results/metric_example.npz" if MODE == "f1" else "../results/metric_example_ot.npz"
np.savez_compressed(fn_out, **out)
print("->", fn_out)
