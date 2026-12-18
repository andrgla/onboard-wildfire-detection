"""Fast evalueringsrigg for autoresearch på Sen2Fire (etter karpathy/autoresearch). IKKE ENDRE DENNE FILA.
Kopiert hit fra autoresearch-løkka (grenen autoresearch/dec13) for oppløsningstesten i oppgaven (5.1.4).

Agenten endrer bare train.py. Her ligger det som må være likt for alle eksperimenter:
- data (12 bånd, ../data/preprocessed_noaero.npz; train = scene 1+2, val = scene 3; test lastes ALDRI her),
- arkitekturen (ARCH/WIDTH fra ../archs.py; ingen nye arkitekturer),
- treningsbudsjettet (antall treningspatcher sett, uavhengig av GPU-last) og tidstaket,
- metrikken: streng celle-F1 på hele val-scenen (patchene sydd sammen, overlapp snittet, ~1 km-celler som følger
  fasitens rutenett, beste terskel på val), som i server/eval_spatial_noaero.py. Inferensen gjøres her med én
  vanlig forward per patch, så train.py kan ikke kjøpe kvalitet med TTA eller ensembler (koster om bord).

final_test() brukes bare én gang til slutt, på commiten som ble beholdt (python prepare.py final <vekter...>).
"""

import os
import re
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(1, "..")     # etter skriptets mappe: en archs.py som run.sh har lagt i kjøremappa vinner over ../archs.py
import archs  # noqa: E402

archs.N_BANDS = 12
ARCH, DEPTH, WIDTH = "mobilenet_aspp", 3, 0.5       # hovedmodellen i oppgaven; bare denne linja kan endres (mobilenet_vit, DEPTH = blokker), se program.md
VIT = {}                                            # bare mobilenet_vit: dim, mlp_ratio, drop_path (archs.MobileNetViT); kan endres
SEEDS = (0, 1, 2, 3)                                # hvert eksperiment = snitt over disse (2 seeds var for støyete: sd ~0.04)
SAMPLE_BUDGET = 40 * 1458                           # maks antall treningspatcher sett per seed (~40 epoker)
TIME_CAP_S = 1200                                   # per seed; over dette regnes kjøringen som feilet
CELL, STRIDE, SIZE = 24.75, 96, 128
SCENES = {"val": (3, 14, 36), "test": (4, 21, 24)}
DATA = "../data/preprocessed_noaero.npz"
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_data():
    """train (X, M) og val (X, M) som float32-tensorer på CPU. M har form (N, 1, 128, 128)."""
    d = np.load(DATA)
    out = {}
    for s in ("train", "val"):
        out[s] = (torch.from_numpy(d[s].astype(np.float32)), torch.from_numpy(d[s + "_mask"].astype(np.float32))[:, None])
    return out


def build_model():
    return archs.build(ARCH, DEPTH, WIDTH, **(VIT if ARCH == "mobilenet_vit" else {})).to(device)


# --- Scene-metrikk (samme logikk som server/eval_spatial_noaero.py) ---
def _cell_grid(edges, n, size=CELL):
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


def _cells(p, m, size=CELL):
    ys = _cell_grid(np.flatnonzero(np.diff(m, axis=0).any(axis=1)) + 1, m.shape[0], size)
    xs = _cell_grid(np.flatnonzero(np.diff(m, axis=1).any(axis=0)) + 1, m.shape[1], size)
    area = np.outer(np.diff(ys), np.diff(xs))
    mean = lambda a: np.add.reduceat(np.add.reduceat(a.astype(np.float64), ys[:-1], axis=0), xs[:-1], axis=1) / area
    return mean(p), mean(m) >= 0.5


def _positions(scene, rows, cols):
    names = sorted(f"scene{scene}/scene_{scene}_patch_{r}_{c}.npz" for r in range(1, rows + 1) for c in range(1, cols + 1))
    return [tuple(map(int, re.search(r"patch_(\d+)_(\d+)\.npz", n).groups())) for n in names]


def _mosaic(a, pos, rows, cols, label=False):
    H, W = STRIDE * (rows - 1) + SIZE, STRIDE * (cols - 1) + SIZE
    acc, cnt = np.zeros((H, W)), np.zeros((H, W))
    for ai, (r, c) in zip(a, pos):
        y, x = (r - 1) * STRIDE, (c - 1) * STRIDE
        acc[y:y + SIZE, x:x + SIZE] += ai
        cnt[y:y + SIZE, x:x + SIZE] += 1
    out = acc / cnt
    return out >= 0.5 if label else out


def _dilate(a, r):
    from scipy import ndimage
    return a if r == 0 else ndimage.binary_dilation(a, np.ones((2 * r + 1, 2 * r + 1), bool))


def _tol_f1(pred, true, r):
    prec = (pred & _dilate(true, r)).sum() / max(pred.sum(), 1)
    rec = (true & _dilate(pred, r)).sum() / max(true.sum(), 1)
    return float(2 * prec * rec / (prec + rec)) if prec + rec > 0 else 0.0


@torch.no_grad()
def predict(model, x):
    """(N, 12, 128, 128) -> (N, 128, 128) sannsynlighet; én vanlig forward (ingen TTA)."""
    model.eval()
    return torch.cat([torch.sigmoid(model(b.to(device))).float().cpu() for b in x.split(64)]).numpy()[:, 0]


class Scene:
    def __init__(self, split, x, m):
        scene, rows, cols = SCENES[split]
        self.x, self.pos, self.rows, self.cols = x, _positions(scene, rows, cols), rows, cols
        assert len(x) == rows * cols
        self.mask = _mosaic(m.numpy()[:, 0], self.pos, rows, cols, label=True)
        self.true = _cells(np.zeros(self.mask.shape), self.mask)[1]

    def cell_probs(self, model):
        return _cells(_mosaic(predict(model, self.x), self.pos, self.rows, self.cols), self.mask)[0]

    def ap(self, model):
        """Terskelfri scene-celle-AP (grei å bruke til early stopping i train.py)."""
        return float(average_precision_score(self.true.ravel(), self.cell_probs(model).ravel()))


def best_threshold(true, pc):
    pr, rc, th = precision_recall_curve(true.ravel(), pc.ravel())
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[np.argmax(f[:-1])])


def evaluate_val(model, val_scene):
    """Hovedmetrikken: streng celle-F1 på val-scenen ved beste terskel, pluss F1 ≤1 km og AP ved samme terskel."""
    pc = val_scene.cell_probs(model)
    thr = best_threshold(val_scene.true, pc)
    pred = pc >= thr
    return {"val_f1": _tol_f1(pred, val_scene.true, 0), "val_f1_r1": _tol_f1(pred, val_scene.true, 1),
            "val_ap": float(average_precision_score(val_scene.true.ravel(), pc.ravel())), "thr": thr}


def final_test(weight_paths):
    """Bare til slutt: terskel fra val, metrikker på test-scenen (scene 4), per vektfil og snitt."""
    d = np.load(DATA)
    sc = {s: Scene(s, torch.from_numpy(d[s].astype(np.float32)), torch.from_numpy(d[s + "_mask"].astype(np.float32))[:, None])
          for s in ("val", "test")}
    rows = []
    for w in weight_paths:
        model = build_model()
        model.load_state_dict(torch.load(w, map_location=device))
        thr = evaluate_val(model, sc["val"])["thr"]
        pred = sc["test"].cell_probs(model) >= thr
        r = {"weights": w, "thr": thr, **{f"test_f1_r{k}": _tol_f1(pred, sc["test"].true, k) for k in (0, 1, 2)}}
        rows.append(r)
        print(r, flush=True)
    for k in ("test_f1_r0", "test_f1_r1", "test_f1_r2"):
        print(f"{k}: {np.mean([r[k] for r in rows]):.4f} ± {np.std([r[k] for r in rows]):.4f}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "final":
        final_test(sys.argv[2:])
    else:
        print("bruk: python prepare.py final <vekter.pt> [...]   (bare på den beholdte commiten, helt til slutt)")
