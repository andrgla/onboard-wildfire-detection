"""Hot-pixel-testen (Murphy et al. 2016, kun første steg) på hele scener, med samme metrikker som CNN-ene.

Testen kjøres på 10 m-pikslene rett fra zip-en. Andelen varme piksler per 4x4-blokk (40 m) brukes som
«sannsynlighet», og celler, toleranse-F1, hendelser og partiell OT regnes med funksjonene i
server/eval_spatial.py (hentet med ast, så torch og hovedløkka der ikke kjøres). Terskelen på andelen varme
piksler i en celle rapporteres to ganger: "any" (minst én varm piksel) og "val" (valgt på scene 3, som for CNN-ene).

Ingen ML. Kjør fra model/:  ../.venv/bin/python hotpixel_eval.py [scene ...]     (standard: 1 4)
Med --thesis også ../thesis/thesis_text/images/hotpixel_scene<N>.png (terskel fra val).
Ut: results/hotpixel.json, images/scenes/hotpixel_scene<N>.png
"""

import ast
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from band_viz import hot_pixels
from preprocess import downsample_mask
from sen2fire_dataset import dataset_path

# Konstanter og funksjoner fra eval_spatial.py, uten å kjøre resten av skriptet
_WANT = {"CELL", "PX_KM", "STRIDE", "SIZE", "RADII", "OT_MAX_KM", "OT_MAX_CELLS", "EIGHT", "CATS", "CMAP",
         "cell_grid", "cells", "mosaic", "dilate", "f1", "tolerance_scores", "event_scores", "partial_ot"}
_tree = ast.parse(Path("server/eval_spatial.py").read_text())


def _name(node):
    if isinstance(node, ast.FunctionDef):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)]
    return []


E = {"np": np, "ndimage": ndimage, "linear_sum_assignment": linear_sum_assignment, "os": os,
     "ListedColormap": ListedColormap}
exec(compile(ast.Module([n for n in _tree.body if _WANT & set(_name(n))], []), "eval_spatial.py", "exec"), E)

SWAP = os.environ.get("SWAP", "0") == "1"     # bytt val og test: terskel fra scene 4, test på scene 3
VAL = 4 if SWAP else 3


def load_scene(zf, scene):
    """Hele scenen ved 40 m: andel varme piksler, MODIS-maske og grå RGB."""
    names = sorted(n for n in zf.namelist() if n.startswith(f"scene{scene}/") and n.endswith(".npz"))
    pos = [tuple(map(int, re.search(r"patch_(\d+)_(\d+)\.npz", n).groups())) for n in names]
    rows, cols = max(r for r, _ in pos), max(c for _, c in pos)
    pool = lambda a: a.reshape(128, 4, 128, 4).mean(axis=(1, 3))
    frac, mask, rgb = [], [], []
    for n in names:
        d = np.load(io.BytesIO(zf.read(n)))
        img = d["image"].astype(np.float32) / 10000          # kanal 8 = B8A, 10 = B11, 11 = B12
        frac.append(pool(hot_pixels(img[11], img[10], img[8])))
        mask.append(downsample_mask(d["label"]))
        rgb.append([pool(img[b]) for b in (3, 2, 1)])
    st = lambda a, **kw: E["mosaic"](a, pos, rows, cols, **kw)
    rgb = np.array(rgb)
    return (st(frac), st(np.array(mask, float), reduce="label"),
            np.stack([st(rgb[:, i]) for i in range(3)], -1))


def score(pred, true, ys, xs):
    km = E["PX_KM"]
    cy, cx = (ys[:-1] + ys[1:]) / 2 * km, (xs[:-1] + xs[1:]) / 2 * km
    area = float(ys[-1] * xs[-1] * km ** 2)
    r = {"pred_cells": int(pred.sum()), "true_cells": int(true.sum())}
    for rad in E["RADII"]:
        p, rc, f = E["tolerance_scores"](pred, true, rad)
        r.update({f"prec_r{rad}": p, f"rec_r{rad}": rc, f"f1_r{rad}": f})
        if rad:
            r.update({f"{k}_r{rad}": v for k, v in E["event_scores"](pred, true, rad, area).items()})
    r.update(E["partial_ot"](pred, true, cy, cx))
    return {k: (v if isinstance(v, int) else float(v)) for k, v in r.items()}


def figure(scene, rgb, frac, mask, pred, true, ys, xs, m, thesis=False):
    """m=None og thesis=True: figur i sidebredde uten overskrift (teksten står i figurteksten i oppgaven)."""
    dil = E["dilate"]
    near_t, near_p = dil(true, 1), dil(pred, 1)
    cat = np.full(pred.shape, np.nan)
    cat[pred & true] = 0
    cat[pred & ~true & near_t] = 1
    cat[pred & ~near_t] = 2
    cat[true & ~pred & near_p] = 3
    cat[true & ~near_p] = 4
    up = np.repeat(np.repeat(cat, np.diff(ys), axis=0), np.diff(xs), axis=1)
    lo, hi = np.percentile(rgb, [1, 99], axis=(0, 1))
    img = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1) ** 0.8
    h, w = mask.shape
    km = E["PX_KM"]
    ext = (0, w * km, h * km, 0)
    wide = w > 1.5 * h
    size = (16, 2 * 16 * h / w + 1.5) if wide else (18, 9 * h / w + 1)
    if thesis:
        plt.rcParams.update({"font.size": 7, "axes.titlesize": 7})
        size = (7.0, 3.5 * h / w + 0.3)
    fs = 5.5 if thesis else 8
    fig, axes = plt.subplots(2 if wide else 1, 1 if wide else 2, figsize=size)
    for ax in axes:
        ax.imshow(img, extent=ext)
        ax.set(xlabel="km", ylabel="km")
    # Varme piksler er små; utvid dem litt så de synes på hele scenen
    shown = ndimage.binary_dilation(frac > 0)
    axes[0].imshow(np.ma.masked_where(~shown, shown), cmap="autumn", extent=ext, interpolation="nearest")
    axes[0].contour(np.linspace(0, w * km, w), np.linspace(0, h * km, h), mask.astype(float), [0.5],
                    colors="c", linewidths=0.5 if thesis else 1)
    axes[0].plot([], [], "s", c="red", label="hot pixel"); axes[0].plot([], [], c="c", label="ground truth (MODIS)")
    axes[0].legend(loc="upper left", fontsize=fs)
    axes[0].set_title("(a) Hot pixels" if thesis else "Hot-pixel test", fontsize=7 if thesis else 10)
    cmap = E["CMAP"]
    axes[1].imshow(up, cmap=cmap, vmin=-0.5, vmax=4.5, alpha=0.75, extent=ext, interpolation="nearest")
    for i, name in enumerate(E["CATS"]):
        axes[1].plot([], [], "s", c=cmap(i), label=name)
    axes[1].legend(loc="upper left", fontsize=fs, framealpha=0.9)
    if thesis:
        axes[1].set_title("(b) Outcome per ~1 km cell")
        plt.tight_layout(pad=0.4); fig.savefig(f"../thesis/thesis_text/images/hotpixel_scene{scene}.png", dpi=300)
        plt.close(fig); plt.rcdefaults()
        return
    axes[1].set_title("Per ~1 km cell with at least one hot pixel", fontsize=10)
    fig.suptitle(f"Sen2Fire scene {scene}: cell F1 {m['f1_r0']:.2f}, F1 ≤1 km {m['f1_r1']:.2f}, "
                 f"precision ≤1 km {m['prec_r1']:.2f}, recall ≤1 km {m['rec_r1']:.2f}", fontsize=11)
    plt.tight_layout(); fig.savefig(f"images/scenes/hotpixel_scene{scene}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    thesis = "--thesis" in sys.argv
    wanted = [int(a) for a in sys.argv[1:] if a != "--thesis"] or ([3] if SWAP else [1, 4])
    out, thr_val = {}, None
    with zipfile.ZipFile(dataset_path()) as zf:
        for scene in [VAL] + [s for s in wanted if s != VAL]:
            frac, mask, rgb = load_scene(zf, scene)
            pc, true, ys, xs = E["cells"](frac, mask)
            if scene == VAL:                       # terskel på celle-andelen som gir best streng celle-F1 på val
                cand = np.unique(pc[pc > 0])
                thr_val = float(max(cand, key=lambda t: E["tolerance_scores"](pc >= t, true, 0)[2]))
            res = {"hot_px_fraction": float(frac.mean()), "label_fraction": float(mask.mean()),
                   "any": score(pc > 0, true, ys, xs), "val_thr": score(pc >= thr_val, true, ys, xs)}
            out[f"scene{scene}"] = res
            figure(scene, rgb, frac, mask, pc > 0, true, ys, xs, res["any"])
            if thesis:                              # terskel fra val, som i tallene i oppgaven
                figure(scene, rgb, frac, mask, pc >= thr_val, true, ys, xs, None, thesis=True)
            print(f"scene {scene}: varme piksler {res['hot_px_fraction']:.3%}, fasit {res['label_fraction']:.2%}")
            for k in ("any", "val_thr"):
                m = res[k]
                print(f"  {k:7s} F1 r0/r1/r2 {m['f1_r0']:.3f}/{m['f1_r1']:.3f}/{m['f1_r2']:.3f}  "
                      f"P/R r1 {m['prec_r1']:.3f}/{m['rec_r1']:.3f}  branner {m['event_recall_r1']:.0%} av "
                      f"{m['events_r1']}  falske alarmer/1000 km² {m['false_alarms_per_1000km2_r1']:.2f}  "
                      f"OT-kost {m['ot_cost_km']:.3f} km  (celler pred/fasit {m['pred_cells']}/{m['true_cells']})",
                      flush=True)
    dst = "results/hotpixel_swap.json" if SWAP else "results/hotpixel.json"
    Path(dst).write_text(json.dumps({"thr_val": thr_val, "val_scene": VAL, **out}, indent=1))
    print(f"terskel fra val (scene {VAL}): {thr_val:.5f} -> {dst}")
