"""Figur til metrikkavsnittet i oppgaven: samme deteksjon scoret med streng celle-F1, F1 innen 1 km og partiell OT.

Ingen ML, kjøres lokalt fra model/ med ../.venv/bin/python. Leser ../results/metric_example.npz fra
server/metric_example.py (utsnitt av testscenen, ~5 x 5 celler) og regner metrikkene på utsnittet alene, med samme
formler som server/eval_spatial.py (tolerance_scores, partial_ot med τ = 1.5 km).

    ../.venv/bin/python metric_example_fig.py           -> ../thesis/thesis_text/images/metric_examples.png
        (oppgavefiguren: vindu 3 fra metric_example.npz øverst, vindu 1 fra metric_example_ot.npz (MODE=ot) nederst)
    ../.venv/bin/python metric_example_fig.py --all DIR [--npz FIL]   -> DIR/metric_example_<k>.png, én rad per vindu
Figuren tegnes i trykt størrelse (sidebredde 6.3 tommer), så skriften er 6–7 pt i oppgaven.
"""

import io
import sys
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from sen2fire_dataset import dataset_path

PX_KM = 0.04
LOC = "lower right"
TAU = 1.5                                   # OT_MAX_KM / 2 i eval_spatial.py
GREEN, LGREEN, ORANGE, RED, BLUE = "#2ca02c", "#a6dba0", "#ff7f0e", "#d62728", "#1f4e9c"
YELLOW, CYAN = "#ffe000", "#00c8d7"          # varsel og fasit, likt i alle paneler
FIGURE = [("results/metric_example.npz", 3), ("results/metric_example_ot.npz", 1)]


def raw_images(y0, x0, h, w, scene=4, step=384, size=512):
    """Sann farge og grå bakgrunn for utsnittet, rett fra Sen2Fire-zip-en ved 10 m. Utsnittet er gitt i 40 m-piksler
    i scenen fra preprocessed.npz (4x nedskalert), så 40 m-piksel i dekker 10 m-piksel 4i..4i+3."""
    Y0, X0, H, W = 4 * y0, 4 * x0, 4 * h, 4 * w
    out = np.zeros((H, W, 12), np.float32)
    with zipfile.ZipFile(dataset_path()) as zf:
        for r in range(max(1, (Y0 - size) // step + 1), (Y0 + H) // step + 2):
            for c in range(max(1, (X0 - size) // step + 1), (X0 + W) // step + 2):
                n = f"scene{scene}/scene_{scene}_patch_{r}_{c}.npz"
                if n not in zf.namelist():
                    continue
                py, px = (r - 1) * step, (c - 1) * step
                ya, yb = max(Y0, py), min(Y0 + H, py + size)
                xa, xb = max(X0, px), min(X0 + W, px + size)
                if ya >= yb or xa >= xb:
                    continue
                img = np.load(io.BytesIO(zf.read(n)))["image"][:12].astype(np.float32) / 10000
                out[ya - Y0:yb - Y0, xa - X0:xb - X0] = img[:, ya - py:yb - py, xa - px:xb - px].transpose(1, 2, 0)
    # Sann farge, fast lineær skala 0–0.3 refleksjon (ingen persentilstrekk eller gamma, som fikk røyken til å
    # «gløde»). Valgt av brukeren 2026-12-13 framfor SWIR-kompositt og sannsynlighetskart.
    tc = np.clip(out[..., [3, 2, 1]] / 0.3, 0, 1)
    return tc, 0.3 + 0.4 * (tc @ np.array([0.299, 0.587, 0.114]))


def dilate(a, r=1):
    return ndimage.binary_dilation(a, np.ones((2 * r + 1, 2 * r + 1), bool))


def prf(tp_p, n_p, tp_t, n_t):
    p, r = tp_p / max(n_p, 1), tp_t / max(n_t, 1)
    return p, r, (2 * p * r / (p + r) if p + r > 0 else 0.0)


def partial_ot(pred, true, cy, cx):
    """Som partial_ot i eval_spatial.py, men returnerer også de matchede parene."""
    P, T = np.argwhere(pred), np.argwhere(true)
    nP, nT = len(P), len(T)
    pp = np.stack([cy[P[:, 0]], cx[P[:, 1]]], 1)
    tt = np.stack([cy[T[:, 0]], cx[T[:, 1]]], 1)
    D = np.linalg.norm(pp[:, None] - tt[None], axis=2)
    C = np.block([[D, np.full((nP, nP), TAU)], [np.full((nT, nT), TAU), np.zeros((nT, nP))]])
    # Ved like totalkost velges tilordningen som flytter færrest celler (varsler som ligger på fasiten blir stående),
    # så pilene ikke går i kjeder. Kosten regnes fra C, så den er den samme som i eval_spatial.py.
    tie = np.zeros_like(C)
    tie[:nP, :nT] = 1e-6 * (D > 0)
    ri, ci = linear_sum_assignment(C + tie)
    real = (ri < nP) & (ci < nT)
    pairs = [(pp[a], tt[b], D[a, b]) for a, b in zip(ri[real], ci[real])]
    un_p = [pp[a] for a, b in zip(ri, ci) if a < nP and b >= nT]
    # fasitcelle uten par: en dummy-rad (a >= nP) er tilordnet fasitkolonnen
    un_t = [tt[b] for a, b in zip(ri, ci) if a >= nP and b < nT]
    return pairs, un_p, un_t, float(C[ri, ci].sum() / (nP + nT)), nP, nT


def cell_rects(ax, mask, ys, xs, **kw):
    for i, j in np.argwhere(mask):
        ax.add_patch(Rectangle((xs[j] * PX_KM, ys[i] * PX_KM), (xs[j + 1] - xs[j]) * PX_KM,
                               (ys[i + 1] - ys[i]) * PX_KM, **kw))


def draw_row(axes, z, k, thr, letters):
    """Fire paneler for ett utsnitt: sann farge, streng celle-F1, F1 innen 1 km og partiell OT."""
    mask, ys, xs, true = z[f"{k}_mask"], z[f"{k}_ys"], z[f"{k}_xs"], z[f"{k}_true"]
    pred = z[f"{k}_score"] >= thr
    h, w = mask.shape
    ext = (0, w * PX_KM, h * PX_KM, 0)
    cy, cx = (ys[:-1] + ys[1:]) / 2 * PX_KM, (xs[:-1] + xs[1:]) / 2 * PX_KM
    y0, x0 = z[f"{k}_origin"][:2]
    tc, grey = raw_images(int(y0), int(x0), h, w)
    for ax in axes:
        ax.imshow(tc if ax is axes[0] else grey, cmap="gray", vmin=0, vmax=1, extent=ext)
        for y in ys[1:-1]:
            ax.axhline(y * PX_KM, c="w", lw=0.3, alpha=0.6)
        for x in xs[1:-1]:
            ax.axvline(x * PX_KM, c="w", lw=0.3, alpha=0.6)
        ax.set(xlim=ext[:2], ylim=ext[2:], xticks=[], yticks=[])

    # sann farge med varsel og fasit
    axes[0].contour(np.linspace(0, w * PX_KM, w), np.linspace(0, h * PX_KM, h), mask.astype(float), [0.5],
                    colors=CYAN, linewidths=1.2)
    cell_rects(axes[0], pred, ys, xs, fill=False, ec=YELLOW, lw=1.4)
    axes[0].set_title(pad=2, label=f"({letters[0]}) True colour")

    # streng celle-F1
    tp, fp, fn = pred & true, pred & ~true, true & ~pred
    for m, c in ((tp, GREEN), (fp, ORANGE), (fn, BLUE)):
        cell_rects(axes[1], m, ys, xs, fc=c, alpha=0.8, ec="k", lw=0.3)
    f0 = prf(tp.sum(), pred.sum(), tp.sum(), true.sum())[2]
    axes[1].set_title(pad=2, label=f"({letters[1]}) Strict F1 = {f0:.2f}")

    # F1 innen 1 km
    buf = dilate(true)
    cell_rects(axes[2], buf, ys, xs, fill=False, hatch="/////", ec=CYAN, lw=0, alpha=0.9)
    ok_p, bad_p = pred & buf, pred & ~buf
    found, missed = true & dilate(pred), true & ~dilate(pred)
    for m, c in ((found & ~pred, LGREEN), (missed, BLUE), (ok_p, GREEN), (bad_p, ORANGE)):
        cell_rects(axes[2], m, ys, xs, fc=c, alpha=0.8, ec="k", lw=0.3)
    f1 = prf(ok_p.sum(), pred.sum(), found.sum(), true.sum())[2]
    axes[2].set_title(pad=2, label=f"({letters[2]}) F1 within 1 km = {f1:.2f}")

    # partiell OT
    pairs, un_p, un_t, cost, nP, nT = partial_ot(pred, true, cy, cx)
    ax = axes[3]
    cell_rects(ax, true, ys, xs, fc=CYAN, alpha=0.3, ec=CYAN, lw=0.6)
    ax.scatter(cx[np.argwhere(pred)[:, 1]], cy[np.argwhere(pred)[:, 0]], s=12, c=YELLOW, ec="k", lw=0.4, zorder=4)
    for a, b, d in pairs:
        if d > 0:
            ax.annotate("", xy=(b[1], b[0]), xytext=(a[1], a[0]),
                        arrowprops=dict(arrowstyle="-|>", color="k", lw=0.7, shrinkA=2, shrinkB=0,
                                        mutation_scale=6), zorder=3)
            ax.text(a[1] + 0.4 * (b[1] - a[1]), a[0] + 0.4 * (b[0] - a[0]), f"{d:.1f}", fontsize=5,
                    ha="center", va="center", bbox=dict(fc="w", ec="none", pad=0.3, alpha=0.85), zorder=5)
        else:
            ax.scatter(a[1], a[0], s=45, facecolors="none", edgecolors=GREEN, lw=1.1, zorder=5)
    for q in un_p + un_t:
        ax.text(q[1], q[0], "τ", fontsize=6, fontweight="bold", color=RED, ha="center", va="center", zorder=6,
                bbox=dict(fc="w", ec=RED, boxstyle="circle", pad=0.12, lw=0.5))
    ax.set_title(pad=2, label=f"({letters[3]}) OT cost = {cost:.2f} km")
    print(f"streng F1 {f0:.2f}, ≤1 km F1 {f1:.2f}, OT {cost:.2f} km")


def legend(fig):
    """Felles forklaring under panelene."""
    H = [plt.Line2D([], [], c=CYAN, lw=1.2, label="label"),
         Patch(fill=False, ec=YELLOW, lw=1.4, label="alert"),
         Patch(fc=GREEN, alpha=0.8, label="correct alert (TP)"),
         Patch(fc=ORANGE, alpha=0.8, label="false alarm (FP)"),
         Patch(fc=BLUE, alpha=0.8, label="missed label (FN)"),
         Patch(fc=LGREEN, alpha=0.8, label="label found within 1 km"),
         Patch(fill=False, hatch="/////", ec=CYAN, lw=0, label="label + 1 cell"),
         plt.Line2D([], [], ls="", marker="o", mfc="none", mec=GREEN, mew=1.1, ms=6, label="OT match in place"),
         plt.Line2D([], [], c="k", lw=0.7, marker=">", ms=3, label="OT move (km)"),
         plt.Line2D([], [], ls="", marker="$τ$", c=RED, ms=5, label=f"unmatched, τ = {TAU} km")]
    fig.legend(handles=H, loc="lower center", ncol=5, fontsize=5.5, frameon=False, handlelength=1.6,
               columnspacing=1.0, bbox_to_anchor=(0.5, 0))


def figure(rows, path):
    """rows = [(npz, vindu), ...]; én rad med fire paneler per utsnitt, i trykt størrelse."""
    plt.rcParams.update({"font.size": 6, "axes.titlesize": 6.5, "hatch.linewidth": 0.5})
    n = len(rows)
    W, side, gap, top, mid, bottom = 6.3, 0.02, 0.05, 0.16, 0.2, 0.36   # tommer
    pw = (W - 2 * side - 3 * gap) / 4                                  # kvadratiske paneler
    H = top + n * pw + (n - 1) * mid + bottom
    fig, axes = plt.subplots(n, 4, figsize=(W, H), squeeze=False)
    fig.subplots_adjust(left=side / W, right=1 - side / W, top=1 - top / H, bottom=bottom / H,
                        wspace=gap / pw, hspace=mid / pw)
    for r, (npz, k) in enumerate(rows):
        z = np.load(npz)
        draw_row(axes[r], z, k, float(z["thr"]), "abcdefghijklmnop"[4 * r:4 * r + 4])
    legend(fig)
    fig.savefig(path, dpi=400)
    plt.close(fig)
    print("->", path)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="results/metric_example.npz")
    ap.add_argument("--out", default="../thesis/thesis_text/images/metric_examples.png")
    ap.add_argument("--all", metavar="DIR", help="alle vinduer i --npz til DIR/metric_example_<k>.png")
    a = ap.parse_args()
    if a.all:
        for k in range(int(np.load(a.npz)["n"])):
            figure([(a.npz, k)], f"{a.all}/metric_example_{k}.png")
    else:
        figure(FIGURE, a.out)
