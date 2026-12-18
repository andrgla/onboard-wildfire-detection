"""Limer Sen2Fire-patchene sammen til hele scener i ekte farger (B4, B3, B2) med MODIS-fasiten som kontur.

Patchene (512 px, 10 m) ligger i et fullt rutenett med steg 384 px, så nabopatcher overlapper med 128 px og
har identiske piksler der (sjekket). Ingen ML; leser bare tre bånd og fasiten rett fra zip-en.

Kjør fra model/:  ../.venv/bin/python scene_mosaic.py [scene ...]     (standard: 1 2 3 4)
Ut: images/scenes/scene<N>_rgb.png

Med --thesis: kun sidebredde-figuren til Data-seksjonen (scene 1 med målestokk, og et utsnitt rundt
scene_1_patch_9_10 med naboene til høyre og under, så patchstørrelse og overlapp synes)
→ ../thesis/thesis_text/images/scene_map.png
"""

import io
import re
import sys
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sen2fire_dataset import dataset_path

STEP, SIZE = 384, 512
DOWN = 2                                   # 10 m -> 20 m, så figuren holder seg håndterlig
PX_KM = 0.01 * DOWN
NAMES = {1: "train", 2: "train", 3: "val", 4: "test"}


def stitch(zf, scene):
    names = [n for n in zf.namelist() if n.startswith(f"scene{scene}/") and n.endswith(".npz")]
    rc = [tuple(map(int, re.search(r"patch_(\d+)_(\d+)\.npz", n).groups())) for n in names]
    rows, cols = max(r for r, _ in rc), max(c for _, c in rc)
    H, W = (STEP * (rows - 1) + SIZE) // DOWN, (STEP * (cols - 1) + SIZE) // DOWN
    rgb, lab = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.uint8)
    for n, (r, c) in zip(names, rc):
        d = np.load(io.BytesIO(zf.read(n)))
        y, x = (r - 1) * STEP // DOWN, (c - 1) * STEP // DOWN
        img = d["image"][[3, 2, 1]].astype(np.float32) / 10000
        img = img.reshape(3, SIZE // DOWN, DOWN, SIZE // DOWN, DOWN).mean(axis=(2, 4))
        rgb[y:y + SIZE // DOWN, x:x + SIZE // DOWN] = img.transpose(1, 2, 0)
        lab[y:y + SIZE // DOWN, x:x + SIZE // DOWN] = d["label"][::DOWN, ::DOWN]
    return rgb, lab, rows, cols


def stretch(rgb):
    lo, hi = np.percentile(rgb, [1, 99], axis=(0, 1))
    return np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1) ** 0.8          # litt gamma, så skog ikke blir svart


def scalebar(ax, x0, y0, km, label, color="white"):
    """Målestokk i km-koordinater (y peker nedover, som i imshow med extent (0, W, H, 0))."""
    tick = km * 0.06
    ax.plot([x0, x0 + km], [y0, y0], c=color, lw=2, solid_capstyle="butt")
    for x in (x0, x0 + km):
        ax.plot([x, x], [y0 - tick, y0 + tick], c=color, lw=1)
    ax.text(x0 + km / 2, y0 - 2 * tick, label, color=color, ha="center", va="bottom", fontsize=7)


def thesis_map(zf, scene=1, patch=(9, 10), path="../thesis/thesis_text/images/scene_map.png"):
    from matplotlib.patches import Rectangle
    rgb, lab, rows, cols = stitch(zf, scene)
    H, W = lab.shape
    img = stretch(rgb)
    ext = (0, W * PX_KM, H * PX_KM, 0)
    step_km, size_km = STEP * 0.01, SIZE * 0.01
    r, c = patch
    px, py = (c - 1) * step_km, (r - 1) * step_km                       # øvre venstre hjørne av patchen, km
    zx0, zx1 = px - 1.0, px + step_km + size_km + 1.0                    # utsnitt: patchen + nabo til høyre/under
    zy0, zy1 = py - 1.0, py + step_km + size_km + 1.0
    fire = dict(colors="#ff3b3b", linewidths=0.8)
    xs, ys = np.linspace(0, W * PX_KM, W), np.linspace(0, H * PX_KM, H)

    aspect = W / H
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 6.3 / (aspect + 1) + 0.35),
                               gridspec_kw=dict(width_ratios=[aspect, 1]))
    a.imshow(img, extent=ext)
    a.contour(xs, ys, lab.astype(float), [0.5], **fire)
    a.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec="white", lw=1))
    sb = 20 if W * PX_KM > 60 else 10
    scalebar(a, W * PX_KM * 0.05, H * PX_KM * 0.94, sb, f"{sb} km")
    a.set_title(f"(a) Scene {scene}, {W * PX_KM:.0f} × {H * PX_KM:.0f} km", fontsize=8)

    b.imshow(img, extent=ext)
    b.contour(xs, ys, lab.astype(float), [0.5], **fire)
    for (dx, dy), ls, col in [((0, 0), "-", "white"), ((step_km, 0), "--", "cyan"), ((0, step_km), ":", "yellow")]:
        b.add_patch(Rectangle((px + dx, py + dy), size_km, size_km, fill=False, ec=col, ls=ls, lw=1.2))
    b.set_xlim(zx0, zx1); b.set_ylim(zy1, zy0)
    scalebar(b, zx0 + 0.4, zy1 - 0.4, 2, "2 km")
    b.set_title("(b) One patch and its neighbours", fontsize=8)

    for ax in (a, b):
        ax.set_xticks([]); ax.set_yticks([])
    handles = [plt.Line2D([], [], c="#ff3b3b", lw=0.8, label="MODIS fire label"),
               plt.Line2D([], [], c="white", lw=1.2, label="patch, 512 × 512 px (5.12 km)"),
               plt.Line2D([], [], c="cyan", ls="--", lw=1.2, label="neighbour to the right"),
               plt.Line2D([], [], c="yellow", ls=":", lw=1.2, label="neighbour below")]
    leg = fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6.5, frameon=False,
                     facecolor="none", handlelength=2.2)
    for h in leg.legend_handles:                                          # hvite/gule linjer synes ikke på hvit side
        if h.get_color() in ("white", "yellow"):
            h.set_path_effects([matplotlib.patheffects.withStroke(linewidth=2.4, foreground="0.4")])
    plt.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.06, 1, 0.97))
    fig.savefig(path, dpi=300); plt.close(fig)
    print(f"scene {scene}: {W * PX_KM:.0f}x{H * PX_KM:.0f} km, patch {patch} -> {path}", flush=True)


if __name__ == "__main__":
    if "--thesis" in sys.argv:
        import matplotlib.patheffects
        with zipfile.ZipFile(dataset_path()) as zf:
            thesis_map(zf)
        sys.exit()
    scenes = [int(s) for s in sys.argv[1:]] or [1, 2, 3, 4]
    with zipfile.ZipFile(dataset_path()) as zf:
        for scene in scenes:
            rgb, lab, rows, cols = stitch(zf, scene)
            H, W = lab.shape
            ext = (0, W * PX_KM, H * PX_KM, 0)
            fig, ax = plt.subplots(figsize=(14, 14 * H / W + 0.8))
            ax.imshow(stretch(rgb), extent=ext)
            ax.contour(np.linspace(0, W * PX_KM, W), np.linspace(0, H * PX_KM, H), lab.astype(float), [0.5],
                       colors="#ff3b3b", linewidths=1.2)
            ax.plot([], [], c="#ff3b3b", label="ground truth (MODIS active fire)")
            ax.legend(loc="upper right", fontsize=9)
            ax.set(xlabel="km", ylabel="km",
                   title=f"Sen2Fire scene {scene} ({NAMES[scene]}): {rows}×{cols} patches stitched, "
                         f"{W * PX_KM:.0f}×{H * PX_KM:.0f} km, true colour (B4/B3/B2)")
            plt.tight_layout(); fig.savefig(f"images/scenes/scene{scene}_rgb.png", dpi=150); plt.close(fig)
            print(f"scene {scene}: {rows}x{cols} patcher -> {W}x{H} px ({W * PX_KM:.0f}x{H * PX_KM:.0f} km), "
                  f"brann {lab.mean():.1%} -> images/scenes/scene{scene}_rgb.png", flush=True)
