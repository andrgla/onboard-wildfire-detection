"""Figur til evalueringsavsnittet i oppgaven (4.3.3): hvordan en modell scores på en hel scene.

Ingen ML, kjøres lokalt fra model/ med ../.venv/bin/python. Leser ../results/scene_eval_<RUN>.npz fra
server/eval_spatial.py (SAVE_NPZ=<RUN>, testscenen: sannsynlighet per piksel, cellescore, terskel fra val) og
bakgrunnen i ekte farger rett fra Sen2Fire-zip-en (samme strekk som hotpixel_scene4.png).

    ../.venv/bin/python scene_eval_fig.py [RUN]     (standard: cloudscout_arch_mobilenet_aspp_w0.5_s0)
    -> ../thesis/thesis_text/images/scene_eval.png

Fire paneler: (a) overlapp i et hjørne av scenen (antall patcher per piksel), (b) sammensydd sannsynlighet per
piksel, (c) snittsannsynlighet per ~1 km-celle med terskelen på fargeskalaen, (d) utfall per celle (treff/FP/FN,
samme kategorier og farger som hotpixel_eval.py).
"""

import sys
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from hotpixel_eval import E, load_scene
from sen2fire_dataset import dataset_path

RUN = (sys.argv[1:] or ["cloudscout_arch_mobilenet_aspp_w0.5_s0"])[0]
OUT = "../thesis/thesis_text/images/scene_eval.png"
CYAN = "#00c8d7"


def scalebar(ax, x0, y0, km, color="white"):
    ax.plot([x0, x0 + km], [y0, y0], c=color, lw=1.5, solid_capstyle="butt")
    ax.text(x0 + km / 2, y0 - 0.6 * km / 10, f"{km:g} km", color=color, ha="center", va="bottom", fontsize=5.5)


if __name__ == "__main__":
    z = np.load(f"results/scene_eval_{RUN}.npz")
    prob, score, true, pred = z["prob"].astype(np.float32), z["cell_score"], z["true"], z["pred"]
    ys, xs, thr, km = z["ys"], z["xs"], float(z["thr"]), float(z["px_km"])
    rows, cols, step, size = int(z["rows"]), int(z["cols"]), int(z["stride"]), int(z["size"])
    with zipfile.ZipFile(dataset_path()) as zf:
        _, mask, rgb = load_scene(zf, 4)
    assert mask.shape == z["mask"].shape and (mask == z["mask"]).mean() > 0.999, "zip og npz er ulike scener?"
    lo, hi = np.percentile(rgb, [1, 99], axis=(0, 1))
    img = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1) ** 0.8
    grey = 0.3 + 0.4 * (img @ np.array([0.299, 0.587, 0.114]))
    h, w = prob.shape
    ext = (0, w * km, h * km, 0)
    up = lambda a: np.repeat(np.repeat(a, np.diff(ys), axis=0), np.diff(xs), axis=1)
    contour = lambda ax: ax.contour(np.linspace(0, w * km, w), np.linspace(0, h * km, h), z["mask"].astype(float),
                                    [0.5], colors=CYAN, linewidths=0.5)

    # Antall patcher som dekker hver piksel (1, 2 eller 4), fra rutenettet
    cnt = np.zeros((h, w), int)
    for r in range(rows):
        for c in range(cols):
            cnt[r * step:r * step + size, c * step:c * step + size] += 1
    crop = step + size                                                   # nøyaktig 2 x 2 patcher i øvre venstre hjørne
    assert set(np.unique(cnt)) == {1, 2, 4}

    plt.rcParams.update({"font.size": 6.5, "axes.titlesize": 7})
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 2 * 3.15 * h / w + 0.35))
    a, b, c, d = axes.ravel()

    # (a) overlapp
    shade = np.choose(cnt[:crop, :crop] - 1, [0.0, 0.45, 0.0, 0.8])       # 1 -> 0, 2 -> 0.45, 4 -> 0.8
    a.imshow(grey[:crop, :crop], cmap="gray", vmin=0, vmax=1, extent=(0, crop * km, crop * km, 0))
    a.imshow(np.ma.masked_where(shade == 0, shade), cmap="Blues", vmin=0, vmax=1, alpha=0.75,
             extent=(0, crop * km, crop * km, 0), interpolation="nearest")
    for (r, cc), col, ls in [((0, 0), "white", "-"), ((0, 1), "#ffe000", "--"), ((1, 0), "#ff7f0e", ":"),
                             ((1, 1), "#d62728", "-.")]:
        a.add_patch(Rectangle((cc * step * km, r * step * km), size * km, size * km, fill=False, ec=col, ls=ls, lw=1))
    a.annotate("", xy=(step * km, (size + 12) * km), xytext=(size * km, (size + 12) * km),
               arrowprops=dict(arrowstyle="<->", color="white", lw=0.8, shrinkA=0, shrinkB=0))
    a.text((step + size) / 2 * km, (size + 22) * km, "32 px\n1.28 km", color="white", ha="center", va="top", fontsize=5.5)
    for v, lab in [(0.45, "2 patches"), (0.8, "4 patches")]:
        a.plot([], [], "s", c=plt.cm.Blues(v), label=lab)
    a.legend(loc="lower right", fontsize=5.5, framealpha=0.9, handletextpad=0.3, borderpad=0.3)
    a.set_title("(a) Overlapping patches, top-left corner")

    # (b) sammensydd sannsynlighet per piksel
    b.imshow(grey, cmap="gray", vmin=0, vmax=1, extent=ext)
    b.imshow(prob, cmap="Reds", vmin=0, vmax=1, alpha=0.8 * prob, extent=ext)
    contour(b)
    b.add_patch(Rectangle((0, 0), crop * km, crop * km, fill=False, ec="white", lw=0.8))
    b.plot([], [], c=CYAN, lw=0.8, label="MODIS fire label")
    b.legend(loc="lower left", fontsize=5.5, framealpha=0.9)
    scalebar(b, w * km * 0.72, h * km * 0.95, 20)
    b.set_title("(b) Stitched fire probability per pixel")

    # (c) snittsannsynlighet per celle
    b_ = c.imshow(up(score), cmap="Reds", vmin=0, vmax=1, extent=ext, interpolation="nearest")
    contour(c)
    cax = c.inset_axes([0.05, 0.90, 0.35, 0.035])
    cb = fig.colorbar(b_, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(labelsize=5, colors="black", length=2)
    cb.ax.axvline(thr, c="black", lw=1.2)
    cax.text(thr, -2.6, f"threshold {thr:.2f}", color="black", ha="right", va="top", fontsize=5.5,
             transform=cax.get_xaxis_transform())
    c.set_title("(c) Mean probability per cell of about 1 km")

    # (d) utfall per celle, som hotpixel_scene4.png
    dil = E["dilate"]
    near_t, near_p = dil(true, 1), dil(pred, 1)
    cat = np.full(pred.shape, np.nan)
    cat[pred & true] = 0
    cat[pred & ~true & near_t] = 1
    cat[pred & ~near_t] = 2
    cat[true & ~pred & near_p] = 3
    cat[true & ~near_p] = 4
    d.imshow(img, extent=ext)
    d.imshow(up(cat), cmap=E["CMAP"], vmin=-0.5, vmax=4.5, alpha=0.8, extent=ext, interpolation="nearest")
    for i, name in enumerate(E["CATS"]):
        d.plot([], [], "s", c=E["CMAP"](i), label=name)
    d.legend(loc="lower left", fontsize=5.5, framealpha=0.9, handletextpad=0.3, borderpad=0.3)
    d.set_title("(d) Cells at or above the threshold")

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4)
    fig.savefig(OUT, dpi=300); plt.close(fig)
    print(f"{RUN}: terskel {thr:.3f}, test F1 {float(z['f1_r0']):.3f} / ≤1 km {float(z['f1_r1']):.3f}, "
          f"OT {float(z['ot_cost_km']):.2f} km -> {OUT}")
