"""Oppgavefigur: oppløsningssveipet, samme modell og oppskrift med input fra 10 m til 320 m, valideringsscenen.

Ingen ML, kjøres på Mac-en fra model/. Leser seed-linjene i server/logs/fullres/ (kopiert fra grenen autoresearch/dec13;
trent på GPU-serveren med fullres/train.py (128 px) og fullres/train_fullres.py med
RES=512|256|64|32|16, 12 bånd uten aerosol, samme oppskrift). Sannsynligheten skaleres til 128 px (snitt ned fra 512/256,
nærmeste nabo opp fra 64/32/16) og scores med prepare.py sin scenemetrikk mot 128 px-fasiten, terskel valgt på
valideringsscenen.
  ../.venv/bin/python fullres_fig.py   ->  ../thesis/thesis_text/images/fullres_vs_128.png
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LOGS = Path("server/logs/fullres")
OUT = Path("../thesis/thesis_text/images/fullres_vs_128.png")
RES = [512, 256, 128, 64, 32, 16]                      # fin -> grov
GSD = {r: 10 * 512 // r for r in RES}                  # meter per piksel: 10, 20, ..., 320
DOWN = (256, 64, 32, 16)
MODELS = [  # (etikett, farge fra oppgavepaletten som i quality_figs.py: peach, plum, magenta, {oppløsning: loggmønster})
    ("MobileNet-ASPP ×0.5", "#f49575",
     {128: "ar_baseline_*.log", 512: "fullres_ar_*.log", **{r: f"down_aspp_{r}.log" for r in DOWN}}),
    ("CloudScout d4 ×0.5", "#55083d",
     {128: "light_cs_128.log", 512: "light_cs_512.log", **{r: f"down_cs_{r}.log" for r in DOWN}}),
    ("MobileNet-U-Net ×0.25", "#a92d7b",
     {128: "light_mu_128.log", 512: "light_mu_512.log", **{r: f"down_mu_{r}.log" for r in DOWN}}),
]
METRICS = [("val_f1_r1", "(a) F1 within 1 km"), ("val_f1", "(b) Strict cell-F1"), ("val_ap", "(c) Cell AP")]
INK, INK2, GRID, SURF = "#1a1a1a", "#52514e", "#e4e3df", "#ffffff"
LINE = re.compile(r"^seed \d+: val_f1 ([\d.]+)\s+val_f1_r1 ([\d.]+)\s+val_ap ([\d.]+)")
KEYS = ["val_f1", "val_f1_r1", "val_ap"]  # rekkefølgen i logglinjen


def runs(pattern):
    """Alle ferdige seed-linjer i loggene som matcher mønsteret -> {metrikk: array}."""
    rows = [tuple(map(float, m.groups())) for f in sorted(LOGS.glob(pattern))
            for m in map(LINE.match, f.read_text().splitlines()) if m]
    return {k: np.array([r[i] for r in rows]) for i, k in enumerate(KEYS)}


data = [(name, col, {r: runs(p) for r, p in pats.items()}) for name, col, pats in MODELS]
missing = [(n, r) for n, _, d in data for r in RES if not len(d[r]["val_f1"])]
assert not missing, f"mangler logger: {missing}"

plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "legend.frameon": False, "savefig.dpi": 300,
                     "font.family": "sans-serif"})
fig, axes = plt.subplots(1, len(METRICS), figsize=(7.2, 2.7))
rng = np.random.default_rng(0)
offs = {name: o for (name, _, _), o in zip(data, (-0.06, 0.0, 0.06))}  # litt sideforskyvning (log2) mot overlapp
for ax, (key, title) in zip(axes, METRICS):
    for name, col, d in data:
        xs = np.array([GSD[r] * 2 ** offs[name] for r in RES])
        for x, r in zip(xs, RES):
            v = d[r][key]
            ax.scatter(x * 2 ** rng.uniform(-0.04, 0.04, len(v)), v, s=7, color=col, alpha=0.45, lw=0, zorder=2)
        ax.plot(xs, [d[r][key].mean() for r in RES], color=col, lw=1.4, marker="o", ms=3.5, mec=SURF, mew=0.6,
                zorder=3, label=name)
    ax.set_xscale("log", base=2)
    ax.set_xticks([GSD[r] for r in RES], [str(GSD[r]) for r in RES])
    ax.minorticks_off()
    ax.axvline(40, color=INK2, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel("Input pixel size (m)")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
axes[0].set_ylabel("Validation scene")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.92))
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor=SURF)
print(f"-> {OUT}")
for name, _, d in data:
    print(name, " ".join(f"{GSD[r]}m:{d[r]['val_f1'].mean():.3f}/{d[r]['val_f1_r1'].mean():.3f}/{d[r]['val_ap'].mean():.3f}"
                         f"(n={len(d[r]['val_f1'])})" for r in RES))
