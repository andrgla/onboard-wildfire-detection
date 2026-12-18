"""Tre figurer fra results/queue/queue_data.json (queue_data.py), i samme stil som model/result_figs.py (oppgavens palett).

Kjør fra model/link/:  ../../.venv/bin/python queue_figs.py
  -> ../../thesis/thesis_text/images/queue_vs_imaging.png   (<fig:queue_imaging>, 5.3)
     ../../thesis/thesis_text/images/ground_processing.png  (<fig:ground_proc>, 5.3)
     results/queue/queue_timeline.png                       (mekanismen for én overflyvning, ikke i oppgaven)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "../../thesis/thesis_text/images"
OUT_REPO = HERE / "results/queue"
D = json.loads((OUT_REPO / "queue_data.json").read_text())

SLATE, PEACH, MAGENTA, TEAL, PLUM = "#1a2f38", "#f49575", "#a92d7b", "#516e6f", "#55083d"
INK, INK2, GRID, SURF, TINT = "#1a1a1a", "#52514e", "#e4e3df", "#ffffff", "#f6f1ee"
TEAL_RAMP = ["#a9c1c1", "#76999a", "#516e6f", "#2c4243"]
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 300, "font.family": "sans-serif"})


def tfmt(v, _=None):
    if v < 60:
        return "{:g} s".format(v)
    if v < 3600:
        return "{:g} min".format(round(v / 60, 1))
    if v < 86400:
        return "{:g} h".format(round(v / 3600, 1))
    return "{:g} d".format(round(v / 86400, 1))


def time_axis(ax, ticks, axis="y"):
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(tfmt))
    a.set_minor_formatter(NullFormatter())


REF = "cloudscout_arch_mobilenet_aspp_w0.5_s0"
cnn = D["cnn"]
d2d = np.array(sorted(c["d2d_p50"] for c in cnn.values()))
NC = len(d2d)
NAMES = {"core": "(a) 3 core stations", "ksat": "(b) 26 KSAT stations"}

# ------------------------------------------------------------------ Fig 1: tid til varsel mot avbildingsandel
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
for ax, k in zip(axes, ("core", "ksat")):
    sw = D["sweep"][k]
    x = np.array([s["d"] for s in sw]) * 100
    raw = np.array([np.percentile(s["raw"], [5, 50, 95]) for s in sw])
    bf = np.array([np.median(s["b_fifo"][REF]) for s in sw])
    bp = np.array([np.median(s["b_prio"][REF]) for s in sw])
    lim = D["limit"][k] * 100
    xmax = lim * 1.3
    ax.set_yscale("log")
    ax.set_ylim(2, 6 * 3600)
    ax.set_xlim(0, xmax)
    ax.axvspan(lim, xmax, color=TINT, lw=0, zorder=0)
    ax.axvline(lim, color=INK2, lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax.text(lim + (xmax - lim) * 0.1, 3.0 * 3600, "imaging\nfaster than\ndownlink:\nqueue grows\nwithout\nbound",
            fontsize=6.3, color=INK2, va="top", style="italic")
    ax.text(lim, 1.8, "{:.1f} %".format(lim), fontsize=6.5, color=INK2, ha="center", va="top")
    ax.fill_between(x, raw[:, 0], raw[:, 2], color=TEAL, alpha=0.18, lw=0, step="mid")
    ax.plot(x, raw[:, 1], color=TEAL, lw=2, drawstyle="steps-mid", zorder=3)
    ax.plot(x, bf, color=PEACH, lw=1.3, ls=(0, (3, 2)), drawstyle="steps-mid", zorder=4)
    ax.plot(x, bp, color=PEACH, lw=2, zorder=3)
    ax.fill_between([0, xmax], d2d.min(), d2d.max(), color=PLUM, alpha=0.14, lw=0)
    ax.plot([0, xmax], [np.median(d2d)] * 2, color=PLUM, lw=2)
    ax.set_title(NAMES[k])
    ax.set_xlabel("Share of each orbit spent imaging (%)")
    if k == "core":
        ax.text(0.2, 1.2 * 3600, "raw scene,\nfirst in first out", fontsize=6.8, color=TEAL, va="bottom", fontweight="bold")
        ax.annotate("+1 orbit per\nmissed pass", (2.6, 2.75 * 3600), xytext=(-4, -46), textcoords="offset points", fontsize=6.5, color=INK2, ha="right",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
        ax.annotate("on board → stations,\nsent first", (0.2, bp[0]), xytext=(0, -5), textcoords="offset points",
                    fontsize=6.8, color="#c76a45", va="top", fontweight="bold")
        ax.text(0.2, d2d.max() * 1.15, "on board → user terminal ({} CNNs)".format(NC), fontsize=6.8, color=PLUM,
                va="bottom", fontweight="bold")
    else:
        ax.text(0.8, 30 * 60, "raw scene,\nfirst in first out", fontsize=6.8, color=TEAL, fontweight="bold", va="center")
        ax.annotate("on board → stations,\nqueued behind the rest\n(dashed: same as raw)", (x[8], bf[8]), xytext=(10, -48),
                    textcoords="offset points", fontsize=6.5, color="#c76a45", ha="left",
                    arrowprops=dict(arrowstyle="-", color="#c76a45", lw=0.6))
        ax.text(5.5, bp[0] * 1.15, "on board → stations, sent first", fontsize=6.8, color="#c76a45", va="bottom",
                fontweight="bold")
    time_axis(ax, [5, 10, 30, 60, 300, 900, 3600, 3 * 3600])
axes[0].set_ylabel("Time to alert / raw scene on ground")
h = [plt.Line2D([], [], color=TEAL, lw=2, label="median"),
     plt.Rectangle((0, 0), 1, 1, color=TEAL, alpha=0.18, lw=0, label="5th–95th percentile (raw)"),
     plt.Rectangle((0, 0), 1, 1, color=PLUM, alpha=0.14, lw=0, label="range over {} CNNs (D2D)".format(NC))]
fig.legend(handles=h, loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
fig.subplots_adjust(left=0.1, right=0.99, top=0.92, bottom=0.25, wspace=0.1)
fig.savefig(OUT / "queue_vs_imaging.png")
plt.close(fig)

# ------------------------------------------------------------------ Fig 2: mekanismen, én overflyvning
ts = D["timeseries"]
t = np.array(ts["t_min"])
vis, img = np.array(ts["vis"]), np.array(ts["img"])
fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True)
sel = (t >= -40) & (t <= 185)
t, vis, img = t[sel], vis[sel], img[sel]
for ax, d in zip(axes, (0.02, 0.025)):
    q = np.array(ts["q_{}".format(d)])[sel]
    edges = np.flatnonzero(np.diff(np.concatenate([[0], vis.astype(int), [0]])))
    for a_, b_ in zip(edges[::2], edges[1::2]):
        ax.axvspan(t[a_], t[min(b_, len(t) - 1)], color=TEAL, alpha=0.35, lw=0, zorder=0)
    ax.fill_between(t, 0, q, color=SLATE, alpha=0.08, lw=0, zorder=1)
    ax.plot(t, q, color=SLATE, lw=1.2, zorder=2)
    ax.plot(t, np.where(img, -2.5, np.nan), color=INK2, lw=2.5, solid_capstyle="butt")
    ax.axvline(0, color=MAGENTA, lw=1.1, zorder=3)
    qa, dl = ts["qacq_{}".format(d)], ts["deliv_{}".format(d)]
    ax.annotate("fire imaged,\n{:.0f} GB already queued".format(qa), (0, qa), xytext=(-5, 12), textcoords="offset points",
                fontsize=6.5, color=MAGENTA, va="bottom", ha="right")
    ax.plot([dl], [0.4], marker="v", color=MAGENTA, ms=6, mec=SURF, zorder=5, clip_on=False)
    ax.annotate("raw scene on the ground\nafter {:.0f} min".format(dl), (dl, 0.4), xytext=(-6, 4),
                textcoords="offset points", fontsize=6.5, color=MAGENTA, va="bottom", ha="right")
    ax.set_ylim(-5, 58)
    ax.set_ylabel("Queue (GB)")
    ax.set_title("{:.1f} % of each orbit imaged".format(d * 100), fontsize=8)
    ax.set_xlim(t[0], t[-1])
axes[0].text(16, -2.5, "← imaging", fontsize=6, color=INK2, va="center", ha="left")
axes[0].text(57, 55, "core-station\ncontact (~5 min)", fontsize=6.3, color=TEAL, va="top", ha="right")
axes[1].text(158, 55, "next contact,\none orbit later", fontsize=6.3, color=TEAL, va="top", ha="right")
axes[1].set_xlabel("Time since the fire was imaged (min)")
fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.13, hspace=0.35)
fig.savefig(OUT_REPO / "queue_timeline.png")
plt.close(fig)

# ------------------------------------------------------------------ Fig 3: bakkebehandling
fig, ax = plt.subplots(figsize=(7.2, 3.0))
tg = np.logspace(0, np.log10(3 * 3600), 200)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1, 3 * 3600 * 1.25)
ax.set_ylim(3, 8 * 3600)
ax.axhspan(3600, 3 * 3600, color=TINT, lw=0, zorder=0)
ax.text(1.2, 3 * 3600 * 0.93, "near-real-time products today: 1–3 h after acquisition", fontsize=6.5,
        color=INK2, va="top", style="italic")
lines = [("ksat", 0.0, "KSAT, empty queue", TEAL_RAMP[0]), ("ksat", 0.01, "KSAT, 1 % imaged", TEAL_RAMP[1]),
         ("ksat", 0.05, "KSAT, 5 % imaged", TEAL_RAMP[2]), ("core", 0.0, "3 core stations, empty queue", TEAL_RAMP[3])]
for k, d, lab, col in lines:
    s = next(s for s in D["sweep"][k] if abs(s["d"] - d) < 1e-9)
    base = np.median(s["raw"])
    y = base + tg
    ax.plot(tg, y, color=col, lw=2)
    ax.annotate(lab, (1.1, base), xytext=(0, 3), textcoords="offset points", fontsize=6.5, color=col if d or k == "core" else TEAL, va="bottom",
                fontweight="bold", bbox=dict(fc=SURF, ec="none", pad=0.6, alpha=0.85))
ax.fill_between([1, 3 * 3600], d2d.min(), d2d.max(), color=PLUM, alpha=0.14, lw=0)
for v in d2d:
    ax.plot([1, 3 * 3600], [v, v], color=PLUM, lw=0.4, alpha=0.5)
ax.text(3 * 3600 * 0.9, d2d.min() * 0.9, "direct alert, {} CNNs ({:.0f}–{:.0f} s)".format(NC, d2d.min(), d2d.max()),
        fontsize=6.8, color=PLUM, ha="right", va="top", fontweight="bold")
ks0 = np.median(next(s for s in D["sweep"]["ksat"] if s["d"] == 0)["raw"])
x_cross = d2d.max() - ks0
ax.plot([x_cross], [d2d.max()], marker="o", color=INK, ms=4, mec=SURF, zorder=5)
ax.annotate("all {} CNNs win once\nground processing > {:.0f} s".format(NC, x_cross), (x_cross, d2d.max()),
            xytext=(150, 40), textcoords="data", fontsize=6.5, color=INK2, va="center",
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=2, shrinkB=3))
time_axis(ax, [1, 10, 60, 600, 3600, 3 * 3600], "x")
time_axis(ax, [5, 10, 30, 60, 300, 900, 3600, 3 * 3600, 6 * 3600])
ax.set_xlabel("Processing time on the ground before the alert (log scale)")
ax.set_ylabel("Time to alert, raw chain (median)")
fig.subplots_adjust(left=0.1, right=0.99, top=0.97, bottom=0.16)
fig.savefig(OUT / "ground_processing.png")
plt.close(fig)
print("->", OUT)
