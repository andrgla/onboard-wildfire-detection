"""Latens på Jetson Orin (AGX Orin og Orin Nano) mot GPU-frekvens, fra frekvenssveipet til Nicolai (AAU), 2026-11-27.

Data (data/*.csv.gz, gzip av rådataene fra all_models.zip, ellers uendret): kolonnene model, gpu_mhz, ms.
10 000 kjøretider per frekvens, 10 oppvarmingskjøringer per frekvens, CPU- og minneklokke låst til maks.
Prefiks agx_ = Jetson AGX Orin (306–1300 MHz), sat1/2/3/5_ = fire Orin Nano-kort (306–1020 MHz); hver modell er
målt på ett av Nano-kortene, så kort-til-kort-variasjon ligger i sammenligningen mellom modeller på Nano.
Alle modellene er 13-bånds-originalene, seed 0.

Kjøres på Mac-en fra model/edge/orin/ (bare csv og matplotlib, ingen ML):
    ../../../.venv/bin/python orin_plots.py
Leser også ../../results/spatial.csv (test-F1 ≤1 km, snitt over seeds).
Skriver:
    summary.csv                       median, snitt, sd, p1/p5/p95/p99 per modell, enhet og frekvens
    reports/orin_freq_latency.png     latens mot GPU-frekvens for de tre valgte modellene, begge enheter
    reports/orin_latency_dist.png     fordelingen av latens ved maks frekvens for de tre (ECDF)
    reports/orin_f1_vs_latency.png    test-F1 ≤1 km mot median latens ved maks frekvens, alle 26 modeller
    reports/orin_density_agx.png      tetthet av kjøretid på AGX Orin ved 306/510/714/1020 MHz, de tre modellene
                                      (kopi til ../../../thesis/thesis_text/images/orin_density_agx.png)
"""

import csv
import glob
import gzip
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DEVICES = {"agx": "Jetson AGX Orin", "nano": "Jetson Orin Nano"}
# De tre modellene til beregningstidsanalysen: alle i toppgruppen på kvalitet, ~3x fra hverandre i MAC, ulik bygning
PICK = {"cloudscout_arch_mobilenet_aspp_w0.5_s0": "MobileNet-ASPP ×0.5",
        "cloudscout_arch_dilated_fcn_s0": "Dilated FCN",
        "cloudscout_arch_resnet_unet_w0.5_s0": "ResNet-U-Net ×0.5"}
COLORS = ["#257de0", "#f47230", "#00b894"]   # kategoriske plasser 1–3, validert (dataviz validate_palette.js)
INK, MUTED, GRID = "#1a1a1a", "#8a8a8a", "#e6e6e6"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})


# --- Les rådata: (enhet, modell) -> {MHz: array med ms} ---
raw, board = defaultdict(dict), {}
for f in sorted(glob.glob("data/*.csv.gz")):
    pre, model = re.match(r"(agx|sat\d)_(.+)\.csv\.gz$", os.path.basename(f)).groups()
    dev = "agx" if pre == "agx" else "nano"
    board[(dev, model)] = pre
    per = defaultdict(list)
    with gzip.open(f, "rt") as fh:
        for r in csv.DictReader(fh):
            assert r["model"] == model, (f, r["model"])
            per[float(r["gpu_mhz"])].append(float(r["ms"]))
    raw[(dev, model)] = {mhz: np.array(v) for mhz, v in sorted(per.items())}

# --- Oppsummering per modell, enhet og frekvens ---
rows = []
for (dev, model), per in sorted(raw.items()):
    for mhz, v in per.items():
        p = np.percentile(v, [1, 5, 50, 95, 99])
        rows.append(dict(device=dev, board=board[(dev, model)], model=model, gpu_mhz=mhz, n=len(v),
                         median_ms=p[2], mean_ms=v.mean(), sd_ms=v.std(), p1_ms=p[0], p5_ms=p[1],
                         p95_ms=p[3], p99_ms=p[4], max_ms=v.max()))
with open("summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

models = sorted({m for _, m in raw})
assert all((d, m) in raw for d in DEVICES for m in models), "mangler modell på en av enhetene"
for m in PICK:
    assert m in models, m
os.makedirs("reports", exist_ok=True)


# --- Figur 1: latens mot GPU-frekvens, median med p5–p95-bånd ---
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, (dev, title) in zip(axes, DEVICES.items()):
    for (m, label), c in zip(PICK.items(), COLORS):
        per = raw[(dev, m)]
        f = np.array(list(per))
        med = np.array([np.median(v) for v in per.values()])
        lo = np.array([np.percentile(v, 5) for v in per.values()])
        hi = np.array([np.percentile(v, 95) for v in per.values()])
        ax.fill_between(f, lo, hi, color=c, alpha=0.18, lw=0)
        ax.plot(f, med, color=c, lw=2, marker="o", ms=4, label=label)
        ax.annotate(f"{med[-1]:.1f} ms", (f[-1], med[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_title(title, color=INK, fontsize=10)
    ax.set_xlabel("GPU clock (MHz)")
    ax.set_ylim(bottom=0)
    ax.margins(x=0.12)
axes[0].set_ylabel("Latency per patch (ms)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3)
fig.suptitle("Inference latency vs. GPU clock (median, band = 5th–95th percentile, 10 000 runs per step)",
             fontsize=10, color=INK)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig("reports/orin_freq_latency.png", dpi=200)
plt.close(fig)


# --- Figur 2: jitter ved maks frekvens (ECDF av latens relativt til medianen), de tre modellene ---
# Fordelingene er så smale (p99 ~1 % over medianen) at de ikke synes på en felles ms-akse.
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, (dev, title) in zip(axes, DEVICES.items()):
    for (m, label), c in zip(PICK.items(), COLORS):
        per = raw[(dev, m)]
        fmax = max(per)
        v = np.sort(per[fmax])
        rel = (v / np.median(v) - 1) * 100
        ax.step(rel, np.arange(1, len(v) + 1) / len(v), where="post", color=c, lw=2,
                label=f"{label} (median {np.median(v):.2f} ms)")
        ax.plot(np.percentile(rel, 99), 0.99, "o", ms=6, color=c, mec="white", mew=1.5, zorder=3)
    ax.set_title(f"{title} at {fmax:.0f} MHz", color=INK, fontsize=10)
    ax.set_xlabel("Latency relative to median (%)")
    ax.set_xlim(-3, 4)
    ax.axhline(0.99, color=MUTED, lw=0.8, ls=":")
    ax.text(-2.9, 0.975, "p99", va="top", fontsize=7, color=MUTED)
    ax.legend(loc="lower right", fontsize=7.5)
axes[0].set_ylabel("Fraction of runs ≤ latency")
fig.tight_layout()
fig.savefig("reports/orin_latency_dist.png", dpi=200)
plt.close(fig)


# --- Figur 3: kvalitet mot latens ved maks frekvens, alle modeller ---
spatial = {r["name"]: r for r in csv.DictReader(open("../../results/spatial.csv"))}
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, (dev, title) in zip(axes, DEVICES.items()):
    for m in models:
        q = spatial[re.sub(r"_s\d+$", "", m)]
        f1, sd = float(q["test_f1_r1"]), float(q["test_f1_r1_sd"])
        per = raw[(dev, m)]
        lat = np.median(per[max(per)])
        if m in PICK:
            c = COLORS[list(PICK).index(m)]
            ax.errorbar(lat, f1, yerr=sd, fmt="o", ms=8, color=c, mec="white", mew=1.5, elinewidth=1, zorder=3)
            ax.annotate(PICK[m], (lat, f1), xytext=(-8, -12) if "ResNet" in PICK[m] else (6, 6), ha="right" if "ResNet" in PICK[m] else "left",
                        textcoords="offset points", fontsize=8, color=INK)
        else:
            ax.plot(lat, f1, "o", ms=6, color="#b4b4b4", mec="white", mew=1, zorder=2)
    ax.set_xscale("log")
    ax.set_title(f"{title} at max GPU clock", color=INK, fontsize=10)
    ax.set_xlabel("Median latency per patch (ms, log scale)")
axes[0].set_ylabel("Test F1 within 1 km (mean ± sd, 2 seeds)")
fig.tight_layout()
fig.savefig("reports/orin_f1_vs_latency.png", dpi=200)
plt.close(fig)


# --- Figur 4: tetthet av kjøretid på AGX Orin ved fire frekvenser, én rute per valgt modell ---
# Samme oppsett som Nicolais plots/density_agx_*.pdf, men i oppgavepaletten (SERIES, ../RESULTS.md «Plot colours»)
# og de tre modellene side om side. Hver rute har egen x-akse (latensen er ~4x fra hverandre).
# 306 MHz: plomme (#5) i stedet for mørk skifer, som lignet grågrønn. 1020 MHz: himmel-teal (#6) i stedet for grågrønn,
# som er nesten lik magenta (714 MHz) for fargeblinde.
SERIES = ["#55083d", "#f49575", "#a92d7b", "#2fa3b0"]
DENS_MHZ = [306.0, 510.0, 714.0, 1020.0]
fig, axes = plt.subplots(1, 3, figsize=(9, 3.0))
for ax, (m, label) in zip(axes, PICK.items()):
    per = raw[("agx", m)]
    allv = np.concatenate([per[f] for f in DENS_MHZ])
    lo, hi = np.percentile(allv, [0.05, 99.95])
    bins = np.linspace(lo, hi, 160)
    for f, c in zip(DENS_MHZ, SERIES):
        ax.hist(per[f], bins=bins, density=True, histtype="stepfilled", color=c, alpha=0.75, lw=0,
                label=f"{f:.0f} MHz")
    ax.set_title(f"{label} (AGX Orin)", color=INK, fontsize=9.5)
    ax.set_xlabel("Execution time per patch (ms)")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Probability density")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.91))
fig.savefig("reports/orin_density_agx.png", dpi=250)
fig.savefig("../../../thesis/thesis_text/images/orin_density_agx.png", dpi=250)
plt.close(fig)


# --- Konsollutskrift: de tre ved maks og min frekvens ---
for dev in DEVICES:
    for m in PICK:
        per = raw[(dev, m)]
        lo_f, hi_f = min(per), max(per)
        print(f"{dev:4s} {board[(dev, m)]:4s} {PICK[m]:22s} {hi_f:.0f} MHz: median {np.median(per[hi_f]):.2f} ms, "
              f"p99 {np.percentile(per[hi_f], 99):.2f} | {lo_f:.0f} MHz: median {np.median(per[lo_f]):.2f} ms")
print("-> summary.csv, reports/orin_{freq_latency,latency_dist,f1_vs_latency}.png")
