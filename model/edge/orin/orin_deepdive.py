"""Dypdykk i kjøretidene fra Orin-frekvenssveipet (Nicolai, AAU, 2026-11-27): hva bestemmer latensen?

Kjøres på Mac-en fra model/edge/orin/ (bare lesing av csv + sporing av grafen med torch.fx, ingen inferens):
    ../../../.venv/bin/python orin_deepdive.py
Leser data/*.csv.gz (som orin_plots.py), ../../results/*.json og archs.csv (MAC), ../reports/arch_tradeoff.csv
(den opprinnelige Jetson Nano med TensorRT FP16) og bygger hver arkitektur i ../../archs.py for å telle operasjoner.

Modeller som sammenlignes for median latens T(f) per modell og enhet:
    BSP (Lyholm et al. 2026, likn. 8):  T = a/f + b                (CPU- og GPU-tid legges sammen)
    myk roofline:                       T = (F^p + (a/f)^p)^(1/p)  (p = 1: BSP uten fast ledd, p -> oo: maks(F, a/f))
F er gulvet (tiden som ikke avhenger av GPU-klokken), a/f er den GPU-bundne delen.
Energi i deep_energy.png er MODELLERT med effektmodellen i Lyholm et al. (P = Pmax (f/fmax)^3), ikke målt.

Skriver reports/deep_*.png og deep_fits.csv. Med --thesis skrives i tillegg deep_floor_ops.png og deep_model_fit.png
uten påstandstitler og med navnene fra oppgaven (sum/myk maks i stedet for BSP/Lyholm) til
../../../thesis/thesis_text/images/orin_{floor_ops,model_fit}.png (<fig:orin_ops>, <fig:orin_fit> i 5.2).
"""

import csv
import glob
import gzip
import json
import os
import re
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

sys.path.insert(0, "../..")
import archs  # noqa: E402

THESIS = "--thesis" in sys.argv
THESIS_DIR = "../../../thesis/thesis_text/images"
DEVICES = {"agx": "Jetson AGX Orin", "nano": "Jetson Orin Nano"}
# Fire grupper etter byggemåte i oppgavepaletten SERIES (../RESULTS.md «Plot colours»): mørk skifer, fersken, magenta,
# og «himmel-teal» #2fa3b0, et lysere og mer mettet trinn av grå-teal (#516e6f lignet både skifer og, for fargeblinde,
# magenta). Alle par skilles for fargeblinde (dataviz validate_palette.js --pairs all: minste CVD ΔE 9,7); egen
# markørform per gruppe (MARK) i tillegg.
GROUPS = {"Plain conv (FCN, CloudScout, dilated)": "#1a2f38", "U-Net": "#f49575", "ResNet-U-Net": "#a92d7b",
          "MobileNet (U-Net, ASPP)": "#2fa3b0"}
MARK = dict(zip(GROUPS, ["o", "s", "D", "^"]))
INK, MUTED, GRID = "#1a1a1a", "#8a8a8a", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})


def group(arch):
    return {"unet": "U-Net", "resnet_unet": "ResNet-U-Net", "mobilenet_unet": "MobileNet (U-Net, ASPP)",
            "mobilenet_aspp": "MobileNet (U-Net, ASPP)"}.get(arch, "Plain conv (FCN, CloudScout, dilated)")


# --- Rådata: (enhet, modell) -> {MHz: ms i kjørerekkefølge} ---
raw = {}
for f in sorted(glob.glob("data/*.csv.gz")):
    pre, model = re.match(r"(agx|sat\d)_(.+)\.csv\.gz$", os.path.basename(f)).groups()
    per = defaultdict(list)
    with gzip.open(f, "rt") as fh:
        for r in csv.DictReader(fh):
            per[float(r["gpu_mhz"])].append(float(r["ms"]))
    raw[("agx" if pre == "agx" else "nano", model)] = {k: np.array(v) for k, v in sorted(per.items())}
models = sorted({m for _, m in raw})

# --- Arkitektur, MAC og antall operasjoner per modell ---
archs_csv = {r["name"]: r for r in csv.DictReader(open("../../results/archs.csv"))}
meta = {}
for m in models:
    c = json.load(open(f"../../results/{m}.json"))["config"]
    if "params" not in c:                                    # cloudscout_best_* mangler disse i json
        r = archs_csv[re.sub(r"_s\d+$", "", m)]
        c.update(ARCH=r["arch"], WIDTH=float(r["width"]), macs=int(r["macs"]))
    meta[m] = dict(arch=c.get("ARCH", "cloudscout"), width=float(c.get("WIDTH", 1.0)), depth=c.get("DEPTH", 3),
                   macs=c["macs"])


def count_ops(arch, depth, width):
    """Noder i torch.fx-grafen (modul- og funksjonskall): én kjerne per node i eager PyTorch.
    `fused` trekker fra BatchNorm og ReLU, som TensorRT smelter inn i konvolusjonen."""
    import torch.fx as fx
    net = archs.build(arch, depth, width).eval()
    mods = dict(net.named_modules())
    eager = fused = 0
    for n in fx.symbolic_trace(net).graph.nodes:
        if n.op in ("placeholder", "output", "get_attr"):
            continue
        t = type(mods[n.target]).__name__ if n.op == "call_module" else getattr(n.target, "__name__", str(n.target))
        if t == "Identity":
            continue
        eager += 1
        fused += t not in ("BatchNorm2d", "ReLU", "relu")
    return eager, fused


for m in models:
    meta[m]["ops"], meta[m]["ops_fused"] = count_ops(meta[m]["arch"], meta[m]["depth"], meta[m]["width"])
    meta[m]["group"] = group(meta[m]["arch"])


def short(m):
    a = meta[m]
    lab = {"fcn_shallow": "FCN", "cloudscout": f"CS d{a['depth']}", "cloudscout_wide": "CS-wide d4",
           "dilated_fcn": "Dilated", "unet": "U-Net", "resnet_unet": "ResNet-U", "mobilenet_unet": "MN-U",
           "mobilenet_aspp": "MN-ASPP"}[a["arch"]]
    lab += "" if a["width"] == 1 else f" ×{a['width']:g}"
    return lab + (" (wass)" if "wass" in m else "")


# --- Tilpasning per modell og enhet ---
def soft(p, f):
    F, a, q = p
    return (F ** q + (a / f) ** q) ** (1 / q)


fit = {}
for (d, m), per in raw.items():
    f = np.array(list(per))
    t = np.array([np.median(v) for v in per.values()])
    sst = ((t - t.mean()) ** 2).sum()
    X = np.c_[1 / f, np.ones_like(f)]
    (a1, b1), *_ = np.linalg.lstsq(X, t, rcond=None)
    best = None
    for q0 in (1.5, 3, 6):
        r = least_squares(lambda p: soft(p, f) - t, [t[-1] * 0.95, (t[0] - t[-1] + 0.1) * f[0], q0],
                          bounds=([0, 1e-3, 1], [100, 1e6, 30]))
        best = r if best is None or r.cost < best.cost else best
    rel = t / t[-1]
    fit[(d, m)] = dict(f=f, t=t, a_bsp=a1, b_bsp=b1, r2_bsp=1 - ((X @ [a1, b1] - t) ** 2).sum() / sst,
                       F=best.x[0], a=best.x[1], p=best.x[2], r2_soft=1 - 2 * best.cost / sst,
                       f2=f[np.argmax(rel <= 1.02)], f5=f[np.argmax(rel <= 1.05)])

os.makedirs("reports", exist_ok=True)


def save(fig, name, thesis=None):
    """thesis: filnavn for kopien i oppgaven (bare med --thesis)."""
    fig.savefig(f"reports/{name}", dpi=200)
    print("->", f"reports/{name}")
    if THESIS and thesis:
        fig.savefig(f"{THESIS_DIR}/{thesis}", dpi=250)
        print("->", f"{THESIS_DIR}/{thesis}")
    plt.close(fig)


def group_legend(fig, **kw):
    h = [plt.Line2D([], [], color=c, marker=MARK[g], lw=2, ms=6, label=g) for g, c in GROUPS.items()]
    fig.legend(handles=h, ncol=4, **kw)


# --- Figur 1: hvor følsom er latensen for GPU-klokken? T(f)/T(fmax) for alle modeller ---
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, (d, title) in zip(axes, DEVICES.items()):
    for m in models:
        r = fit[(d, m)]
        ax.plot(r["f"], r["t"] / r["t"][-1], color=GROUPS[meta[m]["group"]], lw=1.3, alpha=0.85)
    f = r["f"]
    ax.plot(f, f[-1] / f, color=INK, lw=1.2, ls="--")
    ax.annotate("fully GPU-bound (∝ 1/f)", (f[1], f[-1] / f[1]), xytext=(8, 0), textcoords="offset points",
                fontsize=7.5, color=INK)
    ax.set_title(title, color=INK, fontsize=10)
    ax.set_xlabel("GPU clock (MHz)")
    ax.set_ylim(0.9, f[-1] / f[0] + 0.15)
axes[0].set_ylabel("Latency relative to max clock")
group_legend(fig, loc="lower center")
fig.suptitle("Most models barely notice the GPU clock: 4.3× lower clock costs MobileNets ~1 %", fontsize=10, color=INK)
fig.tight_layout(rect=(0, 0.07, 1, 1))
save(fig, "deep_clock_sensitivity.png")


# --- Figur 2: latens ved maks klokke mot MAC og mot antall operasjoner ---
def r2(x, y):
    A = np.c_[x, np.ones_like(x)]
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return 1 - ((A @ c - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(), c


fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for d, fill in (("agx", True), ("nano", False)):
    for m in models:
        g = meta[m]["group"]
        kw = dict(marker=MARK[g], ms=6, ls="", mec=GROUPS[g], mew=1.3, mfc=GROUPS[g] if fill else "white", zorder=3)
        axes[0].plot(meta[m]["macs"] / 1e9, fit[(d, m)]["t"][-1], **kw)
        axes[1].plot(meta[m]["ops"], fit[(d, m)]["t"][-1], **kw)
lines = []
for d, ls in (("agx", "-"), ("nano", "--")):
    # gulvet: modeller som allerede er innenfor 2 % av maks-latensen ved ≤ 80 % av maks klokke
    sel = [m for m in models if fit[(d, m)]["f2"] <= 0.8 * fit[(d, m)]["f"][-1]]
    x = np.array([meta[m]["ops"] for m in sel], float)
    y = np.array([fit[(d, m)]["t"][-1] for m in sel])
    rr, c = r2(x, y)
    xs = np.array([0, 180])
    axes[1].plot(xs, c[0] * xs + c[1], color=MUTED, lw=1, ls=ls, zorder=1)
    lines.append(f"{DEVICES[d].replace('Jetson ', '')}: {1e3 * c[0]:.0f} µs/op, R² {rr:.2f} ({len(sel)} floor-bound models)")
    allm = np.array([fit[(d, m)]["t"][-1] for m in models])
    rr_mac, _ = r2(np.log10([meta[m]["macs"] for m in models]), allm)
    rr_ops, _ = r2(np.array([meta[m]["ops"] for m in models], float), allm)
    print(f"{d}: R² mot log10(MAC) {rr_mac:.2f}, mot antall ops {rr_ops:.2f} (alle 26); gulvlinje {lines[-1]}")
axes[0].set_xscale("log")
axes[0].set_xlabel("Multiply–accumulates per patch (G, log scale)")
axes[1].set_xlabel("Operations in the network graph (conv, BN, ReLU, add, cat, pool)" if THESIS else
                   "Operations in the PyTorch graph (conv, BN, ReLU, add, cat, pool)")
axes[1].text(0.02, 0.98, "\n".join(lines), transform=axes[1].transAxes, va="top", fontsize=7.5, color=INK)
axes[0].set_ylabel("Median latency at max GPU clock (ms)")
axes[0].set_title("(a) Against MACs" if THESIS else "Against compute: no pattern", color=INK, fontsize=10)
axes[1].set_title("(b) Against operations" if THESIS else "Against layer count: a straight line", color=INK,
                  fontsize=10)
h = [plt.Line2D([], [], color=c, marker=MARK[g], ls="", ms=6, label=g) for g, c in GROUPS.items()]
h += [plt.Line2D([], [], color=MUTED, marker="o", ls="", mfc=MUTED, label="AGX Orin (filled)"),
      plt.Line2D([], [], color=MUTED, marker="o", ls="", mfc="white", label="Orin Nano (hollow)")]
fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8)
fig.tight_layout(rect=(0, 0.13, 1, 1))
save(fig, "deep_floor_ops.png", thesis="orin_floor_ops.png")


# --- Figur 3: bredde er gratis over kneet (AGX), tre familier ---
FAMS = [("CloudScout d4", [m for m in models if meta[m]["arch"] in ("cloudscout", "cloudscout_wide")
                            and meta[m]["depth"] == 4 and "wass" not in m]),
        ("U-Net", [m for m in models if meta[m]["arch"] == "unet"]),
        ("ResNet-U-Net", [m for m in models if meta[m]["arch"] == "resnet_unet"])]
fig, axes = plt.subplots(1, 3, figsize=(9, 3.3), sharey=False)
for ax, (name, ms) in zip(axes, FAMS):
    ms = sorted(ms, key=lambda m: meta[m]["macs"])
    for m, c in zip(ms, GROUPS.values()):
        r = fit[("agx", m)]
        lab = ("width ×4 (wide)" if meta[m]["arch"] == "cloudscout_wide" else f"width ×{meta[m]['width']:g}")
        ax.plot(r["f"], r["t"], color=c, lw=2, marker="o", ms=3.5, label=f"{lab}, {meta[m]['macs'] / 1e9:.2f} GMAC")
        i = list(r["f"]).index(r["f2"])
        ax.plot(r["f2"], r["t"][i], "o", ms=9, mfc="none", mec=INK, mew=1.2, zorder=4)
    ax.set_title(f"{name} (AGX Orin)", color=INK, fontsize=10)
    ax.set_xlabel("GPU clock (MHz)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7, loc="upper right")
axes[0].set_ylabel("Median latency per patch (ms)")
fig.suptitle("Wider versions run into the same floor, the knee just moves right (circle: lowest clock within 2 % of max-clock latency)",
             fontsize=9, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, "deep_width_free.png")


# --- Figur 4: BSP mot myk roofline på tre modeller ---
EX = ["cloudscout_best_d4_s0", "cloudscout_arch_unet_w0.5_s0", "cloudscout_arch_unet_s0"]
fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
for ax, m in zip(axes, EX):
    for d, c in (("agx", GROUPS["Plain conv (FCN, CloudScout, dilated)"]), ("nano", GROUPS["U-Net"])):
        r = fit[(d, m)]
        fs = np.linspace(r["f"][0], r["f"][-1], 200)
        ax.plot(r["f"], r["t"], "o", color=c, ms=5, zorder=3, label=f"{DEVICES[d].replace('Jetson ', '')}")
        ax.plot(fs, r["a_bsp"] / fs + r["b_bsp"], color=c, lw=1, ls="--")
        ax.plot(fs, soft((r["F"], r["a"], r["p"]), fs), color=c, lw=1.6)
        if THESIS:  # samme symboler og desimaler som teksten (@eq:exec-time, @eq:smooth-max)
            txt = (f"{DEVICES[d].replace('Jetson ', '')}, $q$ = {r['p']:.1f}\n"
                   f"$R^2$ sum {r['r2_bsp']:.2f}, smooth max {r['r2_soft']:.2f}")
        else:
            txt = f"{d.upper()}: R² BSP {r['r2_bsp']:.2f}, soft {r['r2_soft']:.3f} (p={r['p']:.1f})"
        ax.text(0.98, 0.95 - (0.19 if THESIS else 0.12) * (d == "nano"), txt,
                transform=ax.transAxes, ha="right", va="top", fontsize=6.8, color=INK)
    title = short(m).replace("CS d", "CloudScout d") if THESIS else short(m)
    ax.set_title(f"{title} ({meta[m]['macs'] / 1e9:.1f} GMAC)", color=INK, fontsize=10)
    ax.set_xlabel("GPU clock $f_p$ (MHz)" if THESIS else "GPU clock (MHz)")
    ax.set_ylim(bottom=0)
    if THESIS:  # plass over kurvene til R²-tekstene
        ax.set_ylim(top=1.55 * max(max(fit[(d, m)]["t"]) for d in ("agx", "nano")))
axes[0].set_ylabel("Median latency (ms)")
if THESIS:
    h = [plt.Line2D([], [], color=MUTED, ls="--", label=r"sum: $a/f_p + T_\mathrm{sync}$"),
         plt.Line2D([], [], color=MUTED, lw=1.6, label=r"smooth max: $(T_\mathrm{sync}^{\,q} + (a/f_p)^q)^{1/q}$")]
else:
    h = [plt.Line2D([], [], color=MUTED, ls="--", label="BSP: a/f + b (Lyholm et al.)"),
         plt.Line2D([], [], color=MUTED, lw=1.6, label="soft roofline: (F^p + (a/f)^p)^(1/p)")]
h += [plt.Line2D([], [], color=c, marker="o", ls="", label=DEVICES[d]) for d, c in
      (("agx", GROUPS["Plain conv (FCN, CloudScout, dilated)"]), ("nano", GROUPS["U-Net"]))]
fig.legend(handles=h, loc="lower center", ncol=4, fontsize=8)
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "deep_model_fit.png", thesis="orin_model_fit.png")
for d in DEVICES:
    print(f"{d}: median R² BSP {np.median([fit[(d, m)]['r2_bsp'] for m in models]):.3f}, "
          f"myk {np.median([fit[(d, m)]['r2_soft'] for m in models]):.3f}, median p {np.median([fit[(d, m)]['p'] for m in models]):.1f}")


# --- Figur 5: modellert energi mot latensstraff når klokken senkes ---
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, (d, title) in zip(axes, DEVICES.items()):
    for m in models:
        r = fit[(d, m)]
        lat = r["t"] / r["t"][-1]
        e = (r["f"] / r["f"][-1]) ** 3 * r["t"] / r["t"][-1]
        c = GROUPS[meta[m]["group"]]
        ax.plot(lat, e, color=c, lw=1.2, alpha=0.85, marker=MARK[meta[m]["group"]], ms=3)
        i = list(r["f"]).index(r["f2"])
        ax.plot(lat[i], e[i], "o", ms=7, mfc="none", mec=INK, mew=0.9, zorder=4)
    ax.axvline(1.05, color=MUTED, lw=0.8, ls=":")
    ax.text(1.06, 1.05, "+5 % latency", fontsize=7.5, color=MUTED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1, 1.1, 1.25, 1.5, 2, 3, 4], ["1", "1.1", "1.25", "1.5", "2", "3", "4"])
    ax.minorticks_off()
    ax.set_xlabel("Latency relative to max clock (log scale)")
    ax.set_title(title, color=INK, fontsize=10)
axes[0].set_ylabel("GPU dynamic energy per patch\nrelative to max clock (modelled)")
group_legend(fig, loc="lower center")
fig.suptitle("Modelled energy per patch as the clock drops (each path: max clock top left, 306 MHz at the bottom)\n"
             "P = Pmax·(f/fmax)³ as in Lyholm et al. 2026, dynamic GPU power only, not measured. Circle: lowest clock within 2 %",
             fontsize=9, color=INK)
fig.tight_layout(rect=(0, 0.07, 1, 0.93))
save(fig, "deep_energy.png")


# --- Figur 6: jitter: regimeskifte i kjørerekkefølge og om kjøringene er uavhengige ---
def block_vif(v, ns):
    """sd av summen av n påfølgende kjøringer delt på sqrt(n)·sd: 1 hvis kjøringene er uavhengige."""
    out = []
    for n in ns:
        k = len(v) // n
        s = v[:k * n].reshape(k, n).sum(1)
        out.append(s.std() / (np.sqrt(n) * v.std()) if k >= 10 else np.nan)
    return np.array(out)


fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1]))
for ax, (d, m, f) in zip(axes[:2], [("agx", "cloudscout_arch_fcn_shallow_s0", 612.0),
                                    ("agx", "cloudscout_arch_unet_w0.25_s0", 1020.0)]):
    v = raw[(d, m)][f]
    ax.plot(np.arange(len(v)), v, ",", color="#f49575", alpha=0.6)            # SERIES 1 (fersken): enkeltkjøringer
    rm = np.convolve(v, np.ones(100) / 100, mode="valid")
    ax.plot(np.arange(len(rm)) + 50, rm, color="#1a2f38", lw=1.2, label="rolling mean (100 runs)")   # SERIES 0
    lo, hi = np.percentile(v, [0.2, 99.8])
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ax.set_title(f"{short(m)}, {DEVICES[d].replace('Jetson ', '')} {f:.0f} MHz", color=INK, fontsize=9.5)
    ax.set_xlabel("Run number")
    ax.legend(fontsize=7, loc="upper right")
axes[0].set_ylabel("Latency (ms)")
ns = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500])
for d, c in (("agx", GROUPS["Plain conv (FCN, CloudScout, dilated)"]), ("nano", GROUPS["U-Net"])):
    V = np.array([block_vif(v, ns) for (dd, m), per in raw.items() if dd == d for v in per.values()])
    med, lo, hi = np.nanmedian(V, 0), np.nanpercentile(V, 10, 0), np.nanpercentile(V, 90, 0)
    axes[2].plot(ns, hi, color=c, lw=0.9, ls=":")
    axes[2].plot(ns, med, color=c, lw=2, marker="o", ms=4, label=DEVICES[d].replace("Jetson ", ""))
    print(f"{d}: sd-inflasjon for summen av n kjøringer (median, p90): " +
          ", ".join(f"n={n}: {a:.1f} ({b:.1f})" for n, a, b in zip(ns, med, hi)))
axes[2].axhline(1, color=INK, lw=0.8, ls="--")
axes[2].text(1.2, 1.08, "independent runs", fontsize=7, color=INK)
axes[2].set_xscale("log")
axes[2].set_yscale("log")
axes[2].set_xlabel("Runs summed (n)")
axes[2].set_ylabel("sd of sum / (√n · sd)")
axes[2].set_title("Runs are not independent", color=INK, fontsize=9.5)
axes[2].legend(fontsize=7.5, loc="upper left", title="median (dotted: p90)", title_fontsize=7)
fig.tight_layout()
save(fig, "deep_jitter.png")


# --- Figur 7: Orin med denne kjøretiden mot den opprinnelige Jetson Nano med TensorRT FP16 ---
trt = {r["run"]: float(r["infer_ms"]) for r in csv.DictReader(open("../reports/arch_tradeoff.csv"))}
fig, ax = plt.subplots(figsize=(5.6, 4.4))
for d, fill in (("agx", True), ("nano", False)):
    for m in models:
        if m not in trt:
            continue
        g = meta[m]["group"]
        ax.plot(trt[m], fit[(d, m)]["t"][-1], marker=MARK[g], ms=6.5, ls="", mec=GROUPS[g], mew=1.3,
                mfc=GROUPS[g] if fill else "white", zorder=3)
for m in ("cloudscout_arch_mobilenet_unet_w0.25_s0", "cloudscout_arch_unet_s0", "cloudscout_arch_fcn_shallow_s0"):
    ax.annotate(short(m), (trt[m], fit[("agx", m)]["t"][-1]), xytext=(-45, 28) if "MN" in short(m) else (-4, -14), ha="center" if "MN" in short(m) else "left",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7) if "MN" in short(m) else None, textcoords="offset points",
                fontsize=7.5, color=INK)
xs = np.array([2, 60])
ax.plot(xs, xs, color=INK, lw=0.8, ls="--")
ax.text(40, 33, "equal", fontsize=7.5, color=INK, rotation=38)
ax.set_xscale("log")
ax.set_yscale("log")
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xticks([2, 3, 5, 10, 20, 50])
ax.set_yticks([1, 2, 5, 10, 20, 50])
ax.set_xlabel("Original Jetson Nano (2019), TensorRT FP16: median inference (ms)")
ax.set_ylabel("Orin at max GPU clock, this sweep (ms)")
ax.set_title("Above the line, the 2019 Nano with TensorRT is faster than the Orin\n(Orin runtime and precision in this sweep: to be confirmed)", color=INK, fontsize=9)
h = [plt.Line2D([], [], color=c, marker=MARK[g], ls="", ms=6, label=g) for g, c in GROUPS.items()]
h += [plt.Line2D([], [], color=MUTED, marker="o", ls="", mfc=MUTED, label="AGX Orin (filled)"),
      plt.Line2D([], [], color=MUTED, marker="o", ls="", mfc="white", label="Orin Nano (hollow)")]
ax.legend(handles=h, fontsize=7, loc="lower right")
fig.tight_layout()
save(fig, "deep_runtime_vs_trt.png")


# --- AGX mot Nano: GPU-del og gulv ---
for m in ("cloudscout_arch_unet_s0", "cloudscout_arch_cloudscout_wide_d4_s0", "cloudscout_arch_resnet_unet_s0",
          "cloudscout_arch_unet_w0.5_s0"):
    print(f"{short(m):14s} a_nano/a_agx {fit[('nano', m)]['a'] / fit[('agx', m)]['a']:.2f}  "
          f"T(1020) nano/agx {fit[('nano', m)]['t'][-1] / fit[('agx', m)]['t'][list(fit[('agx', m)]['f']).index(1020.0)]:.2f}")
fl = [fit[("nano", m)]["t"][-1] / fit[("agx", m)]["t"][-1] for m in models if fit[("agx", m)]["f2"] <= 612]
print(f"gulv nano/agx (modeller ved gulvet på begge): median {np.median(fl):.2f}, spenn {min(fl):.2f}–{max(fl):.2f}")


# --- Tabell ---
with open("deep_fits.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["device", "model", "arch", "width", "macs", "ops_eager", "ops_fused", "t_fmax_ms", "t_fmin_ms",
                "bsp_a_ms_mhz", "bsp_b_ms", "bsp_r2", "soft_F_ms", "soft_a_ms_mhz", "soft_p", "soft_r2",
                "f_within2_mhz", "f_within5_mhz", "energy_rel_at_f2_modelled"])
    for (d, m), r in sorted(fit.items()):
        i = list(r["f"]).index(r["f2"])
        e2 = (r["f2"] / r["f"][-1]) ** 3 * r["t"][i] / r["t"][-1]
        w.writerow([d, m, meta[m]["arch"], meta[m]["width"], meta[m]["macs"], meta[m]["ops"], meta[m]["ops_fused"],
                    *(f"{x:.4f}" for x in (r["t"][-1], r["t"][0], r["a_bsp"], r["b_bsp"], r["r2_bsp"], r["F"], r["a"],
                                           r["p"], r["r2_soft"])), f"{r['f2']:.0f}", f"{r['f5']:.0f}", f"{e2:.4f}"])
print("-> deep_fits.csv")
