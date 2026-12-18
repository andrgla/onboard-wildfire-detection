"""Ren deteksjonskvalitet (ingen GPU-kostnad) på de sammensydde val-/test-scenene, CNN-er mot HOTMAP.

Kjøres på Mac-en fra model/ (ingen ML):  ../.venv/bin/python quality_figs.py

Leser:
    results/cell_scores/<run>.npz   cellescore (snitt-sannsynlighet per ~1 km-celle) og fasit for val og test, fra
                                    server/eval_spatial.py med SCORES_ONLY=1 (samme celler og val-terskel som spatial.csv)
    Sen2Fire-zip-en                 HOTMAP sin cellescore = andel varme piksler i cellen (hotpixel_eval.load_scene),
                                    mellomlagret i results/cell_scores/hotmap.npz
    results/hotpixel.json           HOTMAP sin val-terskel og metrikker
    results/spatial.csv             test-metrikker per modell, snitt ± sd over seeds (server/eval_spatial.py)
    edge/reports/arch_tradeoff.csv  modellnavn og nummer, som i de andre resultatfigurene
Skriver (til oppgaveteksten):
    pr_curves.png       (a) streng celle-PR, (b) PR innenfor 1 km (toleranse-presisjon/-recall som i eval_spatial.py);
                        prikk = val-terskelen brukt på test. Seed 0.
    event_sweep.png     andel branner funnet (≤1 km) mot andel av scenen flagget som brann når terskelen varieres,
                        val og test; prikk = val-terskelen. Seed 0.
    quality_dots.png    én rad per modell (sortert etter test-F1 ≤1 km): F1 ≤1 km, AP ≤1 km (terskelfri), falske
                        alarmer og OT-kost på test, snitt ± sd over seeds, HOTMAP som loddrett linje. Farget etter
                        arkitekturfamilie og nummerert som fig. arch_scatter; fet skrift = modellene i PR-kurvene.
Sjekk: F1 ≤1 km og falske alarmer i val-terskelen skal være lik results/spatial/<run>.json (skrives ut).

Tre CNN-er er uthevet og merket direkte i de to første figurene, resten er kontekst.
"""

import csv
import json
import re
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "edge"))
from arch_scatter import ARCH_COLOR, family_handles  # noqa: E402  (samme familiefarger som fig. arch_scatter)

OUT = HERE / "../thesis/thesis_text/images"
CS = HERE / "results/cell_scores"

SLATE, PEACH, MAGENTA, PINK, PLUM = "#1a2f38", "#f49575", "#a92d7b", "#d98399", "#55083d"
INK, INK2, GRID, SURF, REF = "#1a1a1a", "#52514e", "#e4e3df", "#ffffff", "#a9a8a4"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 300, "font.family": "sans-serif"})

# Uthevet: de tre med høyest F1 på energi-Pareto-fronten (edge/reports/arch_tradeoff.csv, pareto_energy_mj),
# én per arkitekturfamilie: dilated_fcn, mobilenet_aspp og cloudscout (Φ-Sat-1-referansen)
HIGHLIGHT = {"cloudscout_arch_dilated_fcn_s0": ("Dilated FCN", MAGENTA),
             "cloudscout_arch_mobilenet_aspp_w0.5_s0": ("MobileNet-ASPP ×0.5", PEACH),
             "cloudscout_best_d4_s0": ("CloudScout d4", PLUM)}
N_THR = 300                     # terskler per kurve (kvantiler av scoren)


def dilate(a, r):
    return a if r == 0 else ndimage.binary_dilation(a, np.ones((2 * r + 1, 2 * r + 1), bool))


def pr_point(pred, true, r):
    """Samme definisjon som tolerance_scores i server/eval_spatial.py."""
    prec = (pred & dilate(true, r)).sum() / max(pred.sum(), 1)
    rec = (true & dilate(pred, r)).sum() / max(true.sum(), 1)
    return prec, rec


EIGHT = np.ones((3, 3), bool)
SCENE_KM2 = {"val": (96 * 13 + 128) * (96 * 35 + 128) * 0.04 ** 2,      # scene 3: 14 x 36 patcher, 40 m piksler
             "test": (96 * 20 + 128) * (96 * 23 + 128) * 0.04 ** 2}     # scene 4: 21 x 24 patcher


def events(pred, true, split, r=1):
    """Samme definisjon som event_scores i server/eval_spatial.py: (andel branner funnet, falske alarmer per 1000 km²)."""
    ev, n_ev = ndimage.label(true, EIGHT)
    pr, n_pr = ndimage.label(pred, EIGHT)
    found = len(set(np.unique(ev[dilate(pred, r)])) - {0})
    false = n_pr - len(set(np.unique(pr[dilate(true, r)])) - {0})
    return found / max(n_ev, 1), 1000 * false / SCENE_KM2[split]


def thresholds(score):
    return np.unique(np.quantile(score[score > 0], np.linspace(0, 1, N_THR)))[::-1]


def curve(score, true, r):
    """Presisjon/recall over terskler, fra høy terskel (lav recall) til lav. Terskler uten prediksjon tas ikke med."""
    pts = [pr_point(score >= t, true, r) for t in thresholds(score)]
    p, rc = map(np.array, zip(*pts))
    return p, rc


def ap(p, rc):
    """Trinnvis areal (som sklearn average_precision): sum over økning i recall ganger presisjon."""
    o = np.argsort(rc)
    rc, p = np.r_[0, rc[o]], np.r_[p[o][0], p[o]]
    return float(np.sum(np.diff(rc) * p[1:]))


def hotmap_scores():
    f = CS / "hotmap.npz"
    if not f.exists():
        sys.path.insert(0, str(HERE))
        import hotpixel_eval as H  # noqa: E402  (laster funksjonene fra eval_spatial.py med ast, ingen torch)
        from sen2fire_dataset import dataset_path  # noqa: E402
        out = {}
        with zipfile.ZipFile(dataset_path()) as zf:
            for split, scene in (("val", 3), ("test", 4)):
                frac, mask, _ = H.load_scene(zf, scene)
                pc, true, _, _ = H.E["cells"](frac, mask)
                out[f"{split}_score"], out[f"{split}_true"] = pc.astype(np.float32), true
        np.savez_compressed(f, **out)
    d = dict(np.load(f))
    d["thr"] = json.loads((HERE / "results/hotpixel.json").read_text())["thr_val"]
    return d


def iso_f1(ax, label_min=0.2):
    for f in (0.2, 0.4, 0.6, 0.8):
        rr = np.linspace(f / (2 - f) + 1e-3, 1, 200)
        ax.plot(rr, f * rr / (2 * rr - f), color=GRID, lw=0.9, zorder=1)
        if f < label_min:
            continue
        ax.annotate(f"F1 = {f}", (1, f / (2 - f)), xytext=(-2, 2), textcoords="offset points", fontsize=6.5,
                    color=INK2, ha="right", va="bottom")


def fig_pr(runs, hot):
    true = hot["test_true"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), constrained_layout=True)
    table = []
    for ax, r, title in zip(axes, (0, 1), ("(a) Strict, per ~1 km cell", "(b) Within 1 km")):
        iso_f1(ax, 0.2 if r == 0 else 0.4)   # i (b) ligger F1 = 0.2-merket oppå kurvene
        base = true.mean() if r == 0 else pr_point(np.ones_like(true), true, r)[0]
        ax.axhline(base, color=REF, lw=0.6, ls=(0, (5, 3)), zorder=1)
        ax.annotate(f"No skill (precision {base:.2f})", (0.5, base), xytext=(0, -2), textcoords="offset points",
                    fontsize=6.5, color=INK2, ha="center", va="top")
        for run in runs:
            d = np.load(CS / f"{run}.npz")
            assert (d["test_true"] == true).all(), f"{run}: annet cellerutenett enn HOTMAP"
            p, rc = curve(d["test_score"], true, r)
            hl = HIGHLIGHT.get(run)
            if hl is None:
                ax.plot(rc, p, color=PINK, lw=0.6, alpha=0.35, zorder=2)
                continue
            name, col = hl
            ax.plot(rc, p, color=col, lw=1.4, zorder=3)
            op = pr_point(d["test_score"] >= float(d["thr"]), true, r)
            ax.scatter(op[1], op[0], s=22, c=col, edgecolors=SURF, linewidths=0.8, zorder=5)
            table.append((title[:3], name, ap(p, rc), op))
            if r == 1:
                ref = json.loads((HERE / f"results/spatial/{run}.json").read_text())["test"]["f1_r1"]
                f = 2 * op[0] * op[1] / (op[0] + op[1])
                print(f"sjekk {run}: F1 ≤1 km i val-terskel {f:.4f} vs spatial.json {ref:.4f}")
        p, rc = curve(hot["test_score"], true, r)
        ax.plot(rc, p, color=SLATE, lw=1.4, zorder=4)
        op = pr_point(hot["test_score"] >= hot["thr"], true, r)
        ax.scatter(op[1], op[0], s=70, marker="*", c=SLATE, edgecolors=SURF, linewidths=0.8, zorder=6)
        table.append((title[:3], "HOTMAP", ap(p, rc), op))
        ax.annotate("HOTMAP ends here:\nno hot pixel in the\nother fire cells", (rc.max(), p[np.argmax(rc)]),
                    xytext=(0.4, 0.55) if r == 0 else (0.13, 0.3), textcoords="data", fontsize=6.5, color=INK2,
                    ha="left", va="center", bbox=dict(boxstyle="square,pad=0.15", fc=SURF, ec="none"),
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkB=3))
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", title=title)
        ax.set_ylabel("Precision" if r == 0 else "Precision within 1 km")
        if r == 1:
            ax.set_xlabel("Recall within 1 km")
    for t, name, a, (pp, rr) in table:
        print(f"{t} {name:22s} AP {a:.3f}  val-terskel: P {pp:.3f} R {rr:.3f}")
    h = [plt.Line2D([], [], color=c, lw=1.4, label=n) for n, c in HIGHLIGHT.values()]
    h += [plt.Line2D([], [], color=SLATE, lw=1.4, marker="*", ms=7, mec=SURF, label="HOTMAP (hot-pixel share)"),
          plt.Line2D([], [], color=PINK, lw=0.6, alpha=0.6, label="Other CNNs"),
          plt.Line2D([], [], color=INK2, ls="", marker="o", ms=4, mec=SURF, label="Threshold chosen on val")]
    fig.legend(handles=h, loc="outside lower center", ncol=3, fontsize=7)
    fig.savefig(OUT / "pr_curves.png")
    print(f"-> {OUT / 'pr_curves.png'}")


def fig_events(runs, hot):
    """Andel branner funnet (≤1 km) mot andel av scenen som flagges som brann, når terskelen varieres.
    Falske alarmer (antall områder) egner seg ikke som x-akse her: ved lav terskel blir hele scenen ett område som rører
    alle brannene, altså 0 falske alarmer og alt funnet. Flagget andel vokser monotont med lavere terskel."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True, sharey=True)
    hj = json.loads((HERE / "results/hotpixel.json").read_text())
    for ax, split, scene in zip(axes, ("val", "test"), (3, 4)):
        n_ev = ndimage.label(hot[f"{split}_true"], EIGHT)[1]
        share = hot[f"{split}_true"].mean()
        ax.axvline(share, color=REF, lw=0.6, ls=(0, (5, 3)), zorder=1)
        ax.annotate(f"Labelled fire\narea ({share:.1%})", (share, 0.03), xytext=(3, 0), textcoords="offset points",
                    fontsize=6.5, color=INK2, va="bottom")
        for run in runs + ["hotmap"]:
            d = hot if run == "hotmap" else np.load(CS / f"{run}.npz")
            score, true = d[f"{split}_score"], d[f"{split}_true"]
            pts = np.array([(events(score >= t, true, split)[0], (score >= t).mean()) for t in thresholds(score)])
            hl = (("HOTMAP", SLATE) if run == "hotmap" else HIGHLIGHT.get(run))
            if hl is None:
                ax.plot(pts[:, 1], pts[:, 0], color=PINK, lw=0.6, alpha=0.35, zorder=2, drawstyle="steps-post")
                continue
            ax.plot(pts[:, 1], pts[:, 0], color=hl[1], lw=1.4, zorder=4 if run == "hotmap" else 3,
                    drawstyle="steps-post")
            pred = score >= float(d["thr"])
            rec, fa = events(pred, true, split)
            star = run == "hotmap"
            ax.scatter(pred.mean(), rec, s=70 if star else 22, marker="*" if star else "o", c=hl[1], edgecolors=SURF,
                       linewidths=0.8, zorder=6)
            ref = (hj[f"scene{scene}"]["val_thr"] if star else
                   json.loads((HERE / f"results/spatial/{run}.json").read_text())[split])
            print(f"sjekk {split} {hl[0]:22s}: funnet {rec:.3f} / {ref['event_recall_r1']:.3f}, "
                  f"falske alarmer {fa:.3f} / {ref['false_alarms_per_1000km2_r1']:.3f}, flagget {pred.mean():.3%}")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}" if v >= 0.01 else f"{v:.1%}"))
        ax.set(xlim=(1e-3, 1), ylim=(0, 1.04), xlabel="Share of the scene flagged as fire",
               title=f"({'ab'[split == 'test']}) {split.capitalize()} scene, {n_ev} fires")
    axes[0].set_ylabel("Fires found within 1 km")
    h = [plt.Line2D([], [], color=c, lw=1.4, label=n) for n, c in HIGHLIGHT.values()]
    h += [plt.Line2D([], [], color=SLATE, lw=1.4, marker="*", ms=7, mec=SURF, label="HOTMAP (hot-pixel share)"),
          plt.Line2D([], [], color=PINK, lw=0.6, alpha=0.6, label="Other CNNs"),
          plt.Line2D([], [], color=INK2, ls="", marker="o", ms=4, mec=SURF, label="Threshold chosen on val")]
    fig.legend(handles=h, loc="outside lower center", ncol=3, fontsize=7)
    fig.savefig(OUT / "event_sweep.png")
    print(f"-> {OUT / 'event_sweep.png'}")


def fig_dots(runs, hot):
    meta = {r["run"]: r for r in csv.DictReader(open(HERE / "edge/reports/arch_tradeoff.csv"))}
    sp = {r["name"]: r for r in csv.DictReader(open(HERE / "results/spatial.csv"))}
    rows = []
    for run in runs:
        base = run.removesuffix("_s0")
        s = sp[base]
        aps = [ap(*curve(np.load(f)["test_score"], np.load(f)["test_true"], 1)) for f in sorted(CS.glob(f"{base}_s*.npz"))]
        m = meta[run]
        rows.append(dict(name=f"{m['no']}. {m['label']}", arch=m["arch"], wass=m["loss"] == "pixel_wass", f1=float(s["test_f1_r1"]), f1_sd=float(s["test_f1_r1_sd"]),
                         ap=np.mean(aps), ap_sd=np.std(aps), fa=float(s["test_false_alarms_per_1000km2_r1"]),
                         fa_sd=float(s["test_false_alarms_per_1000km2_r1_sd"]), ot=float(s["test_ot_cost_km"]),
                         ot_sd=float(s["test_ot_cost_km_sd"]), hl=run in HIGHLIGHT))
    rows.sort(key=lambda r: r["f1"])
    t = json.loads((HERE / "results/hotpixel.json").read_text())["scene4"]["val_thr"]
    hot_ap = ap(*curve(hot["test_score"], hot["test_true"], 1))
    panels = [("f1", "F1 ≤1 km", "higher is better\n(threshold from val)", t["f1_r1"]),
              ("ap", "AP ≤1 km", "higher is better\n(over all thresholds)", hot_ap),
              ("fa", "False alarms", "per 1000 km², lower is better\n(threshold from val)", t["false_alarms_per_1000km2_r1"]),
              ("ot", "OT cost (km)", "lower is better\n(threshold from val)", t["ot_cost_km"])]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 4.4), sharey=True, constrained_layout=True)
    y = np.arange(len(rows))
    for ax, (k, title, better, hv) in zip(axes, panels):
        v, sd = np.array([r[k] for r in rows]), np.array([r[k + "_sd"] for r in rows])
        col = np.array([ARCH_COLOR[r["arch"]] for r in rows])
        wass = np.array([r["wass"] for r in rows])
        for i in range(len(rows)):
            ax.errorbar(v[i], y[i], xerr=sd[i], fmt="none", ecolor=col[i], lw=0.8, alpha=0.45, zorder=2)
        ax.scatter(v[~wass], y[~wass], s=18, c=col[~wass], edgecolors=SURF, linewidths=0.6, zorder=3)
        ax.scatter(v[wass], y[wass], s=15, marker="D", c=col[wass], edgecolors=SURF, linewidths=0.6, zorder=3)
        ax.axvline(hv, color=SLATE, lw=0.9, ls=(0, (4, 2)), zorder=1)
        ax.set_title(title, fontsize=7.5, loc="left")
        ax.margins(x=0.08)
        ax.set_xlabel(better, fontsize=7, color=INK2)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=7)
    axes[0].set_yticks(y, [r["name"] for r in rows], fontsize=7)
    for lab, r in zip(axes[0].get_yticklabels(), rows):
        lab.set_fontweight("bold" if r["hl"] else "normal")
    axes[0].set_ylim(-0.7, len(rows) - 0.3)
    h = family_handles([r["arch"] for r in rows], ms=4)
    h += [plt.Line2D([], [], color=INK2, ls="", marker="D", ms=3.5, mec=SURF, label="BCE + Sinkhorn loss"),
          plt.Line2D([], [], color=SLATE, lw=0.9, ls=(0, (4, 2)), label="HOTMAP (no training)")]
    fig.legend(handles=h, loc="outside lower center", ncol=5, fontsize=6.5, columnspacing=1.2, handletextpad=0.4)
    fig.savefig(OUT / "quality_dots.png")
    print(f"-> {OUT / 'quality_dots.png'}  (HOTMAP AP ≤1 km {hot_ap:.3f})")


def main():
    runs = [r["run"] for r in csv.DictReader(open(HERE / "edge/reports/arch_tradeoff.csv")) if r["run"] != "hotmap"]
    # = de 26 modellene i arkitektursammenligningen (fig:arch_scatter), seed 0
    assert set(HIGHLIGHT) <= set(runs), set(HIGHLIGHT) - set(runs)
    hot = hotmap_scores()
    want = sys.argv[1:] or ["pr", "events", "dots"]
    for k, f in (("pr", fig_pr), ("events", fig_events), ("dots", fig_dots)):
        if k in want:
            f(runs, hot)


if __name__ == "__main__":
    main()
