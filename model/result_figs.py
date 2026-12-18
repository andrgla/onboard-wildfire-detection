"""Oversiktsfigurer for resultatkapitlet: hva en CNN kjøper over HOTMAP, og hvor tiden til varsel går.

Kjøres på Mac-en fra model/ (bare csv/json og matplotlib, ingen ML):
    ../.venv/bin/python result_figs.py

Leser:
    edge/reports/arch_tradeoff.csv   kvalitet (test, snitt over seeds) + Jetson-kostnad per modell, fra edge/arch_scatter.py
    results/spatial.csv              val- og test-presisjon/recall innenfor 1 km per modell (server/eval_spatial.py)
    results/hotpixel.json            HOTMAP (Murphy et al. 2016) på de samme scenene, terskel fra val (hotpixel_eval.py)
    link/results/linksim_*.json      banesimuleringen (link/linksim.py), én fil per modell; nyeste fil per modell og
                                     presisjon brukes (HOTMAP har to: CPU og GPU)
    edge/results/hotmap_gpu_*.json   HOTMAP i CUDA på Nano-GPU-en (edge/hotmap_gpu_json.py), tegnes ved siden av
                                     CPU-målingen, som er hovedmålingen (arch_tradeoff.csv)
Skriver (til oppgaveteksten):
    ../thesis/thesis_text/images/hotmap_gain.png     test-F1 ≤1 km mot energi per patch, HOTMAP som origo (panel (b),
                                                      presisjon mot recall, er nå fig. 23 a i swap_fig.py --thesis)
    ../thesis/thesis_text/images/time_to_alert.png   tid fra opptak til varsel per leveransekjede (p5–p95, median),
                                                      med spredningen over modeller på direkte-til-bruker-raden

Farger: oppgavepaletten (edge/RESULTS.md, "Plot colours"), brukt etter rolle som i diagrammene:
magenta = ML om bord, mørk skifer = HOTMAP, grågrønn = bakke (rå nedlink), fersken = satellitt (om bord + bakkestasjon),
plomme = bruker (direkte til terminalen). Rosa = øvrige CNN-er (kontekst). Alle serier er også direkte merket.
"""

import csv
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "edge"))
from arch_scatter import ARCH_COLOR, NUM_POS, family_handles, place_numbers, text_box  # noqa: E402

NUM_POS_SMALL = [(round(dx * 0.8), round(dy * 0.8)) for dx, dy in NUM_POS]   # 5.5 pt nummer i PR-panelene
OUT = HERE / "../thesis/thesis_text/images"

# Samme palett og nøytrale farger som edge/report.py og edge/arch_scatter.py
SLATE, PEACH, MAGENTA, TEAL, PINK, PLUM = "#1a2f38", "#f49575", "#a92d7b", "#516e6f", "#d98399", "#55083d"
SKY = "#2fa3b0"                                     # himmel-teal (#6), i stedet for TEAL ved siden av SLATE/MAGENTA
INK, INK2, GRID, SURF = "#1a1a1a", "#52514e", "#e4e3df", "#ffffff"
REF = "#a9a8a4"                                    # HOTMAP-referanselinjer: lys grå, tynn
TINT = "#f6f1ee"                                   # svak flate for "bedre og billigere"-kvadranten

plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 300, "font.family": "sans-serif"})

# Modellene som merkes med navn (energi-Pareto-fronten). Øvrige CNN-er er kontekst og står i tabellen.
SHORT = {"cloudscout_arch_fcn_shallow_s0": "FCN (shallow)", "cloudscout_arch_cloudscout_d4_w0.5_s0": "CloudScout d4 ×0.5",
         "cloudscout_best_d4_s0": "CloudScout d4", "cloudscout_arch_dilated_fcn_s0": "Dilated FCN",
         "cloudscout_arch_mobilenet_aspp_w0.5_s0": "MobileNet-ASPP ×0.5"}
ARROWS = ["cloudscout_arch_cloudscout_d4_w0.5_s0", "cloudscout_arch_dilated_fcn_s0",
          "cloudscout_arch_mobilenet_aspp_w0.5_s0"]          # pil val → test i panel (b)


def load_models():
    rows = list(csv.DictReader(open(HERE / "edge/reports/arch_tradeoff.csv")))
    for r in rows:
        for k in ("f1_r1", "f1_r1_sd", "energy_mj", "e2e_ms"):
            r[k] = float(r[k])
        r["pareto"] = r["pareto_energy_mj"] == "True"
        r["no"] = int(r["no"]) if r["no"] else None              # HOTMAP har ikke nummer
    sp = {r["name"] + "_s0": r for r in csv.DictReader(open(HERE / "results/spatial.csv"))}
    hp = json.loads((HERE / "results/hotpixel.json").read_text())
    for r in rows:
        if r["run"] == "hotmap":
            v, t = hp["scene3"]["val_thr"], hp["scene4"]["val_thr"]
            r.update(vp=v["prec_r1"], vr=v["rec_r1"], tp=t["prec_r1"], tr=t["rec_r1"],
                     fa=t["false_alarms_per_1000km2_r1"], f1=t["f1_r1"])
        else:
            s = sp[r["run"]]
            r.update(vp=float(s["val_prec_r1"]), vr=float(s["val_rec_r1"]), tp=float(s["test_prec_r1"]),
                     tr=float(s["test_rec_r1"]), fa=float(s["test_false_alarms_per_1000km2_r1"]), f1=r["f1_r1"])
    hot = next(r for r in rows if r["run"] == "hotmap")
    cnn = [r for r in rows if r["run"] != "hotmap"]
    g = json.loads(sorted((HERE / "edge/results").glob("hotmap_gpu_*.json"))[-1].read_text())
    hot["energy_mj_gpu"] = g["power"]["energy_per_patch_j"]["board_minus_idle"] * 1e3
    return hot, cnn


def dot(ax, x, y, color, s=14, marker="o", z=3, **kw):
    """Punkt med 2 px ring i flatefargen, så overlappende punkter holder seg lesbare."""
    ax.scatter(x, y, s=s, c=color, marker=marker, edgecolors=SURF, linewidths=0.6, zorder=z, **kw)


def model_dots(ax, rows, x, y, s=14, z=3, ring=False):
    """CNN-punkter farget etter arkitekturfamilie (som i fig. arch_scatter), Sinkhorn som rombe, Pareto med mørk ring."""
    for wass in (False, True):
        sel = [r for r in rows if (r.get("loss") == "pixel_wass") == wass]
        if sel:
            ax.scatter([x(r) for r in sel], [y(r) for r in sel], s=s * (0.8 if wass else 1), marker="D" if wass else "o",
                       c=[ARCH_COLOR[r["arch"]] for r in sel], edgecolors=INK if ring else SURF,
                       linewidths=0.9 if ring else 0.6, zorder=z)


def ref_line(ax, horizontal, v, text, pos, ha="left", va="bottom"):
    (ax.axhline if horizontal else ax.axvline)(v, color=REF, lw=0.6, ls=(0, (5, 3)), zorder=1)
    return ax.annotate(text, pos, xycoords=("axes fraction", "data") if horizontal else ("data", "axes fraction"),
                       ha=ha, va=va, fontsize=7, color=INK2, xytext=(0, 2) if horizontal else (3, 0),
                       textcoords="offset points")


def legend_handles(cnn, gpu_star=True, front=True, valtest=True):
    """Arkitekturfamilier (farge) + markørene for HOTMAP, Sinkhorn, Pareto og val/test."""
    h = family_handles([r["arch"] for r in cnn], ms=4)
    if any(r.get("loss") == "pixel_wass" for r in cnn):
        h += [plt.Line2D([], [], marker="D", ls="", color=INK2, ms=3.5, mec=SURF, label="BCE + Sinkhorn loss")]
    h += [plt.Line2D([], [], marker="*", ls="", color=SLATE, ms=6, mec=SURF,
                     label="HOTMAP on the CPU (no training)" if gpu_star else "HOTMAP (no training)")]
    if gpu_star:
        h += [plt.Line2D([], [], marker="*", ls="", color=SURF, ms=6, mec=SLATE, label="HOTMAP in CUDA on the GPU")]
    h += [plt.Line2D([], [], marker="o", ls="-" if front else "", color=INK2, mfc=SURF, mec=INK, mew=0.9, ms=4,
                     lw=0.9, label="Energy Pareto front" if front else "Energy Pareto model")]
    if valtest:
        h += [plt.Line2D([], [], marker="o", ls="", mfc=SURF, mec=INK2, ms=3, label="Validation (open) → test (filled)")]
    return h


def iso_f1(ax, labels=True):
    rr = np.linspace(0.005, 1, 400)
    for f in (0.3, 0.5, 0.7):
        p = f * rr / (2 * rr - f)
        ok = (p > 0) & (p <= 1)
        ax.plot(rr[ok], p[ok], color=GRID, lw=0.9, zorder=1)
        if labels:
            ax.annotate("F1 {:.1f}".format(f), (0.99, f * 0.99 / (2 * 0.99 - f)), xytext=(0, 2),
                        textcoords="offset points", fontsize=6.5, color=INK2, ha="right", va="bottom")


def pr_points(ax, hot, cnn, k=1.0):
    """Punktene i et pr_panel: val åpen, test fylt, farget etter arkitektur; piler for ARROWS og HOTMAP. k: størrelse."""
    ctx = [r for r in cnn if r["run"] not in ARROWS]
    arr = [r for r in cnn if r["run"] in ARROWS]
    ax.scatter([r["vr"] for r in ctx], [r["vp"] for r in ctx], s=8 * k, facecolors="none",
               edgecolors=[ARCH_COLOR[r["arch"]] for r in ctx], lw=0.6, alpha=0.8, zorder=2)
    model_dots(ax, ctx, lambda r: r["tr"], lambda r: r["tp"], s=10 * k, z=2)
    for r, col in [(r, ARCH_COLOR[r["arch"]]) for r in arr] + [(hot, SLATE)]:
        a = ax.annotate("", (r["tr"], r["tp"]), (r["vr"], r["vp"]),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8, shrinkA=2, shrinkB=3,
                                        mutation_scale=5, alpha=0.85), zorder=3, annotation_clip=False)
        a.arrow_patch.set_clip_box(ax.bbox)                        # i innfelt: pilen kuttes ved kanten
    for r in arr:
        ax.scatter(r["vr"], r["vp"], s=14 * k, facecolors=SURF, edgecolors=ARCH_COLOR[r["arch"]], lw=0.9, zorder=4)
    model_dots(ax, arr, lambda r: r["tr"], lambda r: r["tp"], s=18 * k, z=5, ring=True)
    ax.scatter(hot["vr"], hot["vp"], s=26 * k, facecolors=SURF, edgecolors=SLATE, lw=0.8, marker="*", zorder=4)
    dot(ax, hot["tr"], hot["tp"], SLATE, s=68 * k, marker="*", z=5)


def pr_panel(b, hot, cnn, title, notes, lab, zoom=None, fa_pos=(0.03, 0.13)):
    """Presisjon mot recall innenfor 1 km, pil fra val (åpen) til test (fylt). Brukes av fig_gain (b) og swap_fig.py.

    Alle CNN-er er farget etter arkitekturfamilie og nummerert på testpunktet (nummer som i tabell 8). Pilene gjelder
    ARROWS (energi-Pareto-modellene innenfor aksen) og HOTMAP. lab: {tekst: (v/t, dx, dy, ha)} ved HOTMAP-punktene.
    notes: [(x, y, tekst, ha, va)] i data-koordinater. zoom: ((x0, x1, y0, y1), (innfelt x, y, b, h i aksebrøk)):
    de tette testpunktene forstørret i et innfelt, der de nummereres (number_pr).
    """
    b.set_xlim(0, 1)
    b.set_ylim(0, 1)
    b.set_aspect("equal")
    iso_f1(b)
    pr_points(b, hot, cnn)
    texts = []
    for text, (pt, dx, dy, ha) in lab.items():      # (punkt v/t, forskyvning i pt, justering)
        texts.append(b.annotate(text, (hot[pt + "r"], hot[pt + "p"]), xytext=(dx, dy), textcoords="offset points",
                                fontsize=7, color=INK if text == "HOTMAP" else INK2, ha=ha))
    for x, y, text, ha, va in notes:
        texts.append(b.text(x, y, text, fontsize=7, color=INK, ha=ha, va=va))
    fas = sorted(r["fa"] for r in cnn if r["f1"] > 0.45)
    if fa_pos and fas:
        texts.append(b.text(*fa_pos, "False-alarm regions per 1000 km²\n(test): HOTMAP {:.1f},\nCNNs with F1 > 0.45 "
                            "{:.1f}–{:.1f}".format(hot["fa"], fas[0], fas[-1]), fontsize=6.5, color=INK2, ha="left",
                            va="center"))
    ins = None
    if zoom:
        (x0, x1, y0, y1), rect = zoom
        ins = b.inset_axes(rect)
        iso_f1(ins, labels=False)
        pr_points(ins, hot, cnn, k=1.4)
        ins.set(xlim=(x0, x1), ylim=(y0, y1))
        ins.tick_params(labelbottom=False, labelleft=False, length=0)   # bare forstørrelse, aksene står i hovedpanelet
        for sp in ("top", "right"):
            ins.spines[sp].set_visible(True)
        for sp in ins.spines.values():
            sp.set_color(INK2)
            sp.set_linewidth(0.6)
        ins.set_facecolor(SURF)
        ins.grid(color=GRID, lw=0.5)
        b.indicate_inset_zoom(ins, edgecolor=INK2, lw=0.6, alpha=0.8)
    b.set_xlabel("Recall within 1 km")
    b.set_ylabel("Precision within 1 km")
    b.set_title(title)
    return texts, ins, zoom


def number_pr(b, hot, cnn, panel):
    """Nummer på testpunktene i et pr_panel: i innfeltet for punktene i zoom-området, ellers i hovedpanelet.
    Kalles etter endelig layout."""
    texts, ins, zoom = panel
    b.figure.canvas.draw()
    inside = (lambda x, y: zoom[0][0] <= x <= zoom[0][1] and zoom[0][2] <= y <= zoom[0][3]) if zoom else \
        (lambda x, y: False)
    out = [r for r in cnn if not inside(r["tr"], r["tp"])]
    boxes = [text_box(t) for t in texts]
    if ins is not None:                                # innfeltet er et hinder for numrene i hovedpanelet
        bb = ins.get_window_extent(b.figure.canvas.get_renderer())
        k = b.figure.dpi / 72
        boxes.append(((bb.x0 + bb.x1) / 2 / k, (bb.y0 + bb.y1) / 2 / k, bb.width / 2 / k, bb.height / 2 / k))
    place_numbers(b, [r["tr"] for r in out], [r["tp"] for r in out], [r["no"] for r in out],
                  obstacles=[(r["vr"], r["vp"]) for r in cnn] + [(hot["vr"], hot["vp"]), (hot["tr"], hot["tp"])]
                  + [(r["tr"], r["tp"]) for r in cnn if inside(r["tr"], r["tp"])],
                  placed=boxes, fontsize=5.5, pos=NUM_POS_SMALL)
    if ins is not None:
        inn = [r for r in cnn if inside(r["tr"], r["tp"])]
        obs = [(r["vr"], r["vp"]) for r in cnn if inside(r["vr"], r["vp"])]
        obs += [(hot[p + "r"], hot[p + "p"]) for p in "vt" if inside(hot[p + "r"], hot[p + "p"])]
        place_numbers(ins, [r["tr"] for r in inn], [r["tp"] for r in inn], [r["no"] for r in inn], obstacles=obs,
                      fontsize=5.5, pos=NUM_POS_SMALL)


def fig_gain(hot, cnn):
    fig, a = plt.subplots(figsize=(5.0, 4.0))

    # ---- (a) kvalitet mot energi, HOTMAP som origo --------------------------------------------------
    hx, hy = hot["energy_mj"], hot["f1_r1"]
    Y0, Y1 = 0.30, 0.635                                 # FCN (shallow) og CloudScout d3 ligger under; vises som piler
    a.set_xscale("log")
    hg = hot["energy_mj_gpu"]                            # HOTMAP i CUDA på GPU-en, til sammenligning
    X0 = min(8.5, hg / 1.6)
    a.set_xlim(X0, 330)
    a.set_ylim(Y0, Y1)
    a.fill_between([X0, hx], hy, Y1, color=TINT, zorder=0, lw=0)  # feltet gjelder CPU-målingen (hovedmålingen)
    texts = [a.text(X0 * 1.07, Y1 - 0.006, "Better and cheaper\nthan HOTMAP (CPU)", fontsize=7, color=INK2, va="top",
                    style="italic"),
             a.text(320, Y1 - 0.006, "Better, but costlier", fontsize=7, color=INK2, va="top", ha="right",
                    style="italic"),
             a.text(320, hy - 0.006, "Worse than HOTMAP", fontsize=7, color=INK2, va="top", ha="right", style="italic")]
    texts += [ref_line(a, True, hy, "HOTMAP F1 {:.2f}".format(hy), (0.995, hy), ha="right", va="bottom"),
              ref_line(a, False, hx, "HOTMAP CPU {:.0f} mJ".format(hx), (hx, 0.30), va="bottom")]

    inside = [r for r in cnn if r["f1_r1"] >= Y0]
    below = sorted([r for r in cnn if r["f1_r1"] < Y0], key=lambda r: r["energy_mj"])
    other = [r for r in inside if not r["pareto"]]
    front = sorted([r for r in cnn if r["pareto"]], key=lambda r: r["energy_mj"])
    for r in inside:
        a.errorbar(r["energy_mj"], r["f1_r1"], yerr=r["f1_r1_sd"], fmt="none", ecolor=ARCH_COLOR[r["arch"]],
                   alpha=0.3, lw=0.8, zorder=2)
    a.plot([r["energy_mj"] for r in front], [r["f1_r1"] for r in front], color=INK2, lw=0.9, zorder=2, clip_on=True)
    model_dots(a, other, lambda r: r["energy_mj"], lambda r: r["f1_r1"], s=14)
    fin = [r for r in front if r["f1_r1"] >= Y0]
    model_dots(a, fin, lambda r: r["energy_mj"], lambda r: r["f1_r1"], s=24, z=4, ring=True)
    for r in below:                                       # utenfor aksen: pil ned ved riktig energi, verdiene i teksten
        a.scatter(r["energy_mj"], Y0 + 0.006, marker="v", s=14, c=ARCH_COLOR[r["arch"]],
                  edgecolors=INK if r["pareto"] else SURF, lw=0.7 if r["pareto"] else 0.6, zorder=4, clip_on=False)
    texts.append(a.text(X0 * 1.07, Y0 + 0.016, "▼ below the axis: " + ", ".join(
        "{}. {} {:.2f}".format(r["no"], r["label"], r["f1_r1"]) for r in below).replace(", ", ",\n", 1),
        fontsize=6.5, color=INK2, ha="left", va="bottom"))
    dot(a, hx, hy, SLATE, s=55, marker="*", z=5)
    a.annotate("", (hg * 1.12, hy), (hx / 1.12, hy), arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=0.7,
               mutation_scale=6, ls=(0, (2, 2))), zorder=4)
    a.scatter(hg, hy, s=55, marker="*", facecolors=SURF, edgecolors=SLATE, linewidths=0.9, zorder=5)
    texts.append(a.annotate("same test in\nCUDA on the GPU,\n{:.0f} mJ".format(hg), (hg, hy), xytext=(-3, -8),
                            textcoords="offset points", fontsize=6.5, color=INK2, ha="left", va="top"))

    # Navn på energi-Pareto-modellene (nummer + navn), øvrige bare nummer
    off = {"cloudscout_arch_cloudscout_d4_w0.5_s0": (-7, 1, "right"),
           "cloudscout_arch_dilated_fcn_s0": (-6, 6, "right"), "cloudscout_arch_mobilenet_aspp_w0.5_s0": (6, 5, "left")}
    for r in fin:
        n = "{}. {}".format(r["no"], r["label"])
        if r["run"] == "cloudscout_best_d4_s0":           # tett område: etikett i tom flate med strek til punktet
            texts.append(a.annotate(n, (r["energy_mj"], r["f1_r1"]), xytext=(5, 0.548) if X0 < 5 else (11, 0.548),
                                    fontsize=7, color=INK, ha="left", va="center",
                                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkB=4)))
            continue
        n = n.replace("CloudScout ", "CloudScout\n")
        dx, dy, ha = off.get(r["run"], (5, 3, "left"))
        texts.append(a.annotate(n, (r["energy_mj"], r["f1_r1"]), xytext=(dx, dy), textcoords="offset points",
                                fontsize=7, color=INK, ha=ha, va="center"))
    texts.append(a.annotate("HOTMAP (CPU)", (hx, hy), xytext=(5, -15), textcoords="offset points", fontsize=7,
                            color=INK, ha="left", va="top"))
    a.xaxis.set_major_locator(FixedLocator([t for t in (2, 5, 10, 20, 50, 100, 200) if t >= X0]))
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "{:g}".format(v)))
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel("Energy per patch above idle (mJ, Jetson Nano)")
    a.set_ylabel("F1 within 1 km (test scene)")

    # (b) presisjon mot recall er flyttet til swap_fig.py --thesis (fig. 23 a), så figuren har bare dette panelet

    fig.legend(handles=legend_handles(cnn, valtest=False), loc="lower center", ncol=3, fontsize=6,
               bbox_to_anchor=(0.5, -0.01), handletextpad=0.4, columnspacing=1.2)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.98, bottom=0.27)
    # Numrene sist, i den endelige layouten
    unnamed = [r for r in other]
    place_numbers(a, [r["energy_mj"] for r in unnamed], [r["f1_r1"] for r in unnamed], [r["no"] for r in unnamed],
                  obstacles=[(r["energy_mj"], r["f1_r1"]) for r in fin] + [(hx, hy), (hg, hy)],
                  placed=[text_box(t) for t in texts])
    for r in below:
        a.annotate(str(r["no"]), (r["energy_mj"], Y0), xytext=(0, 9), textcoords="offset points", fontsize=6.5,
                   color=INK, ha="center", va="center", annotation_clip=False,
                   path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    fig.savefig(OUT / "hotmap_gain.png")
    plt.close(fig)


def load_link():
    """Nyeste linksim-fil per modell (samme orbit og stasjoner i alle)."""
    by_run = {}
    for f in sorted(glob.glob(str(HERE / "link/results/linksim_*.json"))):
        j = json.loads(Path(f).read_text())
        e = j["edge"]
        by_run[e["run"] + ("_gpu" if e["run"] == "hotmap" and e["precision"] == "gpu" else "")] = j
    return by_run


def fig_alert(by_run, cnn):
    ref = by_run["cloudscout_arch_mobilenet_aspp_w0.5_s0"]
    # EDRS (relé) er utenfor oppgavens avgrensning (ingen reléer, 2.3), så raden er utelatt
    rows = [("A_raw_s2core", "Raw scene → 3 core stations", TEAL),
            ("A_raw_ksat", "Raw scene → 26 KSAT stations", TEAL),
            ("B_onboard_s2core", "On board → 3 core stations", PEACH),
            ("B_onboard_ksat", "On board → 26 KSAT stations", PEACH),
            ("C_onboard_d2d", "On board → user terminal (D2D)", PLUM)]
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.set_xscale("log")
    ax.set_xlim(1, 4 * 3600)                              # HOTMAP på GPU-en: ~1.5 s med D2D
    ax.set_ylim(len(rows) - 0.4, -0.75)
    ax.grid(axis="y", visible=False)
    for i, (key, name, col) in enumerate(rows):
        t = np.array([s["total_s"] for s in ref["samples"][key] if s["delivered"]])
        p5, p50, p95 = np.percentile(t, [5, 50, 95])
        ax.plot([p5, p95], [i, i], color=col, lw=3, alpha=0.35, solid_capstyle="round", zorder=2)
        dot(ax, p50, i, col, s=20, z=4)
        lab = "{:.0f} s".format(p50) if p50 < 90 else "{:.1f} min".format(p50 / 60)
        ax.annotate(lab, (p50, i), xytext=(0, 6), textcoords="offset points", fontsize=7, color=INK, ha="center",
                    va="bottom")
        if key.startswith("A_raw"):                       # nedre grense: bakkeprosessering ikke modellert
            ax.annotate("", (max(p95, p50 * 1.15) * 1.9, i), (max(p95, p50 * 1.15) * 1.1, i),
                        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.9, mutation_scale=7))
            if key == "A_raw_ksat":
                ax.text(max(p95, p50) * 2.0, i, "+ ground processing, swept separately", fontsize=6.5, color=INK2,
                        va="center")
    # Forventet område fra @sec:expected (06_expected_results.typ), tegnet som tynn klamme over hver rad:
    # rå scene: kontakttiden (t_wait = 0) til én bane + kontakttiden; om bord → stasjoner: nedre grense for T_proc
    # (eq. exec-time, kappa = 1, T_sync = 0) + patchoverføringen til én bane mer; direkte: T_proc-grensen + varselet.
    T_o = ref["checks"]["orbital_period_min"] * 60
    tx = {k: ref["summary"][k]["tx_p50_s"] for k in ("A_raw_s2core", "B_onboard_s2core", "C_onboard_d2d")}
    macs = next(float(r["macs"]) for r in csv.DictReader(open(HERE / "results/archs.csv"))
                if r["name"] == "cloudscout_arch_mobilenet_aspp_w0.5")
    proc_bound = 2 * macs / (128 * 4 * 921.6e6) * ref["edge"]["n_patches"]   # Nano FP16-topp, som variables.typ
    expect = {"A_raw_s2core": (tx["A_raw_s2core"], T_o + tx["A_raw_s2core"]),
              "A_raw_ksat": (tx["A_raw_s2core"], T_o + tx["A_raw_s2core"]),
              "B_onboard_s2core": (proc_bound + tx["B_onboard_s2core"], T_o + proc_bound + tx["B_onboard_s2core"]),
              "B_onboard_ksat": (proc_bound + tx["B_onboard_s2core"], T_o + proc_bound + tx["B_onboard_s2core"]),
              "C_onboard_d2d": (proc_bound + tx["C_onboard_d2d"],) * 2}
    for i, (key, _, col) in enumerate(rows):
        lo, hi = expect[key]
        y = i + 0.24 if key != "C_onboard_d2d" else i - 0.28   # D2D-raden har modellstrekene under seg
        if hi > lo * 1.05:
            ax.plot([lo, hi], [y, y], color=INK2, lw=0.7, zorder=2)
            for x_ in (lo, hi):
                ax.plot([x_, x_], [y - 0.07, y + 0.07], color=INK2, lw=0.7, zorder=2)
        else:
            ax.scatter([lo], [y], marker="D", s=12, facecolors=SURF, edgecolors=INK2, linewidths=0.7, zorder=3)
    a0 = np.median([s["total_s"] for s in ref["samples"]["A_raw_s2core"]])
    b0 = np.median([s["total_s"] for s in ref["samples"]["B_onboard_s2core"]])
    ax.annotate("on-board processing alone saves {:.0f} s here".format(a0 - b0),
                (b0, [r[0] for r in rows].index("B_onboard_s2core")), xytext=(-10, 0),
                textcoords="offset points", fontsize=6.5, color=INK2, ha="right", va="center")
    # modellspredning på D2D-raden: én strek per simulert modell
    d2d = len(rows) - 1
    tt = {run: np.median([s["total_s"] for s in j["samples"]["C_onboard_d2d"]]) for run, j in by_run.items()}
    for run, t in tt.items():
        hot = run.startswith("hotmap")
        ax.plot([t, t], [d2d + 0.2, d2d + 0.32], color=SLATE if hot else MAGENTA, lw=0.8, zorder=3,
                ls=(0, (1, 1)) if run == "hotmap_gpu" else "-")
        if hot:                                           # de to HOTMAP-målingene merkes direkte
            ax.annotate("CPU" if run == "hotmap" else "GPU", (t, d2d + 0.32), xytext=(0, -1), textcoords="offset points",
                        fontsize=5.5, color=SLATE, ha="center", va="top")
    cnn_t = [t for run, t in tt.items() if not run.startswith("hotmap")]
    ax.annotate("{} CNNs simulated: {:.0f}–{:.0f} s".format(len(cnn_t), min(cnn_t), max(cnn_t)), (max(tt.values()), d2d + 0.28),
                xytext=(6, 0), textcoords="offset points", fontsize=6.5, color=INK2, va="center")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows])
    for lbl, (_, _, col) in zip(ax.get_yticklabels(), rows):
        lbl.set_color(INK)
    ticks = [1, 2, 5, 10, 30, 60, 600, 1800, 3600, 3 * 3600]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: "{:g} s".format(v) if v < 60 else ("{:g} min".format(v / 60) if v < 3600 else "{:g} h".format(v / 3600))))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Time from acquisition to alert or raw data on the ground (log scale)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    h = [plt.Line2D([], [], color=INK2, lw=3, alpha=0.35, label="5th–95th percentile over overpasses"),
         plt.Line2D([], [], marker="o", ls="", color=INK2, ms=3.5, mec=SURF, label="median"),
         plt.Line2D([], [], color=MAGENTA, lw=1.1, label="one CNN (D2D)"),
         plt.Line2D([], [], color=SLATE, lw=1.1, label="HOTMAP, CPU and GPU (D2D)"),
         plt.Line2D([], [], color=INK2, lw=0.7, marker="|", ms=5, label="expected range (Sec. 3.7)"),
         plt.Line2D([], [], color=INK2, marker="D", ls="", ms=3.5, mfc=SURF, mew=0.7, label="expected (Sec. 3.7)")]
    fig.legend(handles=h, loc="lower center", fontsize=6, ncol=3, bbox_to_anchor=(0.5, 0.0), handlelength=1.6)
    fig.subplots_adjust(left=0.30, right=0.99, top=0.97, bottom=0.27)
    fig.savefig(OUT / "time_to_alert.png")
    plt.close(fig)


if __name__ == "__main__":
    hot, cnn = load_models()
    fig_gain(hot, cnn)
    fig_alert(load_link(), cnn)
    print("skrev", OUT / "hotmap_gain.png", "og", OUT / "time_to_alert.png")
