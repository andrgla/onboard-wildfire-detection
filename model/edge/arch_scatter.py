"""Spredningsplott: deteksjonskvalitet på hele scener mot kostnad på Jetson Nano, per arkitektur.

Kjøres på Mac-en fra model/edge/ (bare json/csv og matplotlib, ingen ML):
    ../../.venv/bin/python arch_scatter.py                                # test-F1 ≤1 km, kampanjene arch1+arch2, FP16
    ../../.venv/bin/python arch_scatter.py --metric test_ot_cost_km       # partiell OT-kost (km, lavere er bedre)
    ../../.venv/bin/python arch_scatter.py --spatial ../results/spatial_thr_f1_r1.csv   # terskel valgt på F1 ≤1 km

Leser:
    ../results/spatial.csv          kvalitet per arkitektur på sammensydde val-/test-scener (snitt ± sd over seeds),
                                    fra server/eval_spatial.py. Terskelen er valgt på val (streng celle-F1, se der).
    ../results/archs.csv            parametre og MAC-er (summarize_results.py); ellers ../results/<run>.json
    results/*_<TAG>_*.json          Jetson-målingene (seed 0 per arkitektur; latens og energi avhenger ikke av vektene,
                                    bare av grafen). Run uten måling hoppes over og listes; ingenting interpoleres.
    ../results/hotpixel.json        hot-pixel-testen (Murphy et al. 2016) på de samme scenene (hotpixel_eval.py), og
    results/hotmap_<gpu|cpu>_*.json dens Jetson-måling, uavhengig av --tags: som standard på CPU-en (export_hotmap.py +
                                    run_pipeline.py), med --hotmap-on gpu i CUDA på GPU-en (hotmap_bench.cu,
                                    hotmap_gpu_json.py). Tegnes som en svart stjerne og er med i Pareto-fronten;
                                    --no-hotmap utelater den.
Skriver:
    reports/arch_scatter.png        tre paneler med felles kvalitetsakse: latens per patch, energi per patch over
                                    tomgang, og snitteffekt for hele kortet under inferens. Pareto-fronten er markert.
    reports/arch_tradeoff.csv       alle tallene bak figuren, én rad per arkitektur (også de uten Jetson-måling)
    ../../thesis/thesis_text/images/arch_scatter.png   kopi av figuren til oppgaveteksten
    ../../thesis/thesis_text/images/arch_scatter_models.csv   nummer → modellnavn + tall, lest av tabellen
                                    under figuren i 04_result.typ (#csv), så nummer og navn aldri kommer i utakt

Punktene er nummerert 1–N etter stigende latens (samme nummer i alle tre panelene); navnene står i
tabellen i oppgaveteksten, ikke i figuren.

Panelet «opptak → varsel (D2D)» er fjernet: det var ≈ 504 × latens + ~1 s, altså latensaksen skalert på nytt.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
# Samme palett og nøytrale farger som report.py (se RESULTS.md, "Plot colours")
SERIES = ["#1a2f38", "#f49575", "#a92d7b", "#516e6f", "#d98399", "#55083d",
          "#2fa3b0"]  # himmel-teal
INK, INK2, GRID = "#1a1a1a", "#52514e", "#e4e3df"
# Punktfarge = arkitekturfamilie. Repo-paletten har bare 7 farger og tre av dem er rosa-aktige,
# så de 8 familiene får en validert kategorisk palett (8 godt adskilte kulører på hvit bakgrunn).
# Pareto-fronten vises ikke lenger med farge, men med linje + mørk ring rundt punktet.
ARCH_COLOR = {"fcn_shallow": "#2a78d6", "cloudscout": "#eb6834", "cloudscout_wide": "#1baf7a",
              "mobilenet_unet": "#eda100", "unet": "#e87ba4", "resnet_unet": "#008300",
              "dilated_fcn": "#6250d6", "mobilenet_aspp": "#e34948", "hotmap": INK}

LABEL = {"fcn_shallow": "FCN (shallow)", "cloudscout": "CloudScout d{depth}", "cloudscout_wide": "CloudScout wide d{depth}",
         "mobilenet_unet": "MobileNet-U-Net", "unet": "U-Net", "resnet_unet": "ResNet-U-Net",
         "dilated_fcn": "Dilated FCN", "mobilenet_aspp": "MobileNet-ASPP", "hotmap": "HOTMAP (hot-pixel test)"}
YLABEL = {"test_f1_r1": "F1 within 1 km (test scene)", "test_f1_r0": "F1 per ~1 km cell (test scene)",
          "test_f1_r2": "F1 within 2 km (test scene)", "test_ot_cost_km": "Partial OT cost (km, test scene)",
          "val_f1_r1": "F1 within 1 km (val scene)"}
LOWER_BETTER = ("ot_cost",)                    # metrikker der lavere er bedre (y-aksen snus)

# Kandidatposisjoner for nummeret ved punktet (punkter fra midten), prøvd i rekkefølge til én er ledig
NUM_POS = [(7, 0), (-7, 0), (0, 8), (0, -8), (6, 6), (-6, 6), (6, -6), (-6, -6), (11, 4), (-11, 4), (0, 13), (0, -13)]


def pareto(x, y):
    """Indeksene som ikke domineres (lavere eller lik kostnad og høyere eller lik y, minst én strengt)."""
    idx = []
    for i in range(len(x)):
        if not any((x[j] <= x[i] and y[j] >= y[i]) and (x[j] < x[i] or y[j] > y[i]) for j in range(len(x))):
            idx.append(i)
    return sorted(idx, key=lambda i: x[i])


def label(cfg):
    arch = cfg.get("ARCH", "cloudscout")
    s = LABEL[arch].format(depth=cfg.get("DEPTH", 3))
    w = float(cfg.get("WIDTH", 1.0))
    return s + ("" if w == 1.0 else " ×{:g}".format(w))


def load(a):
    archs = {r["name"]: r for r in csv.DictReader(open(HERE / "../results/archs.csv"))}
    rows = {}
    for r in csv.DictReader(open(a.spatial)):
        run = r["name"] + "_s0"
        cfg = json.loads((HERE / "../results/{}.json".format(run)).read_text())["config"]
        meta = archs.get(r["name"], {})
        rows[run] = dict(name=r["name"], run=run, arch=cfg.get("ARCH", "cloudscout"), depth=int(cfg.get("DEPTH", 3)),
                         width=float(cfg.get("WIDTH", 1.0)), loss=cfg.get("LOSS", "pixel"),
                         params=int(meta.get("params") or cfg.get("params") or 0),
                         macs=int(meta.get("macs") or cfg.get("macs") or 0),
                         seeds=int(r["seeds"]), y=float(r[a.metric]), y_sd=float(r[a.metric + "_sd"]),
                         f1_r0=float(r["test_f1_r0"]), f1_r1=float(r["test_f1_r1"]), f1_r1_sd=float(r["test_f1_r1_sd"]),
                         ot_cost_km=float(r["test_ot_cost_km"]), ot_cost_km_sd=float(r["test_ot_cost_km_sd"]),
                         label=label(cfg) + (" (Sinkhorn)" if cfg.get("LOSS") == "pixel_wass" else ""))
    hp = HERE / "../results/hotpixel.json"
    if not a.no_hotmap and hp.exists():                           # hot-pixel-testen: ingen seeds, ingen sd
        h = json.loads(hp.read_text())
        m = h["scene4" if a.metric.startswith("test_") else "scene3"]["val_thr"]
        t = h["scene4"]["val_thr"]
        rows["hotmap"] = dict(name="hotmap", run="hotmap", arch="hotmap", depth=0, width=1.0, loss="none", params=0,
                              macs=0, seeds=1, y=float(m[a.metric.split("_", 1)[1]]), y_sd=0.0,
                              f1_r0=float(t["f1_r0"]), f1_r1=float(t["f1_r1"]), f1_r1_sd=0.0,
                              ot_cost_km=float(t["ot_cost_km"]), ot_cost_km_sd=0.0, label=LABEL["hotmap"])
    # Jetson: alle repetisjoner i de valgte kampanjene for valgt presisjon, median over dem
    tags = a.tags.split(",")
    for f in sorted((HERE / "results").glob("*.json")):
        if f.name.startswith("trtexec"):
            continue
        j = json.loads(f.read_text())
        hot = j.get("run") == "hotmap"                            # hot-pixel-testen: egen kampanje, GPU eller CPU
        if j.get("precision") != (a.hotmap_on if hot else a.precision) or (not hot and j.get("tag") not in tags) \
                or j.get("run") not in rows:
            continue
        rows[j["run"]].setdefault("jetson", []).append(j)
    out, missing = [], []
    for run, r in rows.items():
        js = r.pop("jetson", [])
        if not js:
            missing.append(run)
            continue
        pw = [j["power"] for j in js if j["power"].get("measured")]
        r.update(n_jetson=len(js), tag=",".join(sorted({j["tag"] for j in js})),
                 e2e_ms=float(np.median([j["latency_ms"]["end_to_end"]["p50"] for j in js])),
                 infer_ms=float(np.median([j["latency_ms"]["infer"]["p50"] for j in js])),
                 energy_mj=float(np.median([p["energy_per_patch_j"]["board_minus_idle"] for p in pw])) * 1e3 if pw else None,
                 energy_board_mj=float(np.median([p["energy_per_patch_j"]["board"] for p in pw])) * 1e3 if pw else None,
                 power_w=float(np.median([p["load_mw"]["POM_5V_IN"] for p in pw])) / 1e3 if pw else None,
                 idle_w=float(np.median([p["idle_mw"]["POM_5V_IN"] for p in pw])) / 1e3 if pw else None,
                 thesis_grade=all(j["protocol"]["thesis_grade"] for j in js))
        out.append(r)
    return sorted(out, key=lambda r: r["e2e_ms"]), sorted(missing)


def noise_band(rows, lower_better):
    """Båndet rundt beste modell som to seeds ikke kan skille fra den: beste snitt ± 2 × median seed-sd.

    Median i stedet for samlet sd, så én kollapset seed (CloudScout wide d4) ikke blåser opp båndet. Med to seeds per
    modell er sd for forskjellen mellom to snitt ≈ seed-sd, så 2 × sd er et omtrentlig 95 %-intervall for forskjellen.
    """
    cnn = [r for r in rows if r["arch"] != "hotmap" and r["seeds"] > 1]
    if not cnn:
        return None
    sd = float(np.median([r["y_sd"] for r in cnn]))
    best = min(r["y"] for r in cnn) if lower_better else max(r["y"] for r in cnn)
    return (best, best + 2 * sd) if lower_better else (best - 2 * sd, best), sd


def set_xaxis(ax, x, log):
    if log:
        ax.set_xscale("log")
        lo, hi = x.min() / 1.25, x.max() * 1.6                   # luft til etiketten på punktet lengst til høyre
        ax.set_xlim(lo, hi)
        ticks = [t for t in (0.5, 1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 1000) if lo <= t <= hi]
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "{:g}".format(v)))
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:                                                         # effekt spenner bare ~2×: lineær akse
        span = x.max() - x.min()
        ax.set_xlim(x.min() - 0.08 * span, x.max() + 0.3 * span)


def panel(ax, rows, key, xlabel, ylabel, lower_better, log=True, band=None):
    x = np.array([r[key] for r in rows])
    y = np.array([r["y"] for r in rows])
    sd = np.array([r["y_sd"] for r in rows])
    if band:
        ax.axhspan(*band, color="#efeee9", lw=0, zorder=0)            # seed-støybåndet, under alt annet
    front = pareto(x, -y if lower_better else y)
    ax.plot(x[front], y[front], color=INK2, lw=1.2, ls="--", zorder=2, solid_capstyle="round")
    ax.errorbar(x, y, yerr=sd, fmt="none", ecolor=GRID, elinewidth=1.5, capsize=0, zorder=1)
    on = np.isin(np.arange(len(x)), front)
    col = np.array([ARCH_COLOR[r["arch"]] for r in rows])
    wass = np.array([r["loss"] == "pixel_wass" for r in rows])
    hot = np.array([r["arch"] == "hotmap" for r in rows])
    for sel, marker, size in ((~wass & ~hot, "o", 30), (wass, "D", 24), (hot, "*", 110)):  # Sinkhorn: rombe, HOTMAP: stjerne
        ax.scatter(x[~on & sel], y[~on & sel], s=size, marker=marker, c=col[~on & sel],
                   edgecolor="white", linewidth=0.8, zorder=3)
        ax.scatter(x[on & sel], y[on & sel], s=size + 14, marker=marker, c=col[on & sel],  # fronten: mørk ring
                   edgecolor=INK, linewidth=1.3, zorder=4)
    set_xaxis(ax, x, log)
    ax.set_xlabel(xlabel, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    return [rows[i]["label"] for i in front]



def place_numbers(ax, x, y, nums, obstacles=(), placed=None, fontsize=6.5, pos=NUM_POS, z=5, clip=False):
    """Nummer ved punktene (x, y), lagt der det er ledig for andre nummer og punkter.

    Øverste punkt først: de viktigste får beste plass. Nummeret legges i første kandidatposisjon (pos, i pt) som er fri
    for både andre nummer og andre punkter, ellers der det er mest plass. obstacles: flere punkter (data-koordinater)
    som numrene skal unngå, men som ikke får nummer. placed: (px, py, halv bredde, halv høyde) i pt for tekst som
    allerede står der (se text_box).
    Kalles etter endelig layout (tight_layout/subplots_adjust), så avstandene regnes i den endelige figuren.
    Brukes også av result_figs.py og swap_fig.py, så alle figurene nummererer likt.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    ax.figure.canvas.draw()                                       # trengs for at transData skal være riktig
    k = ax.figure.dpi / 72
    pts = np.array([ax.transData.transform(p) for p in zip(x, y)]).reshape(-1, 2) / k
    obs = np.array([ax.transData.transform(p) for p in obstacles]).reshape(-1, 2) / k
    allp = np.vstack([pts, obs])
    placed = list(placed or [])                                   # (px, py, halv bredde, halv høyde), i pt
    cw = 1.9 * fontsize / 6.5                                     # halv tekstbredde per siffer i pt
    for i in np.argsort(-y, kind="stable"):
        px, py = pts[i]
        w = cw * len(str(nums[i]))
        best, best_s = pos[0], -1e9
        for dx, dy in pos:
            cx, cy = px + dx, py + dy
            d_lab = min((max(abs(cx - qx) - w - qw - 1, abs(cy - qy) - 3.5 - qh) for qx, qy, qw, qh in placed),
                        default=1e9)
            d_pt = min((np.hypot(cx - qx, cy - qy) - w - 4 for j, (qx, qy) in enumerate(allp) if j != i),
                       default=1e9)
            sc = min(d_lab, d_pt)                                 # positiv = ledig
            if sc > best_s:
                best, best_s = (dx, dy), sc
            if sc > 0:                                            # ledig, ikke let videre
                break
        dx, dy = best
        placed.append((px + dx, py + dy, w, 3.5))
        ax.annotate(str(nums[i]), (x[i], y[i]), xytext=(dx, dy), textcoords="offset points", fontsize=fontsize,
                    color=INK, ha="center", va="center", zorder=z, annotation_clip=clip,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    return placed


def text_box(t):
    """(midt x, midt y, halv bredde, halv høyde) i pt for en tekst som allerede er tegnet, til place_numbers(placed=)."""
    fig = t.figure
    bb = t.get_window_extent(fig.canvas.get_renderer())
    k = fig.dpi / 72
    return ((bb.x0 + bb.x1) / 2 / k, (bb.y0 + bb.y1) / 2 / k, bb.width / 2 / k, bb.height / 2 / k)


def family_handles(archs, ms=5.5):
    """Forklaring for arkitekturfamiliene i rekkefølgen i ARCH_COLOR (bare de som finnes i archs)."""
    return [Line2D([], [], marker="o", ls="", ms=ms, color=ARCH_COLOR[k], mec="white", mew=0.5,
                   label=LABEL[k].format(depth="").replace(" d", "")) for k in ARCH_COLOR
            if k != "hotmap" and k in set(archs)]


def number_points(ax, rows, key):
    """Nummer ved hvert punkt (navnene står i tabellen under figuren; 26 navn i figuren blir uleselig).

    HOTMAP har ikke nummer (står i forklaringen).
    """
    rows = [r for r in rows if r["no"] != ""]
    place_numbers(ax, [r[key] for r in rows], [r["y"] for r in rows], [r["no"] for r in rows])


def draw(a, rows, panels, lower, nb, thesis):
    """Hele figuren. thesis=True: uten tittel og bunntekst (står i bildeteksten), legenden øverst."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.4 if not thesis else 3.9), sharey=True)
    axes = np.atleast_1d(axes)
    fronts = {}
    for i, (ax, (key, xl)) in enumerate(zip(axes, panels)):
        fronts[key] = panel(ax, rows, key, xl, YLABEL.get(a.metric, a.metric) if i == 0 else None, lower,
                            log=key != "power_w", band=nb[0] if nb else None)
    if lower:
        axes[0].invert_yaxis()                                    # sharey: gjelder alle paneler; «bedre» er alltid opp
    seen = [k for k in ARCH_COLOR if k != "hotmap" and any(r["arch"] == k for r in rows)]
    handles = [Line2D([], [], marker="o", ls="", ms=5.5, color=ARCH_COLOR[k],
                      label=LABEL[k].format(depth="").replace(" d", "")) for k in seen]
    if any(r["loss"] == "pixel_wass" for r in rows):
        handles += [Line2D([], [], marker="D", ls="", ms=5, color=INK2, label="BCE + Sinkhorn loss")]
    if any(r["arch"] == "hotmap" for r in rows):
        handles += [Line2D([], [], marker="*", ls="", ms=9, color=INK, label=LABEL["hotmap"])]
    handles += [Line2D([], [], marker="o", ls="", ms=6, color="white", markeredgecolor=INK,
                       markeredgewidth=1.3, label="Pareto front")]
    if nb:
        handles += [Patch(facecolor="#efeee9", edgecolor="none", label="Within 2 seed-sd of the best")]
    top = 0.995 if thesis else 0.945
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, top), ncol=(len(handles) + 1) // 2,
               fontsize=7.5, frameon=False, labelcolor=INK2, handletextpad=0.4, columnspacing=1.4)
    if thesis:
        fig.tight_layout(rect=(0, 0, 1, 0.88))
    else:
        grade = "" if all(r["thesis_grade"] for r in rows) else " Not a protocol-grade run (see reports/report.md)."
        n_cnn = sum(r["arch"] != "hotmap" for r in rows)
        fig.suptitle("Detection quality vs. on-board cost ({} models{}, Jetson Nano {}, MAXN)".format(
            n_cnn, " + hot-pixel test on the " + a.hotmap_on.upper() if n_cnn < len(rows) else "", a.precision.upper()),
            color=INK, fontsize=11)
        seeds = sorted({r["seeds"] for r in rows})
        fig.text(0.01, 0.01, "Point: mean over {} seeds on the stitched test scene (bar: ± sd), coloured by architecture and "
                 "numbered as in the table below (by latency).\nDark ring and dashed line: Pareto front (no other model is "
                 "both cheaper and better). Grey band: within 2 × median seed-sd of the best model. Latency and energy axes "
                 "logarithmic. Campaigns {}.{}".format("–".join(map(str, seeds)), a.tags, grade), fontsize=7, color=INK2)
        fig.tight_layout(rect=(0, 0.06, 1, 0.88))
    for ax, (key, _) in zip(axes, panels):                        # numrene sist, i den endelige layouten
        number_points(ax, rows, key)
    return fig, fronts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", default="arch1,arch2", help="Jetson-kampanjer (TAG i bench.sh), kommaliste")
    ap.add_argument("--precision", default="fp16")
    ap.add_argument("--metric", default="test_f1_r1", help="kolonne i spatial.csv, f.eks. test_f1_r0, test_ot_cost_km")
    ap.add_argument("--spatial", default=str(HERE / "../results/spatial.csv"))
    ap.add_argument("--no-thesis", action="store_true", help="ikke kopier figuren til thesis_text/images/")
    ap.add_argument("--no-hotmap", action="store_true", help="uten hot-pixel-testen (bare CNN-ene)")
    ap.add_argument("--hotmap-on", choices=["cpu", "gpu"], default="cpu", help="hvilken Jetson-måling av hot-pixel-testen")
    a = ap.parse_args()
    rows, missing = load(a)
    if missing:
        print("mangler Jetson-måling ({} {}, kampanje {}), ikke med i figuren:".format(len(missing), a.precision, a.tags))
        for m in missing:
            print("   ", m)
    if not rows:
        raise SystemExit("ingen arkitekturer med Jetson-måling")
    lower = any(k in a.metric for k in LOWER_BETTER)
    n = 0
    for r in rows:                                                # rows er sortert på latens
        if r["arch"] == "hotmap":                                 # bare CNN-ene nummereres, så nummeret er det samme
            r["no"] = ""                                          # med og uten HOTMAP (tabell 8, alle resultatfigurer)
        else:
            n += 1
            r["no"] = n

    panels = [("e2e_ms", "Latency per patch (ms, median)")]
    if all(r["energy_mj"] is not None for r in rows):
        panels += [("energy_mj", "Energy per patch above idle (mJ)"), ("power_w", "Board power during inference (W)")]
    nb = noise_band(rows, lower)
    (HERE / "reports").mkdir(exist_ok=True)
    fig, fronts = draw(a, rows, panels, lower, nb, thesis=False)
    fig.savefig(HERE / "reports/arch_scatter.png", dpi=200, facecolor="white")
    plt.close(fig)
    if not a.no_thesis:
        # Kopi til oppgaveteksten (Typst kan ikke lese filer utenfor thesis_text/): uten tittel og bunntekst, de står i
        # bildeteksten i 04_quality_vs_cost.typ
        fig, _ = draw(a, rows, panels, lower, nb, thesis=True)
        fig.savefig(HERE / "../../thesis/thesis_text/images/arch_scatter.png", dpi=200, facecolor="white")
        plt.close(fig)
    if nb:
        print("seed-støybånd: {:.3f}–{:.3f} (median seed-sd {:.3f})".format(nb[0][0], nb[0][1], nb[1]))

    if not a.no_thesis:
        # Nummer → navn, lest av #csv() i 04_result.typ, så tabellen aldri kommer i utakt med figuren
        with open(HERE / "../../thesis/thesis_text/images/arch_scatter_models.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["no", "model", "params", "macs_m", "f1_r1", "f1_r1_sd", "ms", "mj", "w", "pareto"])
            for r in rows:
                if r["no"] == "":                                 # HOTMAP er ikke i modelltabellen
                    continue
                w.writerow([r["no"], r["label"], r["params"], "{:.1f}".format(r["macs"] / 1e6),
                            "{:.3f}".format(r["f1_r1"]), "{:.3f}".format(r["f1_r1_sd"]), "{:.1f}".format(r["e2e_ms"]),
                            "" if r["energy_mj"] is None else "{:.0f}".format(r["energy_mj"]),
                            "" if r["power_w"] is None else "{:.1f}".format(r["power_w"]),
                            "yes" if any(r["label"] in v for v in fronts.values()) else ""])

    keys = ["no", "label", "run", "arch", "depth", "width", "loss", "params", "macs", "seeds", "f1_r0", "f1_r1", "f1_r1_sd",
            "ot_cost_km", "ot_cost_km_sd", "e2e_ms", "infer_ms", "energy_mj", "energy_board_mj", "power_w", "idle_w",
            "thesis_grade", "n_jetson", "tag"] + ["pareto_" + k for k, _ in panels]
    for r in rows:
        for k, _ in panels:
            r["pareto_" + k] = r["label"] in fronts[k]
    with open(HERE / "reports/arch_tradeoff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    print("{:<4}{:<34}{:>7}{:>7}{:>8}{:>8}{:>9}{:>7}  Pareto".format("nr", "modell", "F1 r0", "F1 r1", "OT km", "ms", "mJ", "W"))
    for r in rows:
        print("{:<4}{:<34}{:>7.3f}{:>7.3f}{:>8.3f}{:>8.2f}{:>9}{:>7}  {}".format(
            r["no"], r["label"], r["f1_r0"], r["f1_r1"], r["ot_cost_km"], r["e2e_ms"],
            "–" if r["energy_mj"] is None else "{:.1f}".format(r["energy_mj"]),
            "–" if r["power_w"] is None else "{:.2f}".format(r["power_w"]),
            "/".join(k.split("_")[0] for k, _ in panels if r["pareto_" + k]) or "nei"))
    for k, v in fronts.items():
        print("Pareto ({}): {}".format(k, ", ".join(v)))
    print("-> reports/arch_scatter.png, reports/arch_tradeoff.csv" + ("" if a.no_thesis else
          ", thesis/thesis_text/images/{arch_scatter.png,arch_scatter_models.csv}"))


if __name__ == "__main__":
    main()
