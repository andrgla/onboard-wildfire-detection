"""Lager en standard rapport fra Jetson-målingene i results/*.json (schema 2, se RESULTS.md).

Kjør på Mac-en fra model/edge/ (bare JSON og matplotlib, ingen ML):
    ../../.venv/bin/python report.py            # alle kjøringer
    ../../.venv/bin/python report.py d4         # bare kjøringer med "d4" i navnet

Skriver reports/report.md og reports/*.png (overskrives hver gang; results/ er kilden).
Konfigurasjon = (modell, presisjon, effektmodus). Gjentak av samme konfigurasjon (ulike --tag) slås sammen
til snitt ± standardavvik. Figurer som skal i oppgaven kopieres til thesis/thesis_text/images/.
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS, OUT = Path("results"), Path("reports")
STAGES = ["io", "preprocess", "infer", "score"]
STAGE_NAMES = {"io": "read patch", "preprocess": "preprocessing", "infer": "inference (incl. copies)",
               "score": "decision", "end_to_end": "end-to-end"}
# Eldre resultatfiler har protokollproblemene på norsk; oversettes ved prefiks så rapporten blir engelsk.
ISSUES_EN = [("klokkene er ikke låst", "clocks not locked (run sudo jetson_clocks)"),
             ("skrivebordet kjører", "desktop is running (set multi-user.target and reboot)"),
             ("swap er i bruk", None), ("kortets klokke er feil", None), ("ingen vifte registrert", None)]


def issue_en(s):
    for no, en in ISSUES_EN:
        if s.startswith(no):
            if en:
                return en
            arg = s[s.find("(") + 1:s.find(")")]
            if no.startswith("swap"):
                return "swap in use ({})".format(arg)
            if no.startswith("kortets"):
                return "board clock is wrong ({}), use --stamp from the Mac".format(arg)
            return "no fan detected ({}); report thermal throttling".format(arg)
    return s


# Plottfarger: paletten "In the sky with diamonds" (se RESULTS.md). Bare for dataelementer (stolper,
# linjer, markører), ikke tekst eller bakgrunn. Rekkefølgen er valgt så nabofarger kontrasterer:
# steg 1-4 i latency_breakdown, og [0]/[1] = rått/utvalg og hele kortet/over tomgang.
SERIES = ["#1a2f38",  # mørk skifer
          "#f49575",  # fersken
          "#a92d7b",  # magenta
          "#516e6f",  # grågrønn
          "#d98399",  # rosa
          "#55083d",  # plomme
          "#2fa3b0"]  # himmel-teal
# Farger til serier som må skilles fra hverandre (steg, ledd, konfigurasjoner, scenarier): som SERIES, men
# himmel-teal i stedet for grågrønn på plass 3. Grågrønn ligner mørk skifer som tynn linje og er nesten lik
# magenta for fargeblinde (RESULTS.md). Seks farger, så syklusen er den samme som før.
CYCLE = SERIES[:3] + [SERIES[6]] + SERIES[4:6]
INK, INK2, GRID = "#1a1a1a", "#52514e", "#e4e3df"
# Nedlink-regnestykket, samme antakelse som model/link/linksim.py: de 12 MSI-båndene i opprinnelig oppløsning
# (4 på 10 m, 6 på 20 m, 2 på 60 m) som uint16, uten aerosol-kanalen (Sentinel-5P, ikke et MSI-bånd), og for hele
# scenen det unike fotavtrykket (patchene overlapper, steg 384 px). Antakelse, ikke måling.
RAW_SAMPLES_PER_PX = 4 + 6 / 4 + 2 / 36
RAW_PATCH_BYTES = int(512 * 512 * RAW_SAMPLES_PER_PX * 2)
SCENE_GRID = (21, 24)                                   # testscenen (Sen2Fire scene 4), 8192 x 9344 px


def raw_scene_bytes(n_patches):
    rows, cols = SCENE_GRID
    px = (384 * (rows - 1) + 512) * (384 * (cols - 1) + 512)
    return int(px * RAW_SAMPLES_PER_PX * 2 * n_patches / (rows * cols))


SCORE_BYTES = 4
# Banesimuleringen (model/link/linksim.py) skriver hit; rapporten bruker den nyeste fila.
LINK_RESULTS = Path("../link/results")
LINK_PARTS = [("proc_s", "onboard processing (Jetson)"), ("wait_s", "wait for contact"),
              ("tx_s", "transmission"), ("prop_s", "propagation"), ("ground_s", "ground processing")]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})


def load(pattern):
    runs, skipped = [], []
    for f in sorted(RESULTS.glob("*.json")):
        r = json.loads(f.read_text())
        if pattern not in r.get("run", ""):
            continue
        if r.get("schema", 1) < 2:
            skipped.append(f.name)
            continue
        r["_file"] = f.name
        runs.append(r)
    return runs, skipped


def key(r):
    return "{} · {} · {}".format(r["run"].replace("cloudscout_", ""), r["precision"], r["protocol"]["nvpmodel"])


def f3(x):
    """Tre desimaler, eller – når verdien mangler (f.eks. vert-AUROC fra export_autoresearch.py)."""
    return "–" if x is None else "{:.3f}".format(x)


def ms(values):
    v = np.asarray([x for x in values if x is not None], float)
    if len(v) == 0:
        return "–"
    return "{:.2f}".format(v[0]) if len(v) == 1 else "{:.2f} ± {:.2f}".format(v.mean(), v.std(ddof=1))


def savefig(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    return name


def fig_breakdown(groups, colors):
    """Hvor tiden går: p50 per steg, stablet, med p99 ende-til-ende som merke."""
    names = list(groups)
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(names) + 1.6))
    for i, k in enumerate(names):
        left = 0.0
        for j, s in enumerate(STAGES):
            w = np.mean([r["latency_ms"][s]["p50"] for r in groups[k]])
            ax.barh(i, w, left=left, height=0.55, color=CYCLE[j], edgecolor="white", linewidth=2,
                    label=STAGE_NAMES[s] if i == 0 else None)
            left += w
        p99 = np.mean([r["latency_ms"]["end_to_end"]["p99"] for r in groups[k]])
        ax.plot([p99], [i], marker="|", markersize=16, color=INK, mew=2)
        ax.text(max(left, p99) + 0.3, i, "p50 {:.1f} · p99 {:.1f} ms".format(left, p99), va="center",
                color=INK2, fontsize=9)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("ms per patch (median per stage; | = p99 end-to-end)")
    ax.set_title("Where the time goes in the onboard pipeline (batch 1)", loc="left", color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18 - 0.02 * len(names)), ncol=4, fontsize=9)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.25)
    return savefig(fig, "latency_breakdown.png")


def fig_cdf(groups, colors):
    """Halen i ende-til-ende-latensen: kumulativ fordeling, alle gjentak slått sammen."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, rs in groups.items():
        t = np.sort(np.concatenate([r["per_patch_ms"]["end_to_end"] for r in rs]))
        ax.plot(t, np.arange(1, len(t) + 1) / len(t), color=colors[k], lw=2, label=k)
        p99 = np.percentile(t, 99)
        ax.plot([p99], [0.99], "o", ms=8, color=colors[k], mec="white", mew=2)
    ax.axhline(0.99, color=INK2, lw=0.8, ls=":")
    ax.text(ax.get_xlim()[0], 0.985, " p99", va="top", color=INK2, fontsize=8)
    ax.set_xlabel("end-to-end latency per patch (ms)")
    ax.set_ylabel("fraction of patches")
    ax.set_title("End-to-end latency distribution", loc="left", color=INK)
    ax.legend(loc="lower right", fontsize=9)
    return savefig(fig, "latency_cdf.png")


def fig_trace(groups, colors):
    """Latens per patch i kjørerekkefølge: avslører struping, jitter og trege SD-lesinger."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, rs in groups.items():
        t = np.asarray(rs[0]["per_patch_ms"]["end_to_end"])
        ax.plot(np.arange(len(t)), t, color=colors[k], lw=1.2, label=k + (" (first repeat)" if len(rs) > 1 else ""))
    ax.set_xlabel("patch no. (run order)")
    ax.set_ylabel("ms")
    ax.set_title("End-to-end latency over the run", loc="left", color=INK)
    ax.legend(loc="upper right", fontsize=9)
    return savefig(fig, "latency_trace.png")


def fig_downlink(runs):
    """Nedlink-volum: send alt rått vs. send bare patchene modellen velger (+ én score per patch)."""
    by_model = {}
    for r in runs:
        by_model.setdefault(r["run"], r)
    names = list(by_model)
    fig, ax = plt.subplots(figsize=(7, 0.9 * len(names) + 1.8))
    rows = []
    for i, m in enumerate(names):
        a = by_model[m]["accuracy"]
        raw = raw_scene_bytes(a["of"]) / 1e9
        sel = (a["downlinked"] * RAW_PATCH_BYTES + a["of"] * SCORE_BYTES) / 1e9
        y = 2 * i
        ax.barh(y, raw, height=0.7, color=SERIES[0], edgecolor="white", linewidth=2,
                label="downlink all raw" if i == 0 else None)
        ax.barh(y + 0.8, sel, height=0.7, color=SERIES[1], edgecolor="white", linewidth=2,
                label="onboard selection" if i == 0 else None)
        ax.text(raw, y, " {:.2f} GB".format(raw), va="center", color=INK2, fontsize=9)
        ax.text(sel, y + 0.8, " {:.2f} GB  ({:.0f}× less, recall {:.0%})".format(sel, raw / sel, a["recall"]),
                va="center", color=INK2, fontsize=9)
        rows.append((m, raw, sel, a))
    ax.set_yticks([2 * i + 0.4 for i in range(len(names))])
    ax.set_yticklabels([m.replace("cloudscout_", "") for m in names])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("data to ground for the test scene (GB, computed, not measured)")
    ax.set_title("Downlink: all raw vs. onboard selection", loc="left", color=INK)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.6)
    ax.legend(loc="lower right", fontsize=9)
    return savefig(fig, "downlink.png"), rows


def fig_energy(groups, colors):
    pw = {k: [r["power"] for r in rs if r["power"].get("measured")] for k, rs in groups.items()}
    pw = {k: v for k, v in pw.items() if v}
    if not pw:
        return None
    names = list(pw)
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(names) + 1.6))
    for i, k in enumerate(names):
        board = np.mean([p["energy_per_patch_j"]["board"] for p in pw[k]]) * 1e3
        net = np.mean([p["energy_per_patch_j"]["board_minus_idle"] for p in pw[k]]) * 1e3
        ax.barh(i, board, height=0.55, color=SERIES[0], edgecolor="white", linewidth=2,
                label="whole board" if i == 0 else None)
        ax.barh(i, net, height=0.3, color=SERIES[1], edgecolor="white", linewidth=2,
                label="above idle" if i == 0 else None)
        ax.text(board, i, " {:.1f} / {:.1f} mJ".format(board, net), va="center", color=INK2, fontsize=9)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("energy per patch (mJ), ≥30 s continuous pipeline, POM_5V_IN")
    ax.set_title("Energy per patch", loc="left", color=INK)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.3)
    ax.legend(loc="lower right", fontsize=9)
    return savefig(fig, "energy.png")


def load_linksim():
    files = sorted(LINK_RESULTS.glob("linksim_*.json"))
    return (json.loads(files[-1].read_text()), files[-1].name) if files else (None, None)


def dur(s):
    if s is None:
        return "–"
    if s < 1:
        return "{:.0f} ms".format(s * 1e3)
    if s < 120:
        return "{:.1f} s".format(s)
    if s < 7200:
        return "{:.1f} min".format(s / 60)
    return "{:.1f} h".format(s / 3600)


def fig_alert_cdf(sim):
    """Opptak -> levert, per scenario: kumulativ fordeling over alle overflyvninger, log-akse."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, (k, rows) in enumerate(sim["samples"].items()):
        t = np.sort([r["total_s"] for r in rows if r["delivered"]])
        if len(t):
            ax.step(np.concatenate([[t[0]], t]), np.arange(len(t) + 1) / len(rows), where="post",
                    color=CYCLE[i % len(CYCLE)], lw=2, label=k)
    ax.set_xscale("log")
    ax.set_xlabel("acquisition to delivery (s, log scale)")
    ax.set_ylabel("fraction of overpasses")
    for x, lab in [(60, "1 min"), (3600, "1 h")]:
        ax.axvline(x, color=INK2, lw=0.8, ls=":")
        ax.text(x, 1.02, lab, ha="center", color=INK2, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_title("Time from acquisition to delivered data", loc="left", color=INK, pad=14)
    ax.legend(loc="lower right", fontsize=8)
    return savefig(fig, "alert_cdf.png")


def fig_alert_parts(sim):
    """Hvor tiden går fra opptak til levering: median per ledd, side om side på log-akse.
    Ikke stablet: på en log-akse gir stablede stolper feil inntrykk av andelene."""
    names = list(sim["samples"])
    parts = [(f, lab) for f, lab in LINK_PARTS
             if any((r.get(f) or 0) > 0 for rows in sim["samples"].values() for r in rows)]
    floor = 1e-3
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(names) + 1.8))
    h = 0.8 / len(parts)
    for i, k in enumerate(names):
        rows = [r for r in sim["samples"][k] if r["delivered"]]
        for j, (f, lab) in enumerate(parts):
            v = float(np.median([r[f] for r in rows])) if rows else 0.0
            y = i - 0.4 + h * (j + 0.5)
            ax.barh(y, max(v, floor) - floor, left=floor, height=h * 0.9, color=CYCLE[j], edgecolor="white",
                    linewidth=1, label=lab if i == 0 else None)
            if v > 0:
                ax.text(max(v, floor) * 1.15, y, dur(v), va="center", color=INK2, fontsize=7)
    ax.set_xscale("log")
    ax.set_xlim(floor, ax.get_xlim()[1] * 20)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("median per component (s, log scale; zero components are not drawn)")
    ax.set_title("Where the time goes from acquisition to delivery", loc="left", color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8)
    return savefig(fig, "alert_parts.png")


def linksim_section(sim, fname, figs):
    """Markdown-seksjon for banesimuleringen (model/link/linksim.py)."""
    p, e, ch = sim["params"], sim["edge"], sim["checks"]
    L = ["## Acquisition to alert (simulated)\n",
         "From `link/results/{}` (`model/link/linksim.py`): {} propagated with SGP4 for {:.0f} days, fires at "
         "{}×{} points over {:.1f}° around {}, imaged on daylight passes within the {:.0f} km swath. Onboard "
         "processing is the measured Jetson time for one scene ({} patches, `{}`, {}): **{}**.{}\n".format(
             fname, p["sat"], p["days"], p["grid"], p["grid"], p["grid_span_deg"], p["fire_center"], p["swath_km"],
             e["n_patches"], e["file"], e["precision"], dur(e["scene_proc_s"]),
             "" if e["picked_from_thesis_grade"] else " ⚠ No protocol-compliant (✓) Jetson run yet; this used the "
                                                       "fastest run."),
         "| Scenario | What is sent | n | delivered | p50 | p95 | max | median wait | median transmission |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k in sim["samples"]:
        s = sim["summary"][k]
        what = ("{} B alert".format(p["alert_bytes"]) if k.startswith("C") else
                "{:.2f} GB raw".format(e["raw_bytes"] / 1e9 + p["backlog_gb"]) if k.startswith("A") else
                "{:.2f} GB selected".format(e["selected_bytes"] / 1e9))
        L.append("| `{}` | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            k, what, s["n"], s["delivered"], dur(s["total_p50_s"]), dur(s["total_p95_s"]), dur(s["total_max_s"]),
            dur(s["wait_p50_s"]), dur(s["tx_p50_s"])))
    L.append("")
    L += ["- `{}`: {}".format(k, v) for k, v in sim.get("scenarios", {}).items()]
    L.append("\nSanity checks: orbital period {:.1f} min at {:.0f} km; analytic maximum pass (T_o·α/π, ε = {:.0f}°) "
             "{:.1f} min vs. simulated {}. The D2D terminal is already in view when processing finishes in {:.0%} "
             "of overpasses.\n".format(
                 ch["orbital_period_min"], ch["mean_altitude_km"], p["xband_min_elev_deg"],
                 ch["analytic_max_pass_min"],
                 ", ".join("{} {:.1f} min".format(n.split(" ")[0].rstrip(","), v["max_pass_min"])
                           for n, v in ch["stations"].items()), ch["C_in_view_at_ready"] or 0))
    L.append("Assumptions:\n")
    L += ["- " + a for a in sim["assumptions"]]
    L.append("")
    for title, f, text in [
        ("Acquisition to delivery", figs[0], "Cumulative distribution over all simulated overpasses (log scale). "
                                             "A vertical line means every overpass gives the same time."),
        ("Where the time goes, end to end", figs[1], "Median per component, side by side on a log axis (not "
                                                     "stacked, which would misrepresent shares on a log axis). "
                                                     "Waiting for a contact dominates wherever it is non-zero.")]:
        L.append("### {}\n\n![{}]({})\n\n{}\n".format(title, title, f, text))
    return L


def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else ""
    runs, skipped = load(pattern)
    if not runs:
        raise SystemExit("no schema-2 results in results/ (run bench.sh)")
    groups = defaultdict(list)
    for r in sorted(runs, key=lambda r: (r["run"], r["protocol"]["nvpmodel"] or "", r["precision"], r["tag"])):
        groups[key(r)].append(r)
    colors = {k: CYCLE[i % len(CYCLE)] for i, k in enumerate(groups)}

    figs = [fig_breakdown(groups, colors), fig_cdf(groups, colors), fig_trace(groups, colors)]
    dl_fig, dl_rows = fig_downlink(runs)
    figs.append(dl_fig)
    e_fig = fig_energy(groups, colors)

    L = []
    L.append("# Jetson Nano: onboard measurements\n")
    L.append("Generated {} by `model/edge/report.py` from {} runs in `results/`. Format and protocol: "
             "[RESULTS.md](../RESULTS.md).\n".format(time.strftime("%Y-%m-%d %H:%M"), len(runs)))
    n_grade = sum(r["protocol"]["thesis_grade"] for r in runs)
    if n_grade < len(runs):
        L.append("> **{} of {} runs do not follow the benchmark protocol** (see the table below). Use only "
                 "runs marked ✓ in the thesis.\n".format(len(runs) - n_grade, len(runs)))

    L.append("## Summary per configuration\n")
    L.append("Mean ± standard deviation over repeats (n). Latency in ms, batch 1, all {} test patches.\n"
             .format(runs[0]["n_patches"]))
    L.append("| Configuration | n | protocol | e2e p50 | e2e p99 | inference p50 | preprocessing p50 | "
             "GPU time (trtexec) | energy/patch (mJ, above idle) | patch AUROC (host) | downlinked | recall |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, rs in groups.items():
        lat = lambda s, q: ms([r["latency_ms"][s][q] for r in rs])  # noqa: E731
        en = [r["power"]["energy_per_patch_j"]["board_minus_idle"] * 1e3 for r in rs if r["power"].get("measured")]
        ok = sum(r["protocol"]["thesis_grade"] for r in rs)
        a = rs[0]["accuracy"]
        trt_log = RESULTS / "trtexec_{}_{}.log".format(rs[0]["run"], rs[0]["precision"])
        gpu = "–"
        if trt_log.exists():
            for line in trt_log.read_text(errors="ignore").splitlines():
                if "] GPU Compute Time: min" in line:
                    gpu = line.split("median = ")[1].split(" ms")[0] if "median = " in line else "–"
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} ({}) | {}/{} | {:.2f} |".format(
            k, len(rs), "✓" if ok == len(rs) else "✗ {}/{}".format(ok, len(rs)), lat("end_to_end", "p50"),
            lat("end_to_end", "p99"), lat("infer", "p50"), lat("preprocess", "p50"), gpu,
            ms(en) if en else "not measured", f3(a["patch_auroc"]), f3(a["patch_auroc_host"]), a["downlinked"], a["of"],
            a["recall"]))
    L.append("")

    for title, f, text in [
        ("Where the time goes", figs[0], "Median per stage, stacked. If inference is only a small share, it is "
                                         "preprocessing and copying that need optimising, not the model."),
        ("The tail", figs[1], "Cumulative distribution of end-to-end latency. For a time-critical event, p99 and "
                              "max matter more than the mean."),
        ("Over the run", figs[2], "Latency rising over the run points to thermal throttling; isolated spikes "
                                  "to the SD card or background processes."),
        ("Downlink", figs[3], "Computed, not measured: the whole scene's unique footprint for all raw, {:.1f} MB per selected raw patch ({}), plus a {}-byte score per patch. "
                              "The saving only counts together with recall: fire patches the model does not select "
                              "never reach the ground.".format(RAW_PATCH_BYTES / 1e6, "12 bands at native resolution, uint16",
                                                                SCORE_BYTES)),
    ] + ([("Energy", e_fig, "Whole board (POM_5V_IN, incl. carrier board and USB) and above idle in the same power "
                            "mode. Above idle is the figure to compare with a downlink energy budget.")]
         if e_fig else []):
        L.append("## {}\n\n![{}]({})\n\n{}\n".format(title, title, f, text))

    sim, sim_file = load_linksim()
    if sim:
        a_figs = [fig_alert_cdf(sim), fig_alert_parts(sim)]
        figs += a_figs
        L += linksim_section(sim, sim_file, a_figs)
    else:
        L.append("## Acquisition to alert\n\nNo simulation in `../link/results/` (run `model/link/linksim.py`).\n")

    L.append("## Runs\n")
    L.append("| File | tag | mode | clocks locked | headless | swap | fan | GPU °C start→end | engine load (s) | "
             "deviation vs. torch | issues |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        p, t = r["protocol"], r["temps_c"]
        g0, g1 = t["start"].get("GPU-therm"), t["end"].get("GPU-therm")
        L.append("| `{}` | {} | {} | {} | {} | {} | {} | {}→{} | {:.1f} | {:.1e} | {} |".format(
            r["_file"], r["tag"] or "–", p["nvpmodel"], "✓" if p["clocks_locked"] else "✗",
            "✓" if p["headless"] else "✗", p["swap_used_mb"], p["fan_pwm"] or "–", g0, g1, r["engine_load_s"],
            r["numerics_vs_torch_fp32"]["prob_max_abs"], "; ".join(issue_en(s) for s in p["issues"]) or "–"))
    if skipped:
        L.append("\nNot included (older format without raw per-patch data): "
                 + ", ".join("`{}`".format(s) for s in skipped))
    env = runs[0]["env"]
    L.append("\nEnvironment: {}, TensorRT {}, Python {}, numpy {}. ONNX sha256 `{}`.".format(
        env["l4t"].lstrip("# "), env["tensorrt"], env["python"], env["numpy"], runs[0]["onnx_sha256"][:16]))

    OUT.mkdir(exist_ok=True)
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("-> {}/report.md and {} figures ({} runs, {} skipped)".format(
        OUT, len(figs) + (1 if e_fig else 0), len(runs), len(skipped)))


if __name__ == "__main__":
    main()
