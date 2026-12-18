"""Romlig evaluering av trente CloudScout-/archs-modeller: «nesten riktig sted» i km, på hele scener.

Celle-F1 straffer en prediksjon som bommer med én ~1 km-celle dobbelt (FP + FN), selv om fasiten (MODIS, ~1 km)
selv har omtrent den usikkerheten. Dette skriptet trener ingenting; det laster ../weights/<run>.pt og måler:

1. Streng celle-F1 (r = 0) og toleranse-F1 (r = 1, 2 celler ≈ km): en predikert brannceller teller som riktig hvis
   det finnes en fasit-brann innen r celler (Chebyshev, 8-naboskap), og motsatt for recall
   (relaxed precision/recall, Mnih & Hinton 2010; Wiedemann 1998).
2. Hendelser: sammenhengende fasit-områder (8-naboskap) er branner. Andel branner med en prediksjon innen r celler,
   og antall predikerte områder uten fasit-brann innen r (falske alarmer, også per 1000 km²).
3. Partiell optimal transport (W₁ med straff, Figalli 2010): hver predikert og hver fasit-celle har én enhet masse
   (~1 km²); masse flyttes til kostnad = avstand i km, umatchet masse koster τ = OT_MAX_KM / 2 per enhet, så et par
   matches bare hvis det ligger nærmere enn OT_MAX_KM. Løses eksakt som en tilordning (scipy linear_sum_assignment).
   Gir snittavstand for matchet masse (km) og andel matchet prediksjon/fasit.

Alt regnes på hele scener: Sen2Fire-patchene (512 px) ligger i et fullt rutenett med steg 384 px (128 px overlapp),
dvs. steg 96 px ved 128 px. Sannsynligheten snittes i overlappene; fasiten er lik der (sjekkes). Cellene følger
fasitens eget ~1 km-rutenett for hele scenen, som i cloudscout.py. Terskelen velges på val (høyest streng celle-F1 på
scenen, eller THR_METRIC, se under) og brukes uendret på test.

Kjør fra model/server/:  CUDA_VISIBLE_DEVICES=0 ../../.venv/bin/python eval_spatial.py [filter ...]
                         (filter = delstrenger i run-navnet; standard "arch_" "best_d" "wass_")
Miljøvariabler: OT_MAX_KM (3), OT_EXTRA_KM (kommaliste, "2,4": OT-kost også med disse grensene, nøkler
                ot_cost_km_m<km>, til robusthetssjekk), THR_METRIC (f1_r0 = streng celle-F1, standard; f1_r1 /
                f1_r2 = toleranse-F1; gir egne utfiler results/spatial_thr_<metric>/ og .csv), FIG (kommaliste med run-navn som får kartfigur; standard
                cloudscout_arch_mobilenet_unet_s0,cloudscout_best_d4_s0)
SAVE_NPZ (kommaliste med run-navn): lagrer test-scenen (sannsynlighet, cellescore, terskel) til
                ../results/scene_eval_<run>.npz, tegnes lokalt av ../scene_eval_fig.py
SCORES_ONLY=1: regner ingen metrikker og skriver ikke spatial/*.json eller .csv; lagrer bare cellescore og fasit for
                val og test til ../results/cell_scores/<run>.npz (PR-kurver, tegnes lokalt av ../quality_figs.py)
Ut: ../results/spatial/<run>.json, ../results/spatial.csv (snitt ± sd over seeds), ../images/spatial/spatial_<run>_<split>.png
"""

import csv
import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, "..")
from archs import build  # noqa: E402

CELL = 24.75                     # ~1 km i 40 m-piksler (som i cloudscout.py)
PX_KM = 0.04                     # 40 m per piksel ved 128 px
STRIDE, SIZE = 96, 128           # patch-steg og -størrelse ved 128 px (384 / 512 ved 10 m)
SWAP = os.environ.get("SWAP", "0") == "1"             # bytt val og test (scene 4 = val, scene 3 = test)
SCENES = ({"val": (4, 21, 24), "test": (3, 14, 36)} if SWAP
          else {"val": (3, 14, 36), "test": (4, 21, 24)})   # split -> (scene, rader, kolonner) i Sen2Fire
RADII = (0, 1, 2)                # toleranse i celler (≈ km)
OT_MAX_KM = float(os.environ.get("OT_MAX_KM", 3))
OT_EXTRA_KM = [float(v) for v in os.environ.get("OT_EXTRA_KM", "2,4").split(",") if v]
THR_METRIC = os.environ.get("THR_METRIC", "f1_r0")
assert THR_METRIC in ("f1_r0", "f1_r1", "f1_r2"), THR_METRIC
OUT = "spatial" if THR_METRIC == "f1_r0" else f"spatial_thr_{THR_METRIC}"
OT_MAX_CELLS = 4000              # over dette blir tilordningen for treg; da hoppes OT over (NaN)
FIG = os.environ.get("FIG", "cloudscout_arch_mobilenet_unet_s0,cloudscout_best_d4_s0").split(",")
SAVE_NPZ = [r for r in os.environ.get("SAVE_NPZ", "").split(",") if r]   # run som lagrer test-scenen til tesefiguren
SCORES_ONLY = os.environ.get("SCORES_ONLY", "0") == "1"
device = "cuda" if torch.cuda.is_available() else "cpu"


# --- Celler: samme rutenett-logikk som cloudscout.py (kopiert, så dette skriptet ikke starter trening) ---
def cell_grid(edges, n, size=CELL):
    """Cellegrenser langs én akse: fasitens egne kanter, og stripper uten kant deles i celler på ~size px."""
    pts = [0]
    for e in edges:
        if e - pts[-1] >= size / 10:
            pts.append(e)
    if len(pts) > 1 and n - pts[-1] < size / 10:
        pts.pop()
    pts.append(n)
    bounds = [0]
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(1, round((b - a) / size))
        bounds += [a + (b - a) * j / k for j in range(1, k + 1)]
    return np.unique(np.round(bounds).astype(int))


def cells(p, m, size=CELL):
    """(H, W) sannsynlighet og maske -> snitt-sannsynlighet, hard etikett og rad-/kolonnegrenser per celle."""
    ys = cell_grid(np.flatnonzero(np.diff(m, axis=0).any(axis=1)) + 1, m.shape[0], size)
    xs = cell_grid(np.flatnonzero(np.diff(m, axis=1).any(axis=0)) + 1, m.shape[1], size)
    area = np.outer(np.diff(ys), np.diff(xs))
    mean = lambda a: np.add.reduceat(np.add.reduceat(a.astype(np.float64), ys[:-1], axis=0), xs[:-1], axis=1) / area
    return mean(p), mean(m) >= 0.5, ys, xs


# --- Scene-mosaikk ---
def patch_positions(scene, rows, cols):
    """Rad/kolonne (1-indeksert) for patchene i samme rekkefølge som preprocessed.npz (sorterte filnavn i zip-en)."""
    names = sorted(f"scene{scene}/scene_{scene}_patch_{r}_{c}.npz"
                   for r in range(1, rows + 1) for c in range(1, cols + 1))
    return [tuple(map(int, re.search(r"patch_(\d+)_(\d+)\.npz", n).groups())) for n in names]


def mosaic(a, pos, rows, cols, reduce="mean"):
    """(N, H, W) patcher -> (H_scene, W_scene) scene; overlapp snittes (mean) eller sjekkes for likhet (label)."""
    H, W = STRIDE * (rows - 1) + SIZE, STRIDE * (cols - 1) + SIZE
    acc, cnt = np.zeros((H, W)), np.zeros((H, W))
    for ai, (r, c) in zip(a, pos):
        y, x = (r - 1) * STRIDE, (c - 1) * STRIDE
        acc[y:y + SIZE, x:x + SIZE] += ai
        cnt[y:y + SIZE, x:x + SIZE] += 1
    out = acc / cnt
    if reduce == "label":                     # i overlapp må alle patcher være enige; ellers er rekkefølgen feil
        bad = ((out > 0) & (out < 1)).mean()
        assert bad < 1e-3, f"fasiten er uenig i {bad:.2%} av scenen: feil patch-rekkefølge?"
        out = out >= 0.5
    return out


# --- Metrikker på cellerutenettet ---
EIGHT = np.ones((3, 3), bool)


def dilate(a, r):
    return a if r == 0 else ndimage.binary_dilation(a, np.ones((2 * r + 1, 2 * r + 1), bool))


def f1(p, r):
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def tolerance_scores(pred, true, r):
    """Toleranse-precision/-recall/-F1 med radius r celler (r = 0 gir vanlig celle-F1)."""
    prec = (pred & dilate(true, r)).sum() / max(pred.sum(), 1)
    rec = (true & dilate(pred, r)).sum() / max(true.sum(), 1)
    return float(prec), float(rec), float(f1(prec, rec))


def event_scores(pred, true, r, area_km2):
    """Brann = sammenhengende fasit-område. Oppdaget hvis en prediksjon ligger innen r celler."""
    ev, n_ev = ndimage.label(true, EIGHT)
    pr, n_pr = ndimage.label(pred, EIGHT)
    near_pred, near_true = dilate(pred, r), dilate(true, r)
    detected = len(set(np.unique(ev[near_pred])) - {0})
    false_alarm = n_pr - len(set(np.unique(pr[near_true])) - {0})
    return {"events": n_ev, "event_recall": detected / max(n_ev, 1), "pred_regions": n_pr,
            "false_alarms": false_alarm, "false_alarms_per_1000km2": 1000 * false_alarm / area_km2}


def partial_ot(pred, true, cy, cx, max_km=OT_MAX_KM):
    """Partiell W₁ mellom predikerte og fasit-celler (én masseenhet per celle), avstand i km.

    Kostmatrise (P+T) x (T+P): prediksjon->fasit = avstand, alt->dummy = τ, dummy->dummy = 0. Et par matches
    dermed bare hvis avstanden < 2τ = max_km. Returnerer snittavstand for matchede par, andel matchet av
    prediksjon og fasit, og snittkost per masseenhet.
    """
    P = np.argwhere(pred); T = np.argwhere(true)
    nP, nT = len(P), len(T)
    nan = {"ot_match_km": np.nan, "ot_match_pred": np.nan, "ot_match_true": np.nan, "ot_cost_km": np.nan}
    if nP == 0 or nT == 0 or nP + nT > OT_MAX_CELLS:
        if nP + nT > OT_MAX_CELLS:
            print(f"  OT hoppet over: {nP} + {nT} celler", flush=True)
        return nan
    tau = max_km / 2
    pp = np.stack([cy[P[:, 0]], cx[P[:, 1]]], 1); tt = np.stack([cy[T[:, 0]], cx[T[:, 1]]], 1)
    D = np.linalg.norm(pp[:, None] - tt[None], axis=2)
    C = np.block([[D, np.full((nP, nP), tau)], [np.full((nT, nT), tau), np.zeros((nT, nP))]])
    ri, ci = linear_sum_assignment(C)          # kun dummy-delen avhenger av τ
    real = (ri < nP) & (ci < nT)
    d = D[ri[real], ci[real]]
    return {"ot_match_km": float(d.mean()) if len(d) else np.nan, "ot_match_pred": real.sum() / nP,
            "ot_match_true": real.sum() / nT, "ot_cost_km": float(C[ri, ci].sum() / (nP + nT))}


def best_threshold(y_true, score):
    pr, rc, th = precision_recall_curve(y_true, score)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[np.argmax(f[:-1])])


def pick_threshold(true, p):
    """Terskel på val-scenen som maksimerer THR_METRIC. f1_r0 via PR-kurven; toleranse-F1 ved å prøve alle
    (avrundede) sannsynlighetsverdier, siden dilatasjonen gjør at den ikke kan leses av én PR-kurve."""
    if THR_METRIC == "f1_r0":
        return best_threshold(true.ravel(), p.ravel())
    rad = int(THR_METRIC[-1])
    cand = np.unique(np.round(p[p >= 0.01], 3))
    f = [tolerance_scores(p >= t, true, rad)[2] for t in cand]
    return float(cand[int(np.argmax(f))])


# --- Figur: kategori per celle over gråtone-RGB ---
CATS = ["hit", "FP ≤1 km", "FP far away", "FN ≤1 km", "FN missed"]
CMAP = ListedColormap(["#2ca02c", "#ff7f0e", "#d62728", "#7fb8e6", "#1f4e9c"])


def to_grey(x_scene):
    rgb = x_scene.transpose(1, 2, 0)
    lo, hi = np.percentile(rgb, [2, 98], axis=(0, 1))
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
    return 0.35 + 0.3 * rgb @ np.array([0.299, 0.587, 0.114])


def scene_figure(run, split, grey, prob, mask, pred, true, ys, xs, metrics):
    """To paneler: sannsynlighet per piksel med fasit-kontur, og kategori per ~1 km-celle (treff/FP/FN)."""
    near_t, near_p = dilate(true, 1), dilate(pred, 1)
    cat = np.full(pred.shape, np.nan)
    cat[pred & true] = 0
    cat[pred & ~true & near_t] = 1
    cat[pred & ~near_t] = 2
    cat[true & ~pred & near_p] = 3
    cat[true & ~near_p] = 4
    up = np.repeat(np.repeat(cat, np.diff(ys), axis=0), np.diff(xs), axis=1)
    h, w = grey.shape
    wide = w > 1.5 * h                                   # val-scenen er bred: panelene under hverandre
    fig, axes = plt.subplots(2 if wide else 1, 1 if wide else 2,
                             figsize=(16, 2 * (16 * h / w) + 1.5) if wide else (18, 9 * h / w + 1))
    ext = (0, w * PX_KM, h * PX_KM, 0)
    for ax in axes:
        ax.imshow(grey, cmap="gray", vmin=0, vmax=1, extent=ext)
        ax.set(xlabel="km", ylabel="km")
    axes[0].imshow(prob, cmap="Reds", vmin=0, vmax=1, alpha=0.8 * prob, extent=ext)
    axes[0].contour(np.linspace(0, w * PX_KM, w), np.linspace(0, h * PX_KM, h), mask.astype(float), [0.5],
                    colors="c", linewidths=1)
    axes[0].plot([], [], c="c", label="ground truth (MODIS)"); axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title("Predicted fire probability per pixel", fontsize=10)
    axes[1].imshow(up, cmap=CMAP, vmin=-0.5, vmax=4.5, alpha=0.75, extent=ext, interpolation="nearest")
    for i, name in enumerate(CATS):
        axes[1].plot([], [], "s", c=CMAP(i), label=name)
    axes[1].legend(loc="upper right", fontsize=8, framealpha=0.9)
    axes[1].set_title(f"Per ~1 km cell above val threshold {metrics['thr']:.2f}", fontsize=10)
    m = metrics
    fig.suptitle(f"{run.removeprefix('cloudscout_')}, {split}: cell F1 {m['f1_r0']:.2f}, F1 ≤1 km {m['f1_r1']:.2f}, "
                 f"fires found {m['event_recall_r1']:.0%} of {m['events_r1']}, "
                 f"OT {m['ot_match_km']:.2f} km", fontsize=11)
    suffix = "" if THR_METRIC == "f1_r0" else f"_thr_{THR_METRIC}"
    plt.tight_layout(); fig.savefig(f"../images/spatial/spatial_{run}_{split}{suffix}.png", dpi=130); plt.close(fig)


# --- Data og scener (felles for alle run) ---
_npz = np.load("../data/preprocessed.npz")
_src = {"val": "test", "test": "val"} if SWAP else {"val": "val", "test": "test"}   # split -> nøkkel i npz-en
d = {s + k[len(src):]: _npz[k] for s, src in _src.items() for k in _npz.files
     if k.split("_")[0] == src}   # les én gang (npz leser på nytt ved hvert oppslag)
SC = {}
for split, (scene, rows, cols) in SCENES.items():
    assert len(d[split]) == rows * cols and (d[split + "_scene"] == scene).all()
    pos = patch_positions(scene, rows, cols)
    m = mosaic(d[split + "_mask"].astype(float), pos, rows, cols, reduce="label")
    _, true, ys, xs = cells(np.zeros(m.shape), m)
    cy, cx = (ys[:-1] + ys[1:]) / 2 * PX_KM, (xs[:-1] + xs[1:]) / 2 * PX_KM
    area = float(m.size * PX_KM ** 2)
    SC[split] = dict(pos=pos, rows=rows, cols=cols, mask=m, true=true, ys=ys, xs=xs, cy=cy, cx=cx, area=area)
    print(f"{split}: scene {scene} {m.shape[0]}x{m.shape[1]} px = {area:.0f} km², {true.size} celler, "
          f"{true.sum()} brannceller, {ndimage.label(true, EIGHT)[1]} branner", flush=True)


def scene_rgb(split):
    s = SC[split]
    return to_grey(np.stack([mosaic(d[split][:, b], s["pos"], s["rows"], s["cols"]) for b in (3, 2, 1)]))


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([torch.sigmoid(model(torch.from_numpy(b).float().to(device))).cpu()
                      for b in np.array_split(x, int(np.ceil(len(x) / 64)))]).numpy()[:, 0]


# --- Alle run ---
filters = sys.argv[1:] or ["arch_", "best_d", "wass_"]
runs = sorted(os.path.basename(f)[:-5] for f in glob.glob("../results/cloudscout_*.json")
              if any(s in f for s in filters) and "fullres" not in f
              and os.path.exists(f"../weights/{os.path.basename(f)[:-5]}.pt"))
print(f"{len(runs)} run: {', '.join(runs)}", flush=True)
os.makedirs(f"../results/{OUT}", exist_ok=True)
os.makedirs("../images/spatial", exist_ok=True)
print(f"terskel valgt på val etter {THR_METRIC}; ut: ../results/{OUT}/", flush=True)
rows_out = []
for run in runs:
    cfg = json.load(open(f"../results/{run}.json"))["config"]
    model = build(cfg.get("ARCH", "cloudscout"), cfg.get("DEPTH", 3), cfg.get("WIDTH", 1.0)).to(device)
    model.load_state_dict(torch.load(f"../weights/{run}.pt", map_location=device))
    pc, prob = {}, {}
    for split, s in SC.items():
        prob[split] = mosaic(predict(model, d[split]), s["pos"], s["rows"], s["cols"])
        pc[split] = cells(prob[split], s["mask"])[0]            # samme celler som fasiten (kantene kommer fra masken)
    thr = pick_threshold(SC["val"]["true"], pc["val"])
    if SCORES_ONLY:
        os.makedirs("../results/cell_scores", exist_ok=True)
        np.savez_compressed(f"../results/cell_scores/{run}.npz", thr=thr, thr_metric=THR_METRIC,
                            **{f"{sp}_{k}": v for sp in SC for k, v in
                               (("score", pc[sp].astype(np.float32)), ("true", SC[sp]["true"]))})
        print(f"{run}: cellescore lagret (terskel {thr:.4f})", flush=True)
        continue
    res = {"run": run, "config": cfg, "thr": thr, "thr_metric": THR_METRIC, "ot_max_km": OT_MAX_KM}
    for split, s in SC.items():
        pred, true = pc[split] >= thr, s["true"]
        r = {"pred_cells": int(pred.sum()), "true_cells": int(true.sum())}
        for rad in RADII:
            pr_, rc_, f_ = tolerance_scores(pred, true, rad)
            r.update({f"prec_r{rad}": pr_, f"rec_r{rad}": rc_, f"f1_r{rad}": f_})
            if rad > 0:
                r.update({f"{k}_r{rad}": v for k, v in event_scores(pred, true, rad, s["area"]).items()})
        r.update(partial_ot(pred, true, s["cy"], s["cx"]))
        for m in OT_EXTRA_KM:
            r[f"ot_cost_km_m{m:g}"] = partial_ot(pred, true, s["cy"], s["cx"], max_km=m)["ot_cost_km"]
        res[split] = {k: (float(v) if not isinstance(v, int) else v) for k, v in r.items()}
        print(f"{run} {split}: F1 r0/r1/r2 {r['f1_r0']:.3f}/{r['f1_r1']:.3f}/{r['f1_r2']:.3f}  "
              f"branner funnet (1 km) {r['event_recall_r1']:.0%} av {r['events_r1']}  "
              f"falske alarmer {r['false_alarms_r1']}  OT {r['ot_match_km']:.2f} km "
              f"(matchet pred {r['ot_match_pred']:.0%}, fasit {r['ot_match_true']:.0%})", flush=True)
        if run in SAVE_NPZ and split == "test":   # tegnes lokalt av ../scene_eval_fig.py
            np.savez_compressed(f"../results/scene_eval_{run}.npz", prob=prob[split].astype(np.float16),
                                cell_score=pc[split].astype(np.float32), true=true, pred=pred, mask=s["mask"],
                                ys=s["ys"], xs=s["xs"], thr=thr, rows=s["rows"], cols=s["cols"],
                                stride=STRIDE, size=SIZE, px_km=PX_KM, f1_r0=r["f1_r0"], f1_r1=r["f1_r1"],
                                ot_cost_km=r["ot_cost_km"])
        if run in FIG:
            scene_figure(run, split, scene_rgb(split), prob[split], s["mask"], pred, true, s["ys"], s["xs"], {**r, "thr": thr})
    with open(f"../results/{OUT}/{run}.json", "w") as f:
        json.dump(res, f, indent=1)
    rows_out.append(res)
if SCORES_ONLY:
    sys.exit(0)

# --- Snitt ± sd over seeds -> CSV og markdown-tabell ---
KEYS = ["f1_r0", "f1_r1", "f1_r2", "prec_r1", "rec_r1", "event_recall_r1", "false_alarms_per_1000km2_r1",
        "ot_match_km", "ot_match_pred", "ot_match_true", "ot_cost_km"] + [f"ot_cost_km_m{m:g}" for m in OT_EXTRA_KM]
groups = {}
rows_out = [json.load(open(f)) for f in sorted(glob.glob(f"../results/{OUT}/*.json"))]   # alle run, ikke bare filteret
for r in rows_out:
    groups.setdefault(re.sub(r"_s\d+$", "", r["run"]), []).append(r)
table = []
for name, rs in groups.items():
    row = {"name": name, "seeds": len(rs)}
    for split in SC:
        for k in KEYS:
            v = np.array([r[split].get(k, np.nan) for r in rs], float)   # eldre JSON mangler nyere nøkler
            row[f"{split}_{k}"], row[f"{split}_{k}_sd"] = np.nanmean(v), np.nanstd(v)
    table.append(row)
if table:
    with open(f"../results/{OUT}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    print("\n| Run | test celle-F1 | test F1 ≤1 km | test F1 ≤2 km | branner funnet ≤1 km | falske alarmer /1000 km² "
          "| OT-avstand (km) | OT-kost (km) | OT matchet pred / fasit |\n|---|---|---|---|---|---|---|---|---|")
    for row in sorted(table, key=lambda r: -r["test_f1_r1"]):
        g = lambda k: f"{row['test_' + k]:.3f} ± {row['test_' + k + '_sd']:.3f}"
        print(f"| {row['name'].removeprefix('cloudscout_')} | {g('f1_r0')} | {g('f1_r1')} | {g('f1_r2')} | "
              f"{row['test_event_recall_r1']:.0%} | {row['test_false_alarms_per_1000km2_r1']:.1f} | "
              f"{row['test_ot_match_km']:.2f} | {g('ot_cost_km')} | {row['test_ot_match_pred']:.0%} / {row['test_ot_match_true']:.0%} |")
    print(f"-> ../results/{OUT}/*.json, ../results/{OUT}.csv, ../images/spatial/spatial_*.png")
