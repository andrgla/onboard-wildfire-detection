"""Fig. 28 (b) to ganger: originalen (val = scene 3, test = scene 4) og med val og test byttet (val = scene 4,
test = scene 3), for å se om fallet i recall kommer av modellene (overtilpasning til val) eller av scene 4.

Bare csv/json og matplotlib (ingen ML), kjøres på Mac-en fra model/:
    ../.venv/bin/python swap_fig.py          begge panelene -> images/swap/swap_valtest.png
    ../.venv/bin/python swap_fig.py --thesis begge panelene uten «(as in the thesis)» -> images/swap/swap_valtest.png og
                                             thesis/thesis_text/images/swap_valtest.png (<fig:swap_valtest>, fig. 23)
    ../.venv/bin/python swap_fig.py --b      bare det byttede panelet -> images/swap/swap_valtest_b.png og
                                             thesis/thesis_text/images/swap_valtest.png (<fig:swap_valtest>, fig. 29)
    Et valgfritt JSON-argument erstatter merknadene i det byttede panelet: '[[x, y, "tekst", ha, va], ...]'.
Leser:
    edge/reports/arch_tradeoff.csv   hvilke 26 CNN-er som er med, nummer og arkitektur (samme som fig. 27)
    results/spatial.csv              original val/test presisjon og recall innenfor 1 km (server/eval_spatial.py)
    results/spatial_swap.csv         det samme fra SWAP=1-kjøringen (server/swap_sweep.sh + eval_spatial.py SWAP=1,
                                     koden ligger i grenen exp/swap-valtest)
    results/hotpixel.json, results/hotpixel_swap.json   HOTMAP, terskel fra val (hotpixel_eval.py, SWAP=1)
Panelet tegnes med result_figs.pr_panel (samme farger etter arkitektur, nummer og forstørret innfelt som fig. 28 b).
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

import result_figs as R
from result_figs import plt

HERE = Path(__file__).resolve().parent


def load(spatial, hotpixel, val_scene, test_scene):
    rows = [r for r in csv.DictReader(open(HERE / "edge/reports/arch_tradeoff.csv"))]
    sp = {r["name"] + "_s0": r for r in csv.DictReader(open(HERE / spatial))}
    hp = json.loads((HERE / hotpixel).read_text())
    cnn, hot = [], None
    for r in rows:
        if r["run"] == "hotmap":
            v, t = hp[f"scene{val_scene}"]["val_thr"], hp[f"scene{test_scene}"]["val_thr"]
            hot = dict(run="hotmap", vp=v["prec_r1"], vr=v["rec_r1"], tp=t["prec_r1"], tr=t["rec_r1"],
                       fa=t["false_alarms_per_1000km2_r1"], f1=t["f1_r1"], vf1=v["f1_r1"])
        elif r["run"] in sp:
            s = sp[r["run"]]
            cnn.append(dict(run=r["run"], no=int(r["no"]), arch=r["arch"], loss=r["loss"], label=r["label"],
                            vp=float(s["val_prec_r1"]), vr=float(s["val_rec_r1"]),
                            tp=float(s["test_prec_r1"]), tr=float(s["test_rec_r1"]), f1=float(s["test_f1_r1"]),
                            vf1=float(s["val_f1_r1"]), fa=float(s["test_false_alarms_per_1000km2_r1"]),
                            seeds=int(s["seeds"])))
    return hot, cnn


def summary(name, hot, cnn):
    print(f"{name}: {len(cnn)} CNN-er, snitt val → test: presisjon {np.mean([r['vp'] for r in cnn]):.3f} → "
          f"{np.mean([r['tp'] for r in cnn]):.3f}, recall {np.mean([r['vr'] for r in cnn]):.3f} → "
          f"{np.mean([r['tr'] for r in cnn]):.3f}, F1 ≤1 km {np.mean([r['vf1'] for r in cnn]):.3f} → "
          f"{np.mean([r['f1'] for r in cnn]):.3f}; HOTMAP P {hot['vp']:.3f} → {hot['tp']:.3f}, "
          f"R {hot['vr']:.3f} → {hot['tr']:.3f}, F1 {hot['vf1']:.3f} → {hot['f1']:.3f}")


# Originalen: som fig. 28 (b)
NOTES_A = [(0.99, 0.785, "CNNs: precision holds,\nrecall drops", "right", "bottom"),
           (0.03, 0.46, "HOTMAP loses\nthe same recall", "left", "top")]
LAB_A = {"HOTMAP": ("v", -6, 4, "right"), "val": ("v", -2, -12, "left"), "test": ("t", 4, -9, "left")}
ZOOM_A = ((0.335, 0.535, 0.635, 0.785), (0.585, 0.02, 0.405, 0.34))
# Byttet: testpunktene ligger til høyre (høy recall), innfeltet nede til venstre
NOTES_B = [(0.99, 0.81, "CNNs: recall rises,\nprecision drops", "right", "bottom"),
           (0.03, 0.57, "HOTMAP gains\nthe same recall", "left", "top")]
LAB_B = {"HOTMAP": ("v", -4, 7, "right"), "val": ("v", -2, -12, "left"), "test": ("t", -2, -13, "right")}
ZOOM_B = ((0.755, 0.945, 0.37, 0.675), (0.02, 0.02, 0.46, 0.43))


if __name__ == "__main__":
    orig = load("results/spatial.csv", "results/hotpixel.json", 3, 4)
    summary("original (val 3 → test 4)", *orig)
    have_swap = (HERE / "results/spatial_swap.csv").exists()
    if have_swap:
        swap = load("results/spatial_swap.csv", "results/hotpixel_swap.json", 4, 3)
        summary("byttet (val 4 → test 3)", *swap)
    args = [a for a in sys.argv[1:] if a not in ("--b", "--thesis")]
    thesis = "--thesis" in sys.argv[1:] and have_swap   # begge panelene, som figur i oppgaveteksten
    only_b = "--b" in sys.argv[1:] and have_swap   # bare panel (b), som figur i oppgaveteksten
    notes_b = [tuple(n) for n in json.loads(args[0])] if args else NOTES_B
    panels = []
    if only_b:
        fig, ax = plt.subplots(figsize=(3.8, 4.65))
        panels.append((ax, swap, R.pr_panel(ax, *swap, "Validation scene 4 → test scene 3", notes_b, LAB_B,
                                            zoom=ZOOM_B, fa_pos=(0.03, 0.92))))
    else:
        fig, axes = plt.subplots(1, 2 if have_swap else 1, figsize=(7.2 if have_swap else 3.8, 4.1))
        axes = np.atleast_1d(axes)
        panels.append((axes[0], orig, R.pr_panel(axes[0], *orig, "(a) Validation scene 3 → test scene 4" + ("" if thesis else "\n(as in the thesis)"),
                                                 NOTES_A, LAB_A, zoom=ZOOM_A, fa_pos=(0.03, 0.92))))
        if have_swap:
            panels.append((axes[1], swap, R.pr_panel(axes[1], *swap, "(b) Validation scene 4 → test scene 3" if thesis else "(b) Swapped: validation scene 4\n→ test scene 3",
                                                     notes_b, LAB_B, zoom=ZOOM_B, fa_pos=(0.03, 0.92))))
    cnn = orig[1]
    fig.legend(handles=R.legend_handles(cnn, gpu_star=False, front=False), loc="lower center",
               ncol=3 if only_b else 5, fontsize=6, bbox_to_anchor=(0.5, -0.01), handletextpad=0.4, columnspacing=1.2)
    if only_b:
        fig.subplots_adjust(left=0.15, right=0.97, top=0.95, bottom=0.2)
    else:
        fig.subplots_adjust(left=0.085, right=0.99, top=0.88, bottom=0.25, wspace=0.3)
    for ax, (hot, c), pb in panels:                 # numrene sist, i den endelige layouten
        R.number_pr(ax, hot, c, pb)
    out = HERE / ("images/swap/swap_valtest_b.png" if only_b else "images/swap/swap_valtest.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("->", out)
    if only_b or thesis:
        shutil.copy(out, HERE / "../thesis/thesis_text/images/swap_valtest.png")
        print("-> thesis/thesis_text/images/swap_valtest.png")
