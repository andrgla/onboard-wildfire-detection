"""Oppsummerer CloudScout-kjøringene i ../results/*.json som en markdown-tabell.

Kjøringer med samme navn bortsett fra _s<seed> på slutten slås sammen (snitt ± spredning over seeds).
Sortert på val celle-AP, som er kriteriet vi velger oppsett på; test vises, men brukes ikke til valg.

Kjør fra model/server/:  python summarize_results.py [filter] [--csv FIL]   (filter = delstreng i navnet, f.eks. fullres)
Med --csv skrives også én rad per oppsett (arkitektur, parametre, MAC, F1/AP snitt og sd) til FIL; det er det
spredningsplottet F1 mot latens/energi leser. Parametre og MAC tas fra config, eller regnes ut med ../archs.py
for eldre kjøringer uten dem (krever torch, altså på serveren).
"""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

COLS = [("val", "cell_ap", "val celle-AP"), ("val", "cell_auroc", "val celle-AUROC"),
        ("val", "pixel_auroc", "val piksel-AUROC"), ("val", "cell_f1", "val celle-F1"),
        ("val", "pred_fire_frac", "val pred. brann"), ("val", "patch_auroc", "val patch-AUROC"),
        ("test", "cell_ap", "test celle-AP"), ("test", "cell_auroc", "test celle-AUROC"),
        ("test", "cell_f1", "test celle-F1"), ("test", "pred_fire_frac", "test pred. brann"),
        ("test", "patch_auroc", "test patch-AUROC")]

args = sys.argv[1:]
csv_path = None
if "--csv" in args:
    i = args.index("--csv")
    csv_path = args[i + 1]
    del args[i:i + 2]
pattern = args[0] if args else ""


def size(r):
    """(arkitektur, depth, parametre, MAC) for en kjøring; eldre kjøringer er cloudscout uten tallene lagret."""
    c = r["config"]
    arch, depth, width = c.get("ARCH", "cloudscout"), c.get("DEPTH", 3), c.get("WIDTH", 1.0)
    if "params" not in c:
        sys.path.insert(0, "..")
        from archs import build, count_macs, count_params
        m = build(arch, depth, width)
        c["params"], c["macs"] = count_params(m), count_macs(m)
    return arch, depth, width, c["params"], c["macs"]


groups = defaultdict(list)
for f in sorted(Path("../results").glob("*.json")):
    r = json.loads(f.read_text())
    if "smoke" in r["name"] or pattern not in r["name"]:
        continue
    groups[re.sub(r"_s\d+$", "", r["name"])].append(r)

fmt = lambda v: f"{np.mean(v):.3f}" + (f" ± {np.std(v):.3f}" if len(v) > 1 else "")
rows = sorted(groups.items(), key=lambda kv: -np.mean([r["val"]["cell_ap"] for r in kv[1]]))
print("| oppsett | seeds | epoker | parametre | MAC/patch | " + " | ".join(c[2] for c in COLS) + " |")
print("|" + "---|" * (len(COLS) + 5))
csv_rows = []
for name, rs in rows:
    epochs = "/".join(str(r["best_epoch"]) for r in rs)
    arch, depth, width, params, macs = size(rs[0])
    print(f"| {name} | {len(rs)} | {epochs} | {params / 1e6:.3f} M | {macs / 1e9:.3f} G | "
          + " | ".join(fmt([r[s][k] for r in rs]) for s, k, _ in COLS) + " |")
    row = {"name": name, "arch": arch, "depth": depth, "width": width, "params": params, "macs": macs, "seeds": len(rs)}
    for s in ("val", "test"):
        for k in ("cell_f1", "cell_ap", "cell_auroc", "patch_f1", "patch_auroc", "pred_fire_frac"):
            v = [r[s][k] for r in rs]
            row[f"{s}_{k}"], row[f"{s}_{k}_sd"] = float(np.mean(v)), float(np.std(v))
    csv_rows.append(row)
if csv_path and csv_rows:
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader(); w.writerows(csv_rows)
    print(f"\nskrev {len(csv_rows)} rader til {csv_path}")
if rows:
    r = rows[0][1][0]
    print(f"\nfaktisk andel brannceller: val {r['val']['true_fire_frac']:.3f}, test {r['test']['true_fire_frac']:.3f}")
