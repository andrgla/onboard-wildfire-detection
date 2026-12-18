"""Aktiveringene i første konvolusjonslag (etter ReLU) for én patch, til CNN-figuren i teorikapitlet
(thesis/thesis_text/diagrams/cnn_simple.typ).

Laster en trent CloudScout (standard cloudscout_best_d4_s0: 13 bånd inn, 16 filtre i første lag), kjører
patchen PATCH fra ../data/preprocessed.npz gjennom enc[0] + ReLU og lagrer (16, 128, 128) som float16 til
../images/bands/first_layer_<PATCH>.npy, pluss en oversikt over alle 16 kartene i ../images/bands/first_layer_<PATCH>.png.
Bare én patch, så CPU holder.

Kjør fra model/server/ (på GPU-serveren, ikke lokalt):
    RUN=cloudscout_best_d4_s0 PATCH=scene_1_patch_9_10 ../../.venv/bin/python first_layer_maps.py
"""

import json
import os
import sys
import zipfile

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from archs import build
from sen2fire_dataset import SPLITS, dataset_path

RUN = os.environ.get("RUN", "cloudscout_best_d4_s0")
PATCH = os.environ.get("PATCH", "scene_1_patch_9_10")

# Patchens indeks i preprocessed.npz: rekkefølgen er de sorterte filnavnene i zip-en (som i preprocess.py)
scene = int(PATCH.split("_")[1])
split = next(s for s, scenes in SPLITS.items() if scene in scenes)
with zipfile.ZipFile(dataset_path()) as zf:
    names = sorted(n for n in zf.namelist()
                   if n.endswith(".npz") and any(f"scene{s}/" in n for s in SPLITS[split]))
idx = [os.path.basename(n)[:-4] for n in names].index(PATCH)

d = np.load("../data/preprocessed.npz")
assert d[f"{split}_scene"][idx] == scene, "rekkefølgen i npz stemmer ikke med zip-en"
x = torch.from_numpy(d[split][idx:idx + 1].astype(np.float32))

cfg = json.load(open(f"../results/{RUN}.json"))["config"]
model = build(cfg.get("ARCH", "cloudscout"), cfg.get("DEPTH", 3), cfg.get("WIDTH", 1.0))
model.load_state_dict(torch.load(f"../weights/{RUN}.pt", map_location="cpu"))
model.eval()
if not hasattr(model, "enc"):
    sys.exit(f"{RUN}: bare CloudScout-arkitekturene har enc[0] som første lag")

with torch.no_grad():
    act = torch.relu(model.enc[0](x))[0].numpy()             # (16, 128, 128)

out = f"../images/bands/first_layer_{PATCH}"
np.save(out + ".npy", act.astype(np.float16))
print(f"{RUN}, {PATCH} ({split}[{idx}]): {act.shape}")
for k, a in enumerate(act):
    print(f"  filter {k:2d}: snitt {a.mean():.3f}  maks {a.max():.3f}  andel > 0 {np.mean(a > 0):.0%}")

fig, axes = plt.subplots(4, 4, figsize=(10, 10))
for k, ax in enumerate(axes.flat):
    ax.imshow(act[k], cmap="gray", vmin=0, vmax=max(np.percentile(act[k], 99.5), 1e-6))
    ax.set_title(f"filter {k}", fontsize=9)
    ax.axis("off")
fig.suptitle(f"First conv layer after ReLU, {RUN}, {PATCH}")
fig.tight_layout()
fig.savefig(out + ".png", dpi=100)
print(f"-> {out}.npy, {out}.png")
