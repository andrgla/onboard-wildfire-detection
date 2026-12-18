"""Eksporterer en trent segmenteringsmodell (CloudScout eller en annen arkitektur i ../archs.py) til ONNX for Jetson Nano (TensorRT 8.2), pluss alt kortet trenger.

Kjøres på GPU-serveren fra model/edge/ (aldri lokalt, og aldri på Nano):
    ../../.venv/bin/python export_onnx.py
    RUN=cloudscout_best_d2_s0 ../../.venv/bin/python export_onnx.py      # annen modell
    RUN=cloudscout_arch_unet_s0 ../../.venv/bin/python export_onnx.py    # arkitekturen leses fra results/<RUN>.json

Skriver til artifacts/<RUN>/:
    model.onnx      opset 13, fast form (1, 13, 128, 128). Utganger: "prob" (1, 1, 128, 128) sannsynlighet
                    per piksel, og "patch_score" (1,) = høyeste snitt-sannsynlighet over faste ~1 km-celler
                    (samme patch-score som evaluate() i server/cloudscout.py), så avgjørelsen skjer på GPU-en.
    meta.json       båndstatistikk fra train (klipp + standardisering), terskler fra val, sha256 av ONNX-fila,
                    versjoner. Nano-sida leser alt herfra og hardkoder ingenting.
    test_raw.npy    test-splitten (scene 4) nedskalert til 128 px, men IKKE klippet eller standardisert:
                    forbehandlingen skal kjøres og måles på kortet. float32, (N, 13, 128, 128), ukomprimert
                    så mmap_mode="r" virker på Nano.
    test_mask.npy, test_fire.npy   fasit per piksel og per patch.
    ref_prob.npy, ref_patch.npy    torch FP32-utganger for de første N_REF test-patchene, til å sammenligne
                                   med TensorRT FP16 på kortet.

Båndstatistikken lagres ikke av preprocess.py, så den regnes på nytt her med samme kode (band_stats) og
sjekkes mot data/preprocessed.npz før noe skrives.
"""

import hashlib
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxsim import simplify

sys.path.insert(0, "..")
from preprocess import band_stats, load_split  # noqa: E402
from archs import build, count_macs  # noqa: E402
from sen2fire_dataset import SPLITS  # noqa: E402

RUN = os.environ.get("RUN", "cloudscout_best_d4_s0")
OPSET = 13          # TensorRT 8.2 er trygg opp til ~13
CELL = 25           # round(24.75), samme faste rutenett som patch-scoren i server/cloudscout.py
N_REF = 32
OUT = f"artifacts/{RUN}"


# --- Modell: bygges med ../archs.py (samme kode som treningen i server/cloudscout.py). Eldre kjøringer uten ARCH
# i config er CloudScout; state_dict-lastingen under feiler høyt hvis arkitekturen ikke stemmer.


class Deployed(nn.Module):
    """Nettet + sigmoid + patch-score, slik at hele avgjørelsen ligger i én TensorRT-motor."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        prob = torch.sigmoid(self.net(x))
        patch_score = nn.functional.avg_pool2d(prob, CELL).amax(dim=(1, 2, 3))
        return prob, patch_score


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


os.makedirs(OUT, exist_ok=True)
with open(f"../results/{RUN}.json") as f:
    res = json.load(f)
depth = res["config"]["DEPTH"]
arch = res["config"].get("ARCH", "cloudscout")
width = res["config"].get("WIDTH", 1.0)

# --- Båndstatistikk fra train, sjekket mot preprocessed.npz ---
print("leser train fra Sen2Fire-zip (tar noen minutter) ...", flush=True)
train = load_split(SPLITS["train"])[0]
lo, hi, mean, std = band_stats(train)
first = (np.clip(train[:4], lo, hi) - mean) / std
stored = np.load("../data/preprocessed.npz")["train"][:4]
err = float(np.abs(first - stored).max())
print(f"båndstatistikk: maks avvik mot preprocessed.npz {err:.2e}")
assert err < 1e-3, "båndstatistikken stemmer ikke med preprocessed.npz; ikke eksporter med feil normalisering"
del train

# --- Test-split, rå (forbehandles på kortet) ---
print("leser test ...", flush=True)
test_x, test_fire, test_mask, _ = load_split(SPLITS["test"])
test_x = np.ascontiguousarray(test_x, dtype=np.float32)
np.save(f"{OUT}/test_raw.npy", test_x)
np.save(f"{OUT}/test_mask.npy", test_mask)
np.save(f"{OUT}/test_fire.npy", test_fire)

# --- Modell og eksport ---
net = build(arch, depth, width)
net.load_state_dict(torch.load(f"../weights/{RUN}.pt", map_location="cpu"))
model = Deployed(net).eval()
dummy = torch.zeros(1, 13, 128, 128)
onnx_path = f"{OUT}/model.onnx"
torch.onnx.export(model, dummy, onnx_path, opset_version=OPSET, dynamo=False,
                  input_names=["patch"], output_names=["prob", "patch_score"], dynamic_axes=None)
m, ok = simplify(onnx.load(onnx_path))
assert ok, "onnxsim klarte ikke å validere den forenklede grafen"
onnx.checker.check_model(m)
onnx.save(m, onnx_path)
ops = sorted({n.op_type for n in m.graph.node})
print(f"ONNX opset {OPSET}, operasjoner: {', '.join(ops)}")

# --- Referanse (torch FP32) og sjekk av ONNX mot torch ---
x_ref = ((np.clip(test_x[:N_REF], lo, hi) - mean) / std).astype(np.float32)
with torch.no_grad():
    outs = [model(torch.from_numpy(x[None])) for x in x_ref]
ref_prob = torch.cat([o[0] for o in outs]).numpy()
ref_patch = torch.cat([o[1] for o in outs]).numpy()
np.save(f"{OUT}/ref_prob.npy", ref_prob)
np.save(f"{OUT}/ref_patch.npy", ref_patch)
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
o_prob, o_patch = zip(*(sess.run(None, {"patch": x[None]}) for x in x_ref))
d_prob = float(np.abs(np.concatenate(o_prob) - ref_prob).max())
d_patch = float(np.abs(np.concatenate(o_patch) - ref_patch).max())
print(f"onnxruntime vs torch, maks avvik: prob {d_prob:.2e}, patch_score {d_patch:.2e}")
assert max(d_prob, d_patch) < 1e-4

meta = {
    "run": RUN, "arch": arch, "depth": depth, "width": width, "params": sum(p.numel() for p in net.parameters()),
    "macs": count_macs(net),
    "onnx_sha256": sha256(onnx_path), "onnx_bytes": os.path.getsize(onnx_path), "opset": OPSET, "ops": ops,
    "input": {"name": "patch", "shape": [1, 13, 128, 128], "dtype": "float32"},
    "outputs": {"prob": [1, 1, 128, 128], "patch_score": [1]},
    "cell_px": CELL,
    "thr_cell": res["thr"], "thr_patch": res["patch_thr"],
    "band_stats": {k: np.asarray(v).ravel().tolist() for k, v in
                   {"clip_lo": lo, "clip_hi": hi, "mean": mean, "std": std}.items()},
    "test": {"n": int(len(test_x)), "fire_patches": int(test_fire.sum()), "scene": SPLITS["test"]},
    "n_ref": N_REF, "ref_check_max_abs": {"prob": d_prob, "patch_score": d_patch},
    "host": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__},
    "metrics_from": f"results/{RUN}.json", "test_metrics_host": res["test"],
}
with open(f"{OUT}/meta.json", "w") as f:
    json.dump(meta, f, indent=1)
print(f"-> {OUT}/  ({meta['params']} parametre, ONNX {meta['onnx_bytes'] / 1e6:.2f} MB, sha256 {meta['onnx_sha256'][:12]})")
