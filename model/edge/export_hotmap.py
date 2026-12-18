"""Hot-pixel-testen (Murphy et al. 2016, første steg) som «modell» for Jetson-målingen, i samme format som export_onnx.py.

Ingen ML og ingen torch: leser scene 3 (val) og 4 (test) rett fra Sen2Fire-zip-en, som hotpixel_eval.py. Kjøres på Mac-en
fra model/edge/:   ../../.venv/bin/python export_hotmap.py

Skriver artifacts/hotmap/:
    test_swir.npy   (504, 3, 512, 512) uint16, B8A/B11/B12 (kanal 8, 10, 11) i rå DN (refleksjon x 10 000) ved 10 m,
                    altså det testen faktisk regner på; ~0.8 GB
    test_fire.npy   brann i patchen (minst én fasit-piksel i 512 px-masken, som preprocess.py)
    ref_patch.npy   patch-score regnet her (float64), til å sjekke tallene på kortet
    meta.json       kind = "hotmap", terskel for patch-avgjørelsen valgt på val (høyest patch-F1, som patch_thr i
                    server/cloudscout.py), CELL = 25 som i export_onnx.py

Patch-scoren er den samme som for CNN-ene (export_onnx.py): andelen varme piksler per 40 m-piksel (4 x 4 blokker)
spiller sannsynlighetens rolle, og scoren er høyeste snitt over faste 25 x 25-celler (~1 km).
"""

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from band_viz import hot_pixels                      # noqa: E402

from sen2fire_dataset import dataset_path            # noqa: E402

OUT = Path("artifacts/hotmap")
BANDS = (8, 10, 11)                                  # B8A, B11, B12
CELL = 25
VAL, TEST = 3, 4


def patch_score(b8a, b11, b12):
    """Samme regning som run_pipeline.py gjør på kortet (refleksjon inn)."""
    share = hot_pixels(b12, b11, b8a).reshape(128, 4, 128, 4).mean(axis=(1, 3))
    n = 128 // CELL
    return float(share[:n * CELL, :n * CELL].reshape(n, CELL, n, CELL).mean(axis=(1, 3)).max())


def best_threshold(y, s):
    """Terskelen med høyest F1 når s >= t gir brann (samme kandidater som sklearn sin precision_recall_curve)."""
    best, thr = -1.0, None
    for t in np.unique(s):
        pred = s >= t
        tp = (pred & y).sum()
        f1 = 2 * tp / max(pred.sum() + y.sum(), 1)
        if f1 > best:
            best, thr = f1, float(t)
    return thr, float(best)


def auroc(y, s):
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                           # snittrang ved like verdier
        m = s == v
        ranks[m] = ranks[m].mean()
    npos = y.sum()
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos)))


def scene(zf, k, out=None):
    names = sorted(n for n in zf.namelist() if n.startswith(f"scene{k}/") and n.endswith(".npz"))
    scores, fire = np.zeros(len(names)), np.zeros(len(names), bool)
    for i, n in enumerate(names):
        d = np.load(io.BytesIO(zf.read(n)))
        dn = d["image"][list(BANDS)]
        if out is not None:
            out[i] = dn.astype(np.uint16)
        b8a, b11, b12 = dn.astype(np.float32) / 10000
        scores[i] = patch_score(b8a, b11, b12)
        fire[i] = d["label"].any()                   # som preprocess.py: brann noe sted i 512 px-masken
    return names, scores, fire


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dataset_path()) as zf:
        _, s_val, y_val = scene(zf, VAL)
        n_test = sum(1 for n in zf.namelist() if n.startswith(f"scene{TEST}/") and n.endswith(".npz"))
        swir = np.lib.format.open_memmap(OUT / "test_swir.npy", mode="w+", dtype=np.uint16,
                                         shape=(n_test, 3, 512, 512))
        names, s_test, y_test = scene(zf, TEST, swir)
        swir.flush()
        del swir
    thr, f1_val = best_threshold(y_val, s_val)
    pred = s_test >= thr
    tp = int((pred & y_test).sum())
    np.save(OUT / "test_fire.npy", y_test.astype(np.uint8))
    np.save(OUT / "ref_patch.npy", s_test)
    meta = {"kind": "hotmap", "run": "hotmap", "bands": ["B8A", "B11", "B12"], "channels": list(BANDS),
            "input": {"shape": [1, 3, 512, 512], "dtype": "uint16", "scale": 1e-4}, "cell": CELL,
            "ratio": 1.4, "min_b12": 0.15, "thr_patch": thr, "n_ref": len(names), "onnx_sha256": None,
            "test_metrics_host": {"patch_auroc": auroc(y_test, s_test), "patch_f1": 2 * tp / max(pred.sum() + y_test.sum(), 1)},
            "val_metrics_host": {"patch_auroc": auroc(y_val, s_val), "patch_f1": f1_val},
            "patches": names}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"val: patch-F1 {f1_val:.3f}, AUROC {meta['val_metrics_host']['patch_auroc']:.3f}, terskel {thr:.4f}")
    print(f"test: patch-F1 {meta['test_metrics_host']['patch_f1']:.3f}, AUROC {meta['test_metrics_host']['patch_auroc']:.3f},"
          f" nedlinket {int(pred.sum())} av {len(pred)}, {int(y_test.sum())} brann-patcher -> {OUT}/")
