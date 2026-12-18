"""Last ned og les Sen2Fire-datasettet (Xu et al., 2024, arXiv:2403.17884, CC-BY 4.0).

2466 patcher à 512x512 px fra fire studieområder (scener) med aktive skogbranner:
12 Sentinel-2-bånd + Sentinel-5P aerosolindeks, og en piksel-maske for brann
(fra MODIS MOD14A1). Offisiell split: scene 1+2 = train, 3 = val, 4 = test.

Zip-filen (6.35 GB) lastes ned én gang til ~/.cache/sen2fire/, utenfor repoet, og
leses direkte derfra — den pakkes ikke ut (det ville tatt opptil ~17 GB disk).

    from sen2fire_dataset import SPLITS, load_patches
    for name, image, label in load_patches(scenes=[1]): ...
"""

import io
import urllib.request
import zipfile
from functools import cache
from pathlib import Path

import numpy as np

URL = "https://zenodo.org/api/records/10881058/files/Sen2Fire.zip/content"
ZIP = Path.home() / ".cache" / "sen2fire" / "Sen2Fire.zip"
SPLITS = {"train": [1, 2], "val": [3], "test": [4]}


@cache
def dataset_path() -> Path:
    """Sti til zip-filen. Laster ned ved første kall (~6.35 GB)."""
    if not ZIP.exists():
        ZIP.parent.mkdir(parents=True, exist_ok=True)
        print(f"Laster ned Sen2Fire til {ZIP} ...")
        urllib.request.urlretrieve(URL, ZIP.with_suffix(".part"))
        ZIP.with_suffix(".part").rename(ZIP)
    return ZIP


def load_patches(scenes):
    """Gir (navn, bilde, maske) for hver patch i de gitte scenene.

    bilde: (13, 512, 512) float32 — 12 Sentinel-2-bånd (refleksjon, 0–1) + aerosol.
    maske: (512, 512) uint8 — 1 = brann.
    """
    with zipfile.ZipFile(dataset_path()) as zf:
        names = sorted(
            n for n in zf.namelist()
            if n.endswith(".npz") and any(f"scene{s}/" in n for s in scenes)
        )
        for name in names:
            d = np.load(io.BytesIO(zf.read(name)))
            image = np.concatenate(
                [d["image"].astype(np.float32) / 10000, d["aerosol"][None].astype(np.float32)]
            )
            yield Path(name).stem, image, d["label"].astype(np.uint8)
