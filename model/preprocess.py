"""Forbehandling av Sen2Fire før JEPA-trening.

Steg: les patcher per split -> nedskaler 512 -> 128 px (snitt over 4x4-blokker)
-> brann-etikett per patch + nedskalert brannmaske -> klipp ekstremverdier +
standardiser per bånd (statistikk kun fra train) -> lagre til .npz.

Kjør fra model/:  ../.venv/bin/python preprocess.py
Bruk etterpå:     d = np.load("data/preprocessed.npz"); d["train"], d["train_fire"], d["train_mask"],
                  d["train_scene"], ...
"""

import numpy as np

from sen2fire_dataset import SPLITS, load_patches

POOL = 4  # 512 -> 128 px (40 m piksler); holder datasettet på ~2 GB så det får plass i minnet
# Øvre grense er 99.99 og ikke 99: brannpiksler ligger i den lyse halen av B12, og en
# strammere klipping fjerner nettopp det signalet.
CLIP = [1, 99.99]
OUT = "data/preprocessed.npz"


def downsample(image):
    c, h, w = image.shape
    return image.reshape(c, h // POOL, POOL, w // POOL, POOL).mean(axis=(2, 4))


def downsample_mask(mask):
    # En 4x4-blokk regnes som brann når minst halvparten av pikslene brenner.
    h, w = mask.shape
    return (mask.reshape(h // POOL, POOL, w // POOL, POOL).mean(axis=(1, 3)) >= 0.5).astype(np.uint8)


def load_split(scenes):
    images, fire, masks, scene = [], [], [], []
    for name, image, mask in load_patches(scenes):
        images.append(downsample(image))
        fire.append(mask.any())  # patch-etikett: finnes det brann noe sted i patchen?
        masks.append(downsample_mask(mask))
        scene.append(int(name.split("_")[1]))  # "scene_1_patch_1_1" -> 1
    return (np.nan_to_num(np.stack(images)), np.array(fire, dtype=np.uint8), np.stack(masks),
            np.array(scene, dtype=np.uint8))


def band_stats(train):
    # Persentiler på et utvalg patcher, middel/std etter klipping. Form (1, C, 1, 1).
    sample = train[::5].transpose(1, 0, 2, 3).reshape(train.shape[1], -1)
    lo, hi = np.percentile(sample, CLIP, axis=1)
    lo, hi = lo[None, :, None, None], hi[None, :, None, None]
    clipped = np.clip(train, lo, hi)
    return lo, hi, clipped.mean(axis=(0, 2, 3), keepdims=True), clipped.std(axis=(0, 2, 3), keepdims=True) + 1e-6


if __name__ == "__main__":
    data = {}
    for split, scenes in SPLITS.items():
        data[split], data[f"{split}_fire"], data[f"{split}_mask"], data[f"{split}_scene"] = load_split(scenes)
        print(f"{split:5s} {data[split].shape}  {data[f'{split}_fire'].mean():.0%} av patchene har brann")

    lo, hi, mean, std = band_stats(data["train"])
    for split in SPLITS:
        x = data[split]
        np.clip(x, lo, hi, out=x)
        x -= mean
        x /= std

    np.savez(OUT, **data)
    print(f"-> {OUT}")
