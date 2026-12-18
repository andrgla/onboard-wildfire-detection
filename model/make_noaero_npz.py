"""Ablasjon uten aerosol: kopierer data/preprocessed.npz til data/preprocessed_noaero.npz med bare de 12 Sentinel-2-båndene.

Kanal 12 (den siste) er Sentinel-5P-aerosolindeksen (se sen2fire_dataset.py); en satellitt med bare ett multispektralt
instrument har den ikke. Standardiseringen er per bånd, så de 12 andre kanalene trenger ingen ny beregning.
Alle andre nøkler kopieres uendret. Kjør fra model/ (på serveren, der npz-filen ligger).
"""
import numpy as np

src = np.load("data/preprocessed.npz")
out = {}
for k in src.files:
    v = src[k]
    if k in ("train", "val", "test"):
        assert v.ndim == 4 and v.shape[1:] == (13, 128, 128), (k, v.shape)
        new = np.ascontiguousarray(v[:, :12])
        assert new.shape == (v.shape[0], 12, 128, 128) and np.array_equal(new, v[:, :12]) and new.dtype == v.dtype
        out[k] = new
    else:
        out[k] = v
    print(f"{k}: {v.shape} -> {out[k].shape}", flush=True)
np.savez("data/preprocessed_noaero.npz", **out)

chk = np.load("data/preprocessed_noaero.npz")
assert sorted(chk.files) == sorted(src.files)
for k in src.files:
    a, b = src[k], chk[k]
    assert np.array_equal(a[:, :12] if k in ("train", "val", "test") else a, b), k
print("-> data/preprocessed_noaero.npz (sjekket mot originalen)")
