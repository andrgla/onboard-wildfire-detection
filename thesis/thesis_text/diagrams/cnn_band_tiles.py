"""Lager båndbildene til inngangsbunken i cnn_simple.typ fra den ferdige figuren
model/images/bands/bands_scene_1_patch_9_10.png (fra band_viz.py), uten å røre datasettet.

For hver av de 13 inngangskanalene (12 bånd + aerosolindeks): klipp ut panelet, fjern den cyan
brannkonturen (fylles inn fra naboene), farg gråtonene med en farge for bølgelengden, og skjev bildet
til den skrå sideflaten klossene i cnn_simple.typ har (kx, ky må stå likt der). Skriver
../images/cnn_bands/<nn>_<bånd>.png med gjennomsiktig bakgrunn utenfor parallellogrammet.

Lager også de 16 aktiveringskartene i første konvolusjonslag (etter ReLU) til ../images/cnn_feats/<nn>.png,
fra model/images/bands/first_layer_scene_1_patch_9_10.npy (laget av model/server/first_layer_maps.py på GPU-serveren
med den trente cloudscout_best_d4_s0). Fargelagt fra mørk skifer via teal til lys, som konvolusjonsklossene.

Kjøres fra thesis/thesis_text/diagrams/:  ../../../.venv/bin/python cnn_band_tiles.py
"""

from pathlib import Path

import numpy as np
from PIL import Image

SRC = Path(__file__).parents[3] / "model/images/bands/bands_scene_1_patch_9_10.png"
OUT = Path(__file__).parents[1] / "images/cnn_bands"
FEAT_SRC = Path(__file__).parents[3] / "model/images/bands/first_layer_scene_1_patch_9_10.npy"
FEAT_OUT = Path(__file__).parents[1] / "images/cnn_feats"
# Filtrene bakerst til forrest; filter 11 (fanger bare brannfronten) står forrest, så det er det som ses helt
FEAT_ORDER = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 11]
FEAT_RAMP = ["#1A2F38", "#516E6F", "#D3DCDC", "#FFFFFF"]   # temaets skifer -> teal -> lys

# Panelrammer i kildefiguren (piksler, funnet fra de svarte rammelinjene)
ROWS = [(113, 459), (530, 876), (946, 1293)]
COLS = [(20, 366), (476, 822), (932, 1278), (1388, 1734), (1844, 2191)]
INSET = 3

# (bånd, panelrad, panelkolonne, farge). None = behold fargene (aerosolindeksen har allerede et fargekart).
# Synlige bånd får sin egen farge, red edge/NIR plommetoner, B9 skifer, SWIR temaets fersken og brannoransje.
# Rekkefølgen er bakerst til forrest i bunken, så B12 (der brannen lyser) havner forrest.
BANDS = [
    ("aerosol", 2, 2, None),
    ("B1", 0, 0, "#6A4C93"),
    ("B2", 0, 1, "#3F6FD8"),
    ("B3", 0, 2, "#3FA34D"),
    ("B4", 0, 3, "#D7263D"),
    ("B5", 0, 4, "#C2185B"),
    ("B6", 1, 0, "#B0216F"),
    ("B7", 1, 1, "#A92D7B"),
    ("B8", 1, 2, "#8E2A8C"),
    ("B8A", 1, 3, "#7A2E8E"),
    ("B9", 1, 4, "#516E6F"),
    ("B11", 2, 0, "#F49575"),
    ("B12", 2, 1, "#F7A33C"),
]

KX, KY = 0.45, 0.3   # skråflaten i cnn_simple.typ: bredde s*KX, stigning s*KY per kloss med høyde s
PX = 400             # piksler per enhet s
ALPHA = 0.6          # opasitet, så kjernen i cnn_simple.typ ses gjennom bunken


def remove_cyan(rgb):
    """Fyller inn den cyan konturen (lav R, høy G og B) med snittet av naboer som ikke er kontur."""
    r, g, b = (rgb[..., i].astype(float) for i in range(3))
    mask = (g - r > 40) & (b - r > 40)
    mask |= np.roll(mask, 1, 0) | np.roll(mask, -1, 0) | np.roll(mask, 1, 1) | np.roll(mask, -1, 1)
    img = rgb.astype(float)
    while mask.any():
        valid = (~mask).astype(float)
        acc = np.zeros_like(img)
        cnt = np.zeros(mask.shape)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            acc += np.roll(img * valid[..., None], (dy, dx), (0, 1))
            cnt += np.roll(valid, (dy, dx), (0, 1))
        fill = mask & (cnt > 0)
        img[fill] = acc[fill] / cnt[fill, None]
        mask &= ~fill
    return img


def tint(img, hex_color):
    """Gråtone ganger fargen: svart blir svart, det lyseste blir fargen (litt lysere i toppen)."""
    v = (img.mean(2) / 255) ** 0.6                       # gamma < 1 løfter de mørke båndene
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)], float)
    out = v[..., None] * c * 1.3 + np.clip(v - 0.75, 0, None)[..., None] / 0.25 * (255 - c) * 0.4
    return np.clip(out, 0, 255)


def ramp(v, colors):
    """Lineær fargeskala gjennom `colors` for v i [0, 1]."""
    c = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in colors], float)
    x = np.clip(v, 0, 1) * (len(c) - 1)
    i = np.minimum(x.astype(int), len(c) - 2)
    t = (x - i)[..., None]
    return c[i] * (1 - t) + c[i + 1] * t


def skew(img, alpha=ALPHA):
    """Skjever et kvadratisk bilde til parallellogrammet (bredde KX, høyde 1 + KY, stiger mot høyre)."""
    n = img.shape[0]
    wp, sp, kp = KX * PX, PX, KY * PX
    hp = sp + kp
    src = Image.fromarray(img.astype(np.uint8)).convert("RGBA")
    coeffs = (n / wp, 0, 0, n * kp / (wp * sp), n / sp, n - n * hp / sp)
    out = src.transform((round(wp), round(hp)), Image.Transform.AFFINE, coeffs,
                        resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0, 0))
    out.putalpha(out.getchannel("A").point(lambda a: round(a * alpha)))
    return out


def main():
    fig = np.asarray(Image.open(SRC).convert("RGB"))
    OUT.mkdir(parents=True, exist_ok=True)
    for i, (name, row, col, color) in enumerate(BANDS):
        (y0, y1), (x0, x1) = ROWS[row], COLS[col]
        panel = remove_cyan(fig[y0 + INSET:y1 - INSET + 1, x0 + INSET:x1 - INSET + 1])
        if color is not None:
            panel = tint(panel, color)
        skew(panel).save(OUT / f"{i:02d}_{name}.png")
    print(f"skrev {len(BANDS)} bilder til {OUT}")

    # Aktiveringskart: hvert kart skalert til sin egen 99,5-persentil, opake (ingen kjerne skal ses gjennom)
    act = np.load(FEAT_SRC).astype(np.float32)
    FEAT_OUT.mkdir(parents=True, exist_ok=True)
    for i, k in enumerate(FEAT_ORDER):
        a = act[k] / max(np.percentile(act[k], 99.5), 1e-6)
        img = ramp(a ** 0.7, FEAT_RAMP)
        skew(img, alpha=1.0).save(FEAT_OUT / f"{i:02d}.png")
    print(f"skrev {len(FEAT_ORDER)} aktiveringskart til {FEAT_OUT}")

    # Max-pooling 2 x 2 av det forreste kartet (128 -> 64), til poolingklossen
    k = FEAT_ORDER[-1]
    pooled = act[k].reshape(64, 2, 64, 2).max(axis=(1, 3))
    a = pooled / max(np.percentile(act[k], 99.5), 1e-6)
    skew(ramp(a ** 0.7, FEAT_RAMP), alpha=1.0).save(FEAT_OUT / "pool.png")


if __name__ == "__main__":
    main()
