"""Viser alle 13 kanalene i én Sen2Fire-patch, og hva kjente båndkombinasjoner og indekser får fram.

Ingen ML; leser én patch rett fra zip-en. Uten patchnavn velges patchen med mest brann i scenen.

Kjør fra model/:  ../.venv/bin/python band_viz.py [scene] [patchnavn] [--thesis]      (standard: scene 4)
Ut: images/bands/bands_<patch>.png (hvert bånd for seg) og images/bands/composites_<patch>.png (kombinasjoner);
med --thesis også en kompakt 2×3-versjon i sidebredde til ../thesis/thesis_text/images/band_composites.png
(figuren i oppgaven er laget med:  band_viz.py 1 scene_1_patch_9_10 --thesis)
"""

import io
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sen2fire_dataset import dataset_path

# Sen2Fire har de 12 L2A-båndene uten B10 (cirrus), alle samplet til 10 m, pluss Sentinel-5P-aerosol.
BANDS = [  # (navn, senterbølgelengde nm, opprinnelig oppløsning m, beskrivelse)
    ("B1", 443, 60, "coastal aerosol"), ("B2", 490, 10, "blue"), ("B3", 560, 10, "green"),
    ("B4", 665, 10, "red"), ("B5", 705, 20, "red edge 1"), ("B6", 740, 20, "red edge 2"),
    ("B7", 783, 20, "red edge 3"), ("B8", 842, 10, "NIR"), ("B8A", 865, 20, "narrow NIR"),
    ("B9", 945, 60, "water vapour"), ("B11", 1610, 20, "SWIR 1"), ("B12", 2190, 20, "SWIR 2"),
]
IDX = {name: i for i, (name, *_) in enumerate(BANDS)}
# Oppgaven nummererer kanalene 1–13 fortløpende (tab:sen2fire_bands), så B8A heter B9, B9 heter B10 og aerosol B13.
# Brukes bare i figurene til oppgaven; koden ellers bruker Sentinel-2-navnene.
THESIS_NAME = {"B8A": "B9", "B9": "B10"}
T = lambda n: THESIS_NAME.get(n, n)

COMPOSITES = [  # (tittel, (R, G, B), hva man ser)
    ("True colour", ("B4", "B3", "B2"), "as the eye sees it; smoke is opaque"),
    ("Colour infrared", ("B8", "B4", "B3"), "live vegetation bright red"),
    ("SWIR fire", ("B12", "B11", "B8A"), "flames glow, smoke is transparent"),
    ("Short-wave IR", ("B12", "B8A", "B4"), "vegetation green, flames and burn scars red"),
]


def hot_pixels(b12, b11, b8a):
    """Enkel aktiv-brann-test for Sentinel-2 (Murphy et al. 2016): SWIR 2 mye lysere enn SWIR 1 og NIR."""
    return (b12 / (b11 + 1e-6) >= 1.4) & (b12 / (b8a + 1e-6) >= 1.4) & (b12 >= 0.15)


def pick_patch(zf, scene):
    """Patchen med flest synlige brannpiksler; MODIS-fasiten (1 km) er for grov til å velge etter."""
    names = sorted(n for n in zf.namelist() if n.startswith(f"scene{scene}/") and n.endswith(".npz"))
    hot = []
    for n in names:
        im = np.load(io.BytesIO(zf.read(n)))["image"][[11, 10, 8]].astype(np.float32) / 10000
        hot.append(hot_pixels(*im).sum())
    return names[int(np.argmax(hot))]


def stretch(x, lo=1, hi=99):
    a, b = np.percentile(x, [lo, hi], axis=(0, 1))
    return np.clip((x - a) / (b - a + 1e-6), 0, 1)


def ratio(a, b):
    return (a - b) / (a + b + 1e-6)


def outline(ax, label):
    ax.contour(label.astype(float), [0.5], colors="#00e5ff", linewidths=0.9)


WIDTH_NM = [21, 66, 36, 31, 15, 15, 20, 106, 21, 20, 91, 175]   # S2A-båndbredde (ESA), samme rekkefølge som BANDS


def surface_classes(b):
    """Grove, terskelbaserte overflateklasser for signaturplottet; ikke fasit, bare for å vise formen."""
    hot = hot_pixels(b["B12"], b["B11"], b["B8A"])
    smoke = ~hot & (b["B2"] > 0.10)
    nbr = ratio(b["B8A"], b["B12"])
    rest = ~hot & ~smoke
    return {
        "Active fire (hot-pixel test)": (hot, "#d62728"),
        "Smoke": (smoke, "#7f7f7f"),
        "Burnt ground": (rest & (nbr < -0.05), "#8c564b"),
        "Live vegetation": (rest & (nbr > 0.35), "#2ca02c"),
    }


def signature_figure(b, path):
    wl = np.array([w for _, w, _, _ in BANDS])
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    for (n, w, _, _), bw in zip(BANDS, WIDTH_NM):
        ax.axvspan(w - bw / 2, w + bw / 2, color="#000", alpha=0.07, lw=0)
        ax.text(w, 1.0, T(n), transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=5.5,
                rotation=90 if n in ("B5", "B6", "B7", "B8", "B8A", "B9") else 0)
    for name, (m, c) in surface_classes(b).items():
        print(f"  {name}: {m.sum()} px ({m.mean():.1%})")
        v = np.stack([b[n][m] for n, *_ in BANDS])
        q1, med, q3 = np.percentile(v, [25, 50, 75], axis=1)
        ax.fill_between(wl, q1, q3, color=c, alpha=0.18, lw=0)
        ax.plot(wl, med, "o-", c=c, ms=2.5, lw=1.2, label=name)
    ax.set_xlim(400, 2320); ax.set_ylim(0, None)
    ax.set_xlabel("Wavelength (nm)", fontsize=8); ax.set_ylabel("Reflectance", fontsize=8)
    ax.tick_params(labelsize=7); ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    top = ax.secondary_xaxis(-0.22, functions=(lambda x: 299792.458 / np.maximum(x, 1),
                                               lambda f: 299792.458 / np.maximum(f, 1e-3)))
    top.set_xticks([600, 400, 300, 200, 150]); top.tick_params(labelsize=7)
    top.set_xlabel("Frequency (THz)", fontsize=8)
    plt.tight_layout(pad=0.4); fig.savefig(path, dpi=300); plt.close(fig)
    print(f"-> {path}")


def bands_thesis_figure(b, aerosol, label, path):
    """Alle kanalene som 4×4-rutenett, laget for å stå ved siden av båndtabellen (~9 cm bredt)."""
    fig, axes = plt.subplots(4, 4, figsize=(3.6, 3.9))
    panels = [(f"{T(n)}  {wl} nm", stretch(b[n][..., None])[..., 0], "gray") for n, wl, _, _ in BANDS]
    panels += [("B13 aerosol index", stretch(aerosol[..., None])[..., 0], "magma"), ("Label (MODIS)", label, "Reds")]
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, x, cmap) in zip(axes.flat, panels):
        ax.imshow(x, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title, fontsize=6, pad=2)
    plt.tight_layout(pad=0.2, h_pad=0.4, w_pad=0.2); fig.savefig(path, dpi=300); plt.close(fig)
    print(f"-> {path}")


def thesis_figure(b, label, path):
    """Seks paneler i sidebredde (~16 cm), skrift i 8 pt etter skalering."""
    rgb = lambda *ns: stretch(np.stack([b[n] for n in ns], -1)) ** 0.8
    hot = hot_pixels(b["B12"], b["B11"], b["B8A"])
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.6))
    panels = [
        ("(a) True colour (B4/B3/B2)", rgb("B4", "B3", "B2"), {}),
        ("(b) Colour infrared (B8/B4/B3)", rgb("B8", "B4", "B3"), {}),
        ("(c) SWIR (B12/B11/B9)", rgb("B12", "B11", "B8A"), {}),
        ("(d) NBR", ratio(b["B8A"], b["B12"]), dict(cmap="RdYlGn", vmin=-0.5, vmax=0.6)),
        ("(e) (B12−B11)/(B12+B11)", ratio(b["B12"], b["B11"]), dict(cmap="inferno", vmin=-0.4, vmax=0.4)),
        ("(f) Hot pixels and label", rgb("B4", "B3", "B2"), {}),
    ]
    for ax, (title, x, kw) in zip(axes.flat, panels):
        im = ax.imshow(x, **kw)
        if kw:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)
        ax.set_title(title, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    axes[1, 2].imshow(np.ma.masked_where(~hot, hot), cmap="autumn", interpolation="nearest")
    outline(axes[1, 2], label)
    plt.tight_layout(pad=0.4); fig.savefig(path, dpi=300); plt.close(fig)
    print(f"-> {path} (Murphy-test: {hot.sum()} px)")


if __name__ == "__main__":
    thesis = "--thesis" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--thesis"]
    scene = int(args[0]) if args else 4
    with zipfile.ZipFile(dataset_path()) as zf:
        name = (f"scene{scene}/{args[1]}.npz" if len(args) > 1 else pick_patch(zf, scene))
        d = np.load(io.BytesIO(zf.read(name)))
    img = d["image"].astype(np.float32) / 10000            # (12, 512, 512) refleksjon
    aerosol, label = d["aerosol"].astype(np.float32), d["label"].astype(np.uint8)
    stem = Path(name).stem
    print(f"{name}: brann {label.mean():.2%} av pikslene")
    b = {n: img[i] for n, i in IDX.items()}

    # 1) hvert bånd for seg, i bølgelengderekkefølge, med felles kontur av fasiten
    fig, axes = plt.subplots(3, 5, figsize=(17, 10.6))
    for ax, (n, wl, res, desc) in zip(axes.flat, BANDS):
        ax.imshow(stretch(b[n][..., None])[..., 0], cmap="gray")
        outline(ax, label)
        ax.set_title(f"{n}  {wl} nm  ({res} m)\n{desc}", fontsize=10)
    ax = axes.flat[12]
    ax.imshow(stretch(aerosol[..., None])[..., 0], cmap="magma")
    outline(ax, label)
    ax.set_title("Aerosol index\n(Sentinel-5P, ~5 km)", fontsize=10)
    ax = axes.flat[13]
    ax.imshow(label, cmap="Reds", vmin=0, vmax=1)
    ax.set_title("Label\n(MODIS active fire)", fontsize=10)
    ax = axes.flat[14]
    wl = [w for _, w, _, _ in BANDS]
    ax.axis("on")
    for m, c, lab in [(label == 1, "#d62728", "fire pixels"), (label == 0, "#1f77b4", "other pixels")]:
        if m.any():
            ax.plot(wl, [b[n][m].mean() for n, *_ in BANDS], "o-", c=c, ms=3, label=lab)
    ax.set(xlabel="wavelength (nm)", ylabel="mean reflectance", title="Spectrum")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    for a in axes.flat[:14]:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"Sen2Fire {stem} (scene {scene}): every input channel, 5.12 × 5.12 km; "
                 f"cyan = fire label", fontsize=13)
    plt.tight_layout(); fig.savefig(f"images/bands/bands_{stem}.png", dpi=130); plt.close(fig)

    # 2) kombinasjoner og indekser
    fig, axes = plt.subplots(2, 4, figsize=(18, 9.6))
    for ax, (title, rgb, what) in zip(axes[0], COMPOSITES):
        ax.imshow(stretch(np.stack([b[n] for n in rgb], -1)) ** 0.8)
        ax.set_title(f"{title}  ({'/'.join(rgb)})\n{what}", fontsize=10)
    panels = [
        ("NDVI  (B8−B4)/(B8+B4)", ratio(b["B8"], b["B4"]), "RdYlGn", (-0.2, 0.8), "green = live vegetation"),
        ("NBR  (B8A−B12)/(B8A+B12)", ratio(b["B8A"], b["B12"]), "RdYlGn", (-0.5, 0.6), "red = burning / burnt"),
        ("SWIR ratio  (B12−B11)/(B12+B11)", ratio(b["B12"], b["B11"]), "inferno", (-0.4, 0.4),
         "bright = hotter than background"),
    ]
    for ax, (title, x, cmap, lim, what) in zip(axes[1], panels):
        im = ax.imshow(x, cmap=cmap, vmin=lim[0], vmax=lim[1])
        outline(ax, label)
        ax.set_title(f"{title}\n{what}", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax = axes[1, 3]
    hot = hot_pixels(b["B12"], b["B11"], b["B8A"])
    ax.imshow(stretch(np.stack([b[n] for n in ("B4", "B3", "B2")], -1)) ** 0.8)
    ax.imshow(np.ma.masked_where(~hot, hot), cmap="autumn", interpolation="nearest")
    outline(ax, label)
    ax.set_title(f"Hot-pixel test (Murphy et al. 2016): {hot.sum()} px\n"
                 f"red = B12/B11, B12/B8A ≥ 1.4; cyan = MODIS label", fontsize=10)
    for a in axes.flat:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"Sen2Fire {stem} (scene {scene}): band combinations and indices", fontsize=13)
    plt.tight_layout(); fig.savefig(f"images/bands/composites_{stem}.png", dpi=130); plt.close(fig)
    print(f"-> images/bands/bands_{stem}.png, images/bands/composites_{stem}.png")
    if thesis:
        thesis_figure(b, label, "../thesis/thesis_text/images/band_composites.png")
        signature_figure(b, "../thesis/thesis_text/images/spectral_signatures.png")
        bands_thesis_figure(b, aerosol, label, "../thesis/thesis_text/images/bands_scene1.png")
