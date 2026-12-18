"""Figur av den tenkte banen i 4.5: bakkesporet til den solsynkrone 600 km-banen fra linksim.py, med de tre
X-bånd-kjernestasjonene og ventetiden for rådata fra opptak til første kontakt ved én typisk passering
(brannens posisjon og D2D-dekningen vises ikke).

Kjøres på Mac-en fra model/link/ (skyfield + matplotlib, ingen ML, noen sekunder):
    ../../.venv/bin/python orbit_fig.py

Leser den nyeste results/linksim_*.json (baneparametre og prøvene til A_raw_s2core) og samme TLE som linksim.py.
Kystlinjer: Natural Earth 1:110m land (fri bruk), lastet ned til ~/.cache/naturalearth/ første gang.
Skriver ../../thesis/thesis_text/images/orbit_track.png.

Farger etter rolle som i result_figs.py: fersken = satellitt, grågrønn = bakke (stasjoner).
"""

import datetime as dt
import glob
import json
import math
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from skyfield.api import EarthSatellite, load  # noqa: E402

from israel_rflink import Re  # noqa: E402
from linksim import elevation, ground_dist_m, orbit_at_altitude, propagate, read_tle  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "../../thesis/thesis_text/images/orbit_track.png"
NE_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson"
NE_FILE = Path.home() / ".cache/naturalearth/ne_110m_land.geojson"

SLATE, PEACH, MAGENTA, TEAL, PINK, PLUM = "#1a2f38", "#f49575", "#a92d7b", "#516e6f", "#d98399", "#55083d"
SKY = "#2fa3b0"                                     # himmel-teal (#6), i stedet for TEAL ved siden av SLATE/MAGENTA
INK, INK2, GRID, SURF = "#1a1a1a", "#52514e", "#e4e3df", "#ffffff"
LAND = "#efeeea"
HALO = [pe.withStroke(linewidth=2.4, foreground=SURF)]

plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "legend.frameon": False, "savefig.dpi": 300, "font.family": "sans-serif"})


def land():
    if not NE_FILE.exists():
        NE_FILE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(NE_URL, NE_FILE)
    polys = []
    for f in json.loads(NE_FILE.read_text())["features"]:
        g = f["geometry"]
        for p in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
            polys.append(np.asarray(p[0]))
    return polys


def central_angle(h_m, elev_deg):
    """Jordsentervinkel fra nadir til kanten av dekningen ved minste elevasjon (sfærisk jord)."""
    e = math.radians(elev_deg)
    return math.acos(Re / (Re + h_m) * math.cos(e)) - e


def segments(lon, lat):
    """Del et bakkespor der det krysser datolinjen, så matplotlib ikke trekker streker over kartet."""
    cut = np.flatnonzero(np.abs(np.diff(lon)) > 180) + 1
    return zip(np.split(lon, cut), np.split(lat, cut))


def zone(ax, lat0, lon0, radius_m, **kw):
    """Fyll området innenfor radius_m fra (lat0, lon0) på et lon/lat-rutenett (tar hånd om poler og datolinje)."""
    lo, la = np.meshgrid(np.linspace(-180, 180, 1441), np.linspace(-90, 90, 721))
    d = ground_dist_m(np.radians(la), np.radians(lo), lat0, lon0)
    ax.contourf(lo, la, (d < radius_m).astype(float), levels=[0.5, 1.5], **kw)
    ax.contour(lo, la, (d < radius_m).astype(float), levels=[0.5], colors=kw.get("colors"), linewidths=0.6,
               alpha=0.9, zorder=kw.get("zorder", 1))


def main():
    f = sorted(glob.glob(str(HERE / "results/linksim_*.json")))[-1]
    j = json.loads(Path(f).read_text())
    p = j["params"]
    h = p["alt_km"] * 1e3

    # Én typisk passering: brannpunktet i midten av rutenettet, ventetid nærmest medianen over alle passeringer
    raw = [s for s in j["samples"]["A_raw_s2core"] if s["delivered"]]
    med = np.median([s["total_s"] for s in raw])
    fc = p["fire_center"]
    mid = [s for s in raw if abs(s["fire_lat"] - fc[0]) < 1e-6 and abs(s["fire_lon"] - fc[1]) < 1e-6] or raw
    s = min(mid, key=lambda s: abs(s["total_s"] - med))
    fire = (s["fire_lat"], s["fire_lon"])
    t_acq = dt.datetime.fromisoformat(s["t_acq_utc"].replace("Z", ""))

    l1, l2 = read_tle(HERE / p["tle"], p["sat"])
    sat = EarthSatellite(l1, l2, p["sat"], load.timescale())
    if p["alt_km"]:
        sat = orbit_at_altitude(sat, p["alt_km"])

    # Ett døgn bakkespor fra opptaket (bakgrunn), 10 s steg
    step = 10.0
    xyz, lat, lon = propagate(sat, t_acq, int(86400 / step), step)
    lat, lon = np.degrees(lat), np.degrees(lon)

    # Første kontakt med en kjernestasjon etter opptaket
    vis = np.zeros(len(xyz), bool)
    first = {}
    for name, la, lo in p["stations_s2_core"]:
        v = elevation(xyz, la, lo)[0] >= p["xband_min_elev_deg"]
        vis |= v
        if v.any():
            first[name] = int(np.argmax(v))
    k_contact = int(np.argmax(vis))
    station = min(first, key=first.get)

    # Lokal soltid ved synkende ekvatorkryssinger (døgnet over): viser at banen er solsynkron
    desc = np.flatnonzero((lat[:-1] > 0) & (lat[1:] <= 0))
    lst = [((t_acq + dt.timedelta(seconds=float(i * step))).hour + (t_acq + dt.timedelta(seconds=float(i * step))).minute
            / 60 + lon[i] / 15) % 24 for i in desc]
    lst_desc = float(np.median(lst))

    fig, ax = plt.subplots(figsize=(7.2, 3.95))
    ax.set_xlim(-180, 180)
    ax.set_ylim(-82, 90)
    ax.set_aspect("equal")
    for poly in land():
        ax.add_patch(Polygon(poly, closed=True, fc=LAND, ec="#cfcec9", lw=0.3, zorder=0))
    ax.set_xticks(range(-180, 181, 60))
    ax.set_yticks(range(-60, 61, 30))
    ax.xaxis.set_major_formatter(lambda v, _: "{:g}°{}".format(abs(v), "E" if v > 0 else ("W" if v < 0 else "")))
    ax.yaxis.set_major_formatter(lambda v, _: "{:g}°{}".format(abs(v), "N" if v > 0 else ("S" if v < 0 else "")))
    ax.tick_params(labelsize=6.5, length=2)
    for sp in ax.spines.values():
        sp.set_color(GRID)

    # Synlighetsområder (X-bånd, 5°) for kjernestasjonene, KSAT som prikker
    r_x = central_angle(h, p["xband_min_elev_deg"]) * Re
    for name, la, lo in p["stations_s2_core"]:
        zone(ax, la, lo, r_x, colors=TEAL, alpha=0.16, zorder=1)
        ax.plot(lo, la, marker="^", ms=4.5, color=TEAL, mec=SURF, mew=0.5, ls="", zorder=6)
    ksat = np.array([[la, lo] for _, la, lo in p["stations_ksat"]])
    ax.plot(ksat[:, 1], ksat[:, 0], marker="o", ms=2.4, mfc=SURF, mec=TEAL, mew=0.6, ls="", zorder=5)

    # Bakgrunn: ett døgn bakkespor
    for x, y in segments(lon, lat):
        ax.plot(x, y, color=INK2, lw=0.35, alpha=0.35, zorder=2)

    # Ventetiden: fra opptak til første kontakt med en kjernestasjon
    wl, wb = lon[:k_contact + 1], lat[:k_contact + 1]
    for x, y in segments(wl, wb):
        ax.plot(x, y, color=PEACH, lw=2.0, solid_capstyle="round", zorder=4)
    # retningspiler langs ventestrekket
    for frac in (0.18, 0.5, 0.82):
        i = int(frac * k_contact)
        if abs(lon[i + 3] - lon[i]) < 180:
            ax.annotate("", (lon[i + 3], lat[i + 3]), (lon[i], lat[i]),
                        arrowprops=dict(arrowstyle="-|>", color=PEACH, lw=0, mutation_scale=9), zorder=4)

    # Opptak og kontakt
    ax.plot(lon[0], lat[0], marker="o", ms=4.5, color=SURF, mec=INK, mew=0.8, ls="", zorder=7)
    ax.plot(lon[k_contact], lat[k_contact], marker="o", ms=4.5, color=PEACH, mec=INK, mew=0.6, ls="", zorder=7)

    wait_min = k_contact * step / 60
    ax.annotate("Acquisition", (lon[0], lat[0]), xytext=(-7, 0), textcoords="offset points", fontsize=6.5,
                color=INK, ha="right", va="center", path_effects=HALO)
    ax.annotate("{}, {:.0f} min"
                .format(station.split(" (")[0].split(",")[0], wait_min),
                (lon[k_contact], lat[k_contact]), xytext=(-8, -6), textcoords="offset points", fontsize=6.5,
                color=INK, ha="right", va="top", path_effects=HALO)

    h_leg = [plt.Line2D([], [], color=INK2, lw=0.6, alpha=0.5, label="Ground track (1 day)"),
             plt.Line2D([], [], color=PEACH, lw=2.0, label="Raw data waiting on board"),
             plt.Line2D([], [], marker="s", ms=6, ls="", color=TEAL, alpha=0.35,
                        label="Core-station view (≥{:.0f}°)".format(p["xband_min_elev_deg"])),
             plt.Line2D([], [], marker="o", ms=3, ls="", mfc=SURF, mec=TEAL, mew=0.6, label="KSAT stations")]
    fig.legend(handles=h_leg, loc="lower center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.5, columnspacing=1.4)
    fig.subplots_adjust(left=0.06, right=0.975, top=0.99, bottom=0.15)
    fig.savefig(OUT)
    plt.close(fig)
    print("skrev {}: opptak {}, kontakt {} etter {:.1f} min (median over alle {:.1f} min), "
          "synkende kryssing {:.2f} t lokal soltid, X-bånd-radius {:.0f} km"
          .format(OUT.resolve(), s["t_acq_utc"], station, wait_min, med / 60, lst_desc, r_x / 1e3))


if __name__ == "__main__":
    main()
