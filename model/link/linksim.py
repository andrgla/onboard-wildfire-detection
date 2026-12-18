"""Tid fra opptak til levert varsel for én Sentinel-2-lik satellitt i 600 km (--alt-km), for tre arkitekturer (se README.md).

Kjør på Mac-en fra model/link/ (numpy + skyfield, ingen ML, tar et halvt minutt):
    ../../.venv/bin/python linksim.py                    # standard: Sentinel-2A, 60 dager, 5 x 5 brannpunkter
    ../../.venv/bin/python linksim.py --days 6 --grid 1  # rask røyktest
    ../../.venv/bin/python linksim.py --edge-run d4      # behandlingstid fra en bestemt Jetson-kjøring

Banen kommer fra SGP4 (skyfield) med Sentinel-2As TLE, flyttet til --alt-km (standard 600 km, som i oppgaven) med
solsynkron inklinasjon, så den solsynkrone banen og J2 er med. Hastigheten på
D2D-lenken kommer fra Israels lenkebudsjett (israel_rflink.RFLink). X-bånd og EDRS har fast hastighet,
slik Sentinel-2 faktisk sender. Behandlingstiden om bord er målt på Jetson (../edge/results/).

Skriver results/linksim_<stamp>.json (schema 1). model/edge/report.py leser den nyeste.
"""

import argparse
import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np
from skyfield.api import EarthSatellite, load, wgs84
from skyfield.framelib import itrs

from israel_rflink import RFLink, Re, c
from stations import EDRS_LON, KSAT, S2_CORE

HERE = Path(__file__).resolve().parent
EDGE_RESULTS = HERE.parent / "edge" / "results"
OUT = HERE / "results"

# Rådata slik instrumentet lager dem (samme antakelse som model/edge/report.py): de 12 MSI-båndene i opprinnelig
# oppløsning (4 på 10 m, 6 på 20 m, 2 på 60 m), uint16. Aerosol-kanalen i Sen2Fire er et Sentinel-5P-produkt, ikke
# et MSI-bånd, og Sen2Fire har samplet alt opp til 10 m, så 13 x 512 x 512 ville telle for mye.
RAW_SAMPLES_PER_PX = 4 + 6 / 4 + 2 / 36          # prøver per 10 m-piksel
RAW_PATCH_BYTES = int(512 * 512 * RAW_SAMPLES_PER_PX * 2)
SCORE_BYTES = 4
# Patchene overlapper (steg 384 px ved 512 px), så en scene er mindre enn summen av patchene.
# Testscenen (Sen2Fire scene 4) er 21 x 24 patcher = 8192 x 9344 px à 10 m.
SCENE_GRID = (21, 24)


def raw_scene_bytes(n_patches):
    """Rådata for scenen som n_patches dekker (unikt fotavtrykk, ikke summen av overlappende patcher)."""
    rows, cols = SCENE_GRID
    px = (384 * (rows - 1) + 512) * (384 * (cols - 1) + 512)
    return int(px * RAW_SAMPLES_PER_PX * 2 * n_patches / (rows * cols))


# D2D-lenken (lenke 3 i 03_method.typ). ANTAKELSER, ikke målinger: en liten EO-satellitt med en enkel
# S-bånd-antenne mot en håndholdt terminal. Én NB-IoT-NTN-tone (15 kHz). I 600 km gir budsjettet SNR 9.6 dB
# rett over og -0.6 dB ved 10° elevasjon (laveste DVB-S2-MODCOD: -2.85 dB); med én PRB (180 kHz) bare -1.2 dB
# rett over. (I Sentinel-2s egen bane, ~789 km, er tallene 7.3 / -2.2 / -3.5 dB.) Endres her; lagres i JSON-en.
D2D = dict(frequency_hz=2.0e9, bandwidth_hz=15e3, ptx_w=2.0, sat_gain_dbi=6.0, ue_gain_dbi=0.0,
           pointing_loss_db=0.3, noise_figure_db=7.0, noise_temp_k=290.0, eff=0.55, min_elev_deg=10.0)


class Node:
    """Endepunkt i formen RFLink forventer (Israels Satellite/GroundStation): x, y, z, h i meter."""

    def __init__(self, xyz, h, ident=0):
        self.x, self.y, self.z = (float(v) for v in xyz)
        self.h = float(h)
        self.id = self.index = ident


def diameter_for_gain(gain_dbi, f_hz, eff):
    """RFLink regner gevinst fra antennediameter; dette er den omvendte formelen."""
    return (c / f_hz) / math.pi * math.sqrt(10 ** (gain_dbi / 10) / eff)


def d2d_rate_bps(sat_xyz, ue_xyz):
    """Datarate (DVB-S2-tabell) på D2D-lenken med Israels RFLink. 0 betyr under laveste MODCOD."""
    sat = Node(sat_xyz, np.linalg.norm(sat_xyz) - Re)
    ue = Node(ue_xyz, 0.0)
    f, eff = D2D["frequency_hz"], D2D["eff"]
    link = RFLink(sat, ue, f, D2D["bandwidth_hz"], D2D["ptx_w"], diameter_for_gain(D2D["sat_gain_dbi"], f, eff),
                  diameter_for_gain(D2D["ue_gain_dbi"], f, eff), D2D["pointing_loss_db"], D2D["noise_figure_db"],
                  D2D["noise_temp_k"], eff, "GSL", min_elevation_angle=D2D["min_elev_deg"])
    # RFLink regner bare raten når dens egen (sfæriske) rekkeviddetest slår til; sikten avgjøres her med
    # WGS84-elevasjon, så raten regnes eksplisitt.
    return link.get_data_rate(), link.snr


# --------------------------------------------------------------------------------------------- geometri

def propagate(sat, t0, n, step):
    """Satellittens posisjon i ITRS (jordfast, m) og bakkepunkt (rad) for n tidssteg fra t0."""
    ts = load.timescale()
    xyz, lat, lon = np.empty((n, 3)), np.empty(n), np.empty(n)
    chunk = int(86400 / step)
    for i in range(0, n, chunk):
        s = np.arange(i, min(n, i + chunk)) * step
        t = ts.utc(t0.year, t0.month, t0.day, t0.hour, t0.minute, t0.second + s)
        g = sat.at(t)
        xyz[i:i + len(s)] = g.frame_xyz(itrs).m.T
        la, lo = wgs84.latlon_of(g)
        lat[i:i + len(s)], lon[i:i + len(s)] = la.radians, lo.radians
    return xyz, lat, lon


def ground_xyz(lat_deg, lon_deg):
    return np.asarray(wgs84.latlon(lat_deg, lon_deg).itrs_xyz.m)


def elevation(xyz, lat_deg, lon_deg):
    """Elevasjon (grader) og avstand (m) fra et bakkepunkt til satellitten, for alle tidssteg."""
    la, lo = math.radians(lat_deg), math.radians(lon_deg)
    up = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    rho = xyz - ground_xyz(lat_deg, lon_deg)
    rng = np.linalg.norm(rho, axis=1)
    return np.degrees(np.arcsin(rho @ up / rng)), rng


def geo_xyz(lon_deg):
    lo = math.radians(lon_deg)
    return 42164e3 * np.array([math.cos(lo), math.sin(lo), 0.0])


def geo_visible(xyz, lon_deg, margin_m=100e3):
    """Fri sikt satellitt -> GEO-relé: linjestykket må gå minst margin_m over jordoverflaten."""
    d = geo_xyz(lon_deg) - xyz
    u = np.clip(-(xyz * d).sum(1) / (d * d).sum(1), 0, 1)
    return np.linalg.norm(xyz + u[:, None] * d, axis=1) > Re + margin_m


def ground_dist_m(lat, lon, lat0_deg, lon0_deg):
    la0, lo0 = math.radians(lat0_deg), math.radians(lon0_deg)
    a = np.sin((lat - la0) / 2) ** 2 + np.cos(lat) * math.cos(la0) * np.sin((lon - lo0) / 2) ** 2
    return 2 * Re * np.arcsin(np.sqrt(a))


def overpasses(lat, lon, fire, swath_half_m, n_valid):
    """Tidssteg der brannen avbildes: synkende (dag-)passering med brannen innenfor halve sveipet.
    Ett tidspunkt per passering, nærmeste punkt på bakkesporet."""
    dist = ground_dist_m(lat, lon, *fire)
    idx = np.flatnonzero((dist < swath_half_m) & (np.gradient(lat) < 0))
    idx = idx[idx < n_valid]
    if len(idx) == 0:
        return []
    return [int(g[np.argmin(dist[g])]) for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)]


def runs_of(mask):
    """(start, lengde) for sammenhengende True-løp."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return s, e - s


# ------------------------------------------------------------------------------------------- overføring

class ConstLink:
    """Et sett noder (bakkestasjoner og/eller GEO-reléer) med fast rate. cap[k] = byte i tidssteg k."""

    def __init__(self, xyz, step, rate_bps, stations=(), min_elev_deg=5.0, edrs=()):
        self.xyz, self.step, self.rate = xyz, step, rate_bps
        self.st = [(name, ground_xyz(la, lo)) for name, la, lo in stations]
        self.edrs = [(name, geo_xyz(lo)) for name, lo in edrs]
        vis = np.zeros(len(xyz), bool)
        self.vis_st = []
        for name, la, lo in stations:
            v = elevation(xyz, la, lo)[0] >= min_elev_deg
            self.vis_st.append(v)
            vis |= v
        self.vis_geo = [geo_visible(xyz, EDRS_LON[name]) for name, _ in self.edrs]
        for v in self.vis_geo:
            vis |= v
        self.vis = vis
        self.cum = np.cumsum(vis * (rate_bps * step / 8))

    def cap(self, k):
        return self.vis[k] * self.rate * self.step / 8

    def prop_s(self, k):
        """(utbredelsestid, stasjonsnavn) ved slutten av sendingen: nærmeste synlige bakkestasjon, ellers via
        GEO-relé (satellitt -> relé -> bakkestasjon i Europa, ~38 000 km ned)."""
        best, where = math.inf, None
        for (name, p), v in zip(self.st, self.vis_st):
            if v[k]:
                t = np.linalg.norm(self.xyz[k] - p) / c
                if t < best:
                    best, where = t, name
        for (name, p), v in zip(self.edrs, self.vis_geo):
            if v[k]:
                t = (np.linalg.norm(self.xyz[k] - p) + 38000e3) / c
                if t < best:
                    best, where = t, name
        return best, where

    def send(self, t_ready, nbytes):
        """(vent, sendetid, utbredelse) i sekunder for nbytes klare ved t_ready (s), eller None."""
        T = t_ready / self.step
        k = int(T)
        if k >= len(self.vis):
            return None
        b0 = (self.cum[k - 1] if k else 0.0) + self.cap(k) * (T - k)
        nxt = np.flatnonzero(self.vis[k:])
        if len(nxt) == 0:
            return None
        start = T if nxt[0] == 0 else k + nxt[0]
        target = b0 + nbytes
        j = int(np.searchsorted(self.cum, target))
        if j >= len(self.cum):
            return None
        end = j + (target - (self.cum[j - 1] if j else 0.0)) / self.cap(j)
        prop, station = self.prop_s(j)
        return (start - T) * self.step, (end - start) * self.step, prop, None, station


class D2DLink:
    """Satellitt -> brukerterminal ved brannen. Raten regnes med Israels RFLink for hvert synlige steg."""

    def __init__(self, xyz, step, ue):
        self.xyz, self.step = xyz, step
        self.ue = ground_xyz(*ue)
        self.vis = elevation(xyz, *ue)[0] >= D2D["min_elev_deg"]

    def send(self, t_ready, nbytes):
        T = t_ready / self.step
        k0 = int(T)
        left, start, snr_db = nbytes, None, None
        for k in np.flatnonzero(self.vis[k0:]) + k0:
            rate, snr = d2d_rate_bps(self.xyz[k], self.ue)
            if rate <= 0:
                continue
            t_from = max(T, k)
            if start is None:
                start, snr_db = t_from, 10 * math.log10(snr)
            room = (k + 1 - t_from) * self.step * rate / 8
            if room >= left:
                end = t_from + left * 8 / rate / self.step
                prop = np.linalg.norm(self.xyz[k] - self.ue) / c
                return (start - T) * self.step, (end - start) * self.step, prop, snr_db
            left -= room
        return None


# ----------------------------------------------------------------------------------------------- inndata

def edge_processing(pattern, tag="", precision=""):
    """Velg Jetson-kjøringen behandlingstiden tas fra: raskeste e2e-p50 blant protokollkjøringer (✓),
    ellers blant alle schema-2-kjøringer. Behandlingstid for en scene = sum over alle testpatchene.
    `tag` og `precision` (valgfrie) begrenser til én målekampanje (f.eks. arch1) og én presisjon, så gamle kjøringer
    og FP16/FP32 ikke blandes."""
    runs = []
    for f in sorted(EDGE_RESULTS.glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("schema", 1) < 2 or pattern not in r.get("run", "") or (tag and r.get("tag") != tag) \
                or (precision and r.get("precision") != precision):
            continue
        r["_file"] = f.name
        runs.append(r)
    if not runs:
        raise SystemExit("ingen schema-2-kjøringer i {} (kjør bench.sh)".format(EDGE_RESULTS))
    graded = [r for r in runs if r["protocol"]["thesis_grade"]]
    best = min(graded or runs, key=lambda r: r["latency_ms"]["end_to_end"]["p50"])
    return best, sum(best["per_patch_ms"]["end_to_end"]) / 1e3, bool(graded)


def read_tle(path, name):
    lines = [s.rstrip() for s in Path(path).read_text().splitlines() if s.strip()]
    for i, s in enumerate(lines):
        if s.strip() == name:
            return lines[i + 1], lines[i + 2]
    raise SystemExit("fant ikke {} i {}".format(name, path))


def orbit_at_altitude(sat, alt_km):
    """Samme TLE (epoke, RAAN, perigeumargument, middelanomali, eksentrisitet, bstar), men middelbevegelse for en
    sirkulær bane i alt_km og solsynkron inklinasjon (J2-drift av RAAN = 360° per år). Oppgaven antar en generisk
    satellitt i 600 km, ikke Sentinel-2s 786 km; solsynkron bane og døgnrytme beholdes."""
    from sgp4.api import WGS72, Satrec
    m = sat.model
    mu, J2 = 3.986004418e14, 1.08262668e-3
    a = Re + alt_km * 1e3
    n = math.sqrt(mu / a ** 3)                                   # rad/s
    cos_i = -2 * math.pi / (365.2422 * 86400) / (1.5 * J2 * (Re / a) ** 2 * n)
    s = Satrec()
    s.sgp4init(WGS72, "i", m.satnum, m.jdsatepoch + m.jdsatepochF - 2433281.5, m.bstar, m.ndot, m.nddot,
               m.ecco, m.argpo, math.acos(cos_i), m.mo, n * 60, m.nodeo)
    return EarthSatellite.from_satrec(s, load.timescale())


def pct(v, q):
    v = [x for x in v if x is not None]
    return float(np.percentile(v, q)) if v else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sat", default="SENTINEL-2A")
    ap.add_argument("--tle", default="tle/sentinel2_20261110.tle")
    ap.add_argument("--alt-km", type=float, default=600,
                    help="banehøyde (km) for en solsynkron bane avledet av TLE-en; 0 = TLE-ens egen bane (~789 km)")
    ap.add_argument("--start", default="2026-11-10T00:00:00", help="UTC, nær TLE-epoken")
    ap.add_argument("--days", type=float, default=60, help="dager med opptak som samples")
    ap.add_argument("--tail-days", type=float, default=2, help="ekstra dager for å nå levering")
    ap.add_argument("--step", type=float, default=2.0, help="tidssteg (s)")
    # TODO(koordinater): Sen2Fire scene 4 (testsettet) er omtrent (-33.1, 150.2), sentral-øst NSW
    # vest for Sydney. Dette er AVLEST FRA KARTET (Fig. 1 i Xu et al. 2024, ca. ±0.3°), ikke en
    # oppgitt verdi: hverken artikkelen (arXiv 2403.17884), Zenodo-posten (10881058) eller
    # npz-filene inneholder koordinater eller Sentinel-2-tile-ID. Rutenettet (--grid-span 3°)
    # dekker usikkerheten. For eksakt verdi: finn S2-tilen som dekker området og match RGB av
    # scene_4-patcher mot den, eller spør forfatterne. Bytt deretter default og README.
    ap.add_argument("--fire", type=float, nargs=2, default=[-33.1, 150.2], metavar=("LAT", "LON"),
                    help="midtpunkt for brannpunktene (scene 4, ca. avlest fra kart; se TODO over)")
    ap.add_argument("--grid", type=int, default=5, help="grid x grid brannpunkter rundt --fire")
    ap.add_argument("--grid-span", type=float, default=3.0, help="bredde på rutenettet (grader)")
    ap.add_argument("--swath-km", type=float, default=290, help="MSI-sveip")
    ap.add_argument("--xband-mbps", type=float, default=520, help="Sentinel-2 X-bånd (fast rate)")
    ap.add_argument("--xband-min-elev", type=float, default=5)
    ap.add_argument("--edrs-mbps", type=float, default=520, help="ANTAKELSE: nyttedata via EDRS")
    ap.add_argument("--alert-bytes", type=int, default=4096)
    ap.add_argument("--ground-proc-s", type=float, default=0.0,
                    help="bakkebehandling for A (L0->L1C + detektor); 0 = nedre grense")
    ap.add_argument("--backlog-gb", type=float, default=0.0, help="rådata i kø foran scenen i A")
    ap.add_argument("--edge-run", default="", help="filtrer Jetson-kjøringer på navn")
    ap.add_argument("--edge-tag", default="", help="bare Jetson-kjøringer med denne TAG-en (målekampanje)")
    ap.add_argument("--edge-precision", default="", help="bare Jetson-kjøringer med denne presisjonen (fp16/fp32)")
    a = ap.parse_args()
    t_wall = time.time()

    edge, proc_s, edge_graded = edge_processing(a.edge_run, a.edge_tag, a.edge_precision)
    acc = edge["accuracy"]
    l1, l2 = read_tle(HERE / a.tle, a.sat)
    sat = EarthSatellite(l1, l2, a.sat, load.timescale())
    if a.alt_km:
        sat = orbit_at_altitude(sat, a.alt_km)
    t0 = dt.datetime.fromisoformat(a.start)
    n = int((a.days + a.tail_days) * 86400 / a.step)
    n_valid = int(a.days * 86400 / a.step)
    print("propagerer {} i {:.0f} dager ({} steg à {} s) ...".format(a.sat, a.days + a.tail_days, n, a.step))
    xyz, lat, lon = propagate(sat, t0, n, a.step)

    rate = a.xband_mbps * 1e6
    links = {"s2_core": ConstLink(xyz, a.step, rate, S2_CORE, a.xband_min_elev),
             "ksat": ConstLink(xyz, a.step, rate, KSAT, a.xband_min_elev),
             "s2_core_edrs": ConstLink(xyz, a.step, a.edrs_mbps * 1e6, S2_CORE, a.xband_min_elev,
                                       edrs=[(k, v) for k, v in EDRS_LON.items()])}
    raw_bytes = raw_scene_bytes(acc["of"])
    sel_bytes = acc["downlinked"] * RAW_PATCH_BYTES + acc["of"] * SCORE_BYTES
    backlog = a.backlog_gb * 1e9
    scenarios = {
        "A_raw_s2core": dict(desc="Downlink all raw to the S2 core stations, process on the ground", link="s2_core",
                             onboard=False, bytes=raw_bytes + backlog),
        "A_raw_ksat": dict(desc="Downlink all raw to the full KSAT network (best case for downlink-all)",
                           link="ksat", onboard=False, bytes=raw_bytes + backlog),
        "A_raw_edrs": dict(desc="Downlink all raw via S2 core stations or EDRS-A/C relay", link="s2_core_edrs",
                           onboard=False, bytes=raw_bytes + backlog),
        "B_onboard_s2core": dict(desc="Detect on board, send selected patches + scores to the S2 core stations",
                                 link="s2_core", onboard=True, bytes=sel_bytes),
        "B_onboard_ksat": dict(desc="Detect on board, send selected patches + scores to KSAT", link="ksat",
                               onboard=True, bytes=sel_bytes),
        "C_onboard_d2d": dict(desc="Detect on board, send a {}-byte alert direct to a user terminal at the fire "
                                   "(D2D, link budget from Israel's RFLink)".format(a.alert_bytes), link="d2d",
                              onboard=True, bytes=a.alert_bytes),
    }

    span = np.linspace(-a.grid_span / 2, a.grid_span / 2, a.grid) if a.grid > 1 else np.zeros(1)
    fires = [(a.fire[0] + dla, a.fire[1] + dlo) for dla in span for dlo in span]
    samples = {k: [] for k in scenarios}
    for fire in fires:
        d2d = D2DLink(xyz, a.step, fire)
        for i0 in overpasses(lat, lon, fire, a.swath_km * 1e3 / 2, n_valid):
            t_acq = i0 * a.step
            for name, s in scenarios.items():
                p = proc_s if s["onboard"] else 0.0
                ground = 0.0 if s["onboard"] else a.ground_proc_s
                res = (d2d if s["link"] == "d2d" else links[s["link"]]).send(t_acq + p, s["bytes"])
                row = dict(fire_lat=round(fire[0], 3), fire_lon=round(fire[1], 3),
                           t_acq_utc=(t0 + dt.timedelta(seconds=t_acq)).isoformat() + "Z", proc_s=p, ground_s=ground)
                if res is None:
                    row.update(delivered=False, wait_s=None, tx_s=None, prop_s=None, total_s=None)
                else:
                    row.update(delivered=True, wait_s=res[0], tx_s=res[1], prop_s=res[2],
                               total_s=p + res[0] + res[1] + res[2] + ground)
                    if len(res) > 3 and res[3] is not None:
                        row["snr_db"] = res[3]
                    if len(res) > 4:
                        row["station"] = res[4]   # stasjonen som tar imot siste byte
                samples[name].append(row)

    # Kontroller mot kjente tall (02_background.typ): passeringslengde mot T_o*alpha/pi, kontakter per døgn.
    T_o = 2 * math.pi / sat.model.no_kozai * 60
    h = float(np.mean(np.linalg.norm(xyz, axis=1)) - Re)
    eps = math.radians(a.xband_min_elev)
    alpha = math.acos(Re * math.cos(eps) / (Re + h)) - eps
    checks = dict(orbital_period_min=T_o / 60, mean_altitude_km=h / 1e3,
                  analytic_max_pass_min=T_o * alpha / math.pi / 60, stations={})
    for name, la, lo in S2_CORE:
        s, L = runs_of(elevation(xyz, la, lo)[0] >= a.xband_min_elev)
        L = L * a.step / 60
        checks["stations"][name] = dict(passes_per_day=len(L) / (a.days + a.tail_days),
                                        max_pass_min=float(L.max()) if len(L) else 0.0,
                                        median_pass_min=float(np.median(L)) if len(L) else 0.0)
    for k, ln in links.items():
        s, L = runs_of(ln.vis)
        gaps = (s[1:] - (s[:-1] + L[:-1])) * a.step / 60
        checks["{}_contact".format(k)] = dict(fraction_of_time=float(ln.vis.mean()),
                                              median_gap_min=float(np.median(gaps)) if len(gaps) else None,
                                              max_gap_min=float(gaps.max()) if len(gaps) else None)
    c_rows = samples["C_onboard_d2d"]
    checks["C_in_view_at_ready"] = (sum(1 for r in c_rows if r["delivered"] and r["wait_s"] == 0) / len(c_rows)
                                    if c_rows else None)

    summary = {}
    for k, rows in samples.items():
        tot = [r["total_s"] for r in rows]
        summary[k] = dict(n=len(rows), delivered=sum(r["delivered"] for r in rows), total_p50_s=pct(tot, 50),
                          total_p95_s=pct(tot, 95), total_max_s=pct(tot, 100),
                          wait_p50_s=pct([r["wait_s"] for r in rows], 50), tx_p50_s=pct([r["tx_s"] for r in rows], 50))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = dict(
        schema=1, kind="linksim", stamp=stamp,
        params=dict(sat=a.sat, alt_km=a.alt_km, tle=a.tle, tle_lines=[l1, l2], start_utc=a.start, days=a.days, tail_days=a.tail_days,
                    step_s=a.step, fire_center=a.fire, grid=a.grid, grid_span_deg=a.grid_span, swath_km=a.swath_km,
                    xband_mbps=a.xband_mbps, xband_min_elev_deg=a.xband_min_elev, edrs_mbps=a.edrs_mbps,
                    alert_bytes=a.alert_bytes, ground_proc_s=a.ground_proc_s, backlog_gb=a.backlog_gb,
                    raw_patch_bytes=RAW_PATCH_BYTES, raw_samples_per_px=RAW_SAMPLES_PER_PX, score_bytes=SCORE_BYTES, d2d=D2D,
                    stations_s2_core=S2_CORE, stations_ksat=KSAT, edrs_lon=EDRS_LON),
        edge=dict(file=edge["_file"], run=edge["run"], precision=edge["precision"],
                  tag=edge.get("tag"), nvpmodel=edge["protocol"]["nvpmodel"], thesis_grade=edge["protocol"]["thesis_grade"],
                  picked_from_thesis_grade=edge_graded, n_patches=acc["of"], downlinked=acc["downlinked"],
                  recall=acc["recall"], scene_proc_s=proc_s, raw_bytes=raw_bytes, selected_bytes=sel_bytes),
        assumptions=[
            "Raw data is ready for downlink at acquisition (no onboard compression time).",
            "Raw volume: unique scene footprint, 12 MSI bands at native resolution, uint16, no compression.",
            "A: no backlog unless --backlog-gb, and no ground processing unless --ground-proc-s: a lower bound.",
            "A/B: forwarding from the ground station to the user is not modelled.",
            "EDRS: relay always available when in line of sight, no scheduling; optimistic.",
            "B: selected patches are sent first (prioritised over any raw backlog).",
            "D2D parameters are assumptions (see params.d2d), not a real payload.",
            "Fire is imaged on descending (daylight) passes within half the MSI swath.",
            "One TLE propagated for the whole window; along-track error grows over weeks, statistics hold.",
        ],
        scenarios={k: v["desc"] for k, v in scenarios.items()}, checks=checks, summary=summary, samples=samples)
    OUT.mkdir(exist_ok=True)
    path = OUT / "linksim_{}.json".format(stamp)
    path.write_text(json.dumps(out, indent=1))

    print("Jetson: {} ({}, {}), {:.1f} s for {} patcher{}".format(
        edge["_file"], edge["precision"], edge["protocol"]["nvpmodel"], proc_s, acc["of"],
        "" if edge_graded else "  [ingen protokollkjøring (✓) funnet; brukte raskeste kjøring]"))
    print("Kontroll: T_o {:.1f} min, h {:.0f} km, analytisk maks passering {:.1f} min".format(
        checks["orbital_period_min"], checks["mean_altitude_km"], checks["analytic_max_pass_min"]))
    for name, v in checks["stations"].items():
        print("  {:<36} {:.1f} passeringer/døgn, maks {:.1f} min, median {:.1f} min".format(
            name, v["passes_per_day"], v["max_pass_min"], v["median_pass_min"]))
    print("  C: terminalen i sikt når behandlingen er ferdig i {:.0%} av tilfellene".format(
        checks["C_in_view_at_ready"] or 0))
    print("{:<18} {:>4} {:>5} {:>11} {:>11} {:>11}".format("scenario", "n", "lev.", "p50", "p95", "maks"))
    for k, v in summary.items():
        f = lambda x: "–" if x is None else ("{:.1f} s".format(x) if x < 120 else "{:.1f} min".format(x / 60))  # noqa
        print("{:<18} {:>4} {:>5} {:>11} {:>11} {:>11}".format(k, v["n"], v["delivered"], f(v["total_p50_s"]),
                                                             f(v["total_p95_s"]), f(v["total_max_s"])))
    print("-> {} ({:.0f} s)".format(path.relative_to(HERE), time.time() - t_wall))


if __name__ == "__main__":
    main()
