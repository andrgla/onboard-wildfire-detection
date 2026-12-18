"""Nedlinkskø oppå linksim.py: rå scene bak en FIFO-kø i masseminnet, sveipet over bildeandelen per bane (Mac, ~1 min).

Flyttet hit fra nedlink-sesjonens scratchpad 2026-12-17 (TODO.md A1/A2). Gjenbruker bane, stasjoner og ConstLink fra
linksim.py uendret. Antakelser (TODO.md V1–V5, valgt 2026-12-16/17): satellitten avbilder en andel d av omløpstiden,
jevnt fordelt over de synkende passene, ukomprimert (12 bånd, RAW_SAMPLES_PER_PX, uint16, som raw_scene_bytes), med
rådatarate = sveip × bakkefart × byte/m². Køen er en væskekø (Lindley): q += generert − kapasitet, q ≥ 0. En scene
tatt ved t_acq venter til kapasiteten etter t_acq har tømt q(t_acq) + scenen (FIFO). «Prioritert» (b_prio) = dagens
linksim (scenen først). CNN-ene: nyeste linksim-fil per modell i results/ (ikke HOTMAP).
Kjør fra model/link/:  ../../.venv/bin/python queue_data.py   ->  results/queue/queue_data.json
Figurer: queue_figs.py.
"""
import glob
import json
import math
import sys
import datetime as dt
from pathlib import Path

import numpy as np

LINK = Path(__file__).resolve().parent
sys.path.insert(0, str(LINK))
import linksim as L  # noqa: E402
from skyfield.api import EarthSatellite, load  # noqa: E402

STEP, DAYS, TAIL = 2.0, 60, 12
OUT = LINK / "results/queue/queue_data.json"

cnn = {}
for f in sorted(glob.glob(str(LINK / "results/linksim_202612*.json"))):   # nyeste fil per modell vinner
    d = json.load(open(f))
    e = d["edge"]
    if not e["run"].startswith("hotmap"):
        cnn[e["run"]] = dict(proc_s=e["scene_proc_s"], sel_bytes=e["selected_bytes"],
                             d2d_p50=d["summary"]["C_onboard_d2d"]["total_p50_s"])

l1, l2 = L.read_tle(LINK / "tle/sentinel2_20261110.tle", "SENTINEL-2A")
sat = L.orbit_at_altitude(EarthSatellite(l1, l2, "S2A", load.timescale()), 600)
t0 = dt.datetime.fromisoformat("2026-11-10T00:00:00")
n, n_valid = int((DAYS + TAIL) * 86400 / STEP), int(DAYS * 86400 / STEP)
xyz, lat, lon = L.propagate(sat, t0, n, STEP)
rate = 520e6
links = {"core": L.ConstLink(xyz, STEP, rate, L.S2_CORE, 5.0), "ksat": L.ConstLink(xyz, STEP, rate, L.KSAT, 5.0)}
raw_bytes = L.raw_scene_bytes(504)
T_o = 2 * math.pi / sat.model.no_kozai * 60
R_img = 290e3 * (2 * math.pi * L.Re / T_o) * L.RAW_SAMPLES_PER_PX * 2 / 100.0
desc = np.gradient(lat) < 0
cap_orbit = {k: float(ln.vis.mean() * T_o * rate / 8) for k, ln in links.items()}
limit = {k: c / (R_img * T_o) for k, c in cap_orbit.items()}

span = np.linspace(-1.5, 1.5, 5)
acq = [i for f in [(-33.1 + a, 150.2 + b) for a in span for b in span] for i in L.overpasses(lat, lon, f, 145e3, n_valid)]
win = {k: L.runs_of(ln.vis) for k, ln in links.items()}


def queue(k, d):
    """Lindley-rekursjon, vektorisert: q_k = S_k - min(0, min_{j<=k} S_j)."""
    g = np.where(desc, R_img * d / desc.mean() * STEP, 0.0)
    S = np.cumsum(g - links[k].vis * rate * STEP / 8)
    return S - np.minimum(0.0, np.minimum.accumulate(S))


def n_passes(k, t_from, t_end):
    s, ln = win[k]
    return int(np.sum((s <= t_end / STEP) & (s + ln > t_from / STEP)))


grid = {"core": np.round(np.arange(0, 0.0371, 0.0025), 4), "ksat": np.round(np.arange(0, 0.166, 0.01), 4)}
out = dict(R_img=R_img, T_o=T_o, cap_orbit=cap_orbit, limit=limit, raw_bytes=raw_bytes, n_acq=len(acq),
           cnn=cnn, sweep={})
for k, ln in links.items():
    out["sweep"][k] = []
    for d in grid[k]:
        q = queue(k, d) if d > 0 else np.zeros(n)
        raw, passes, qa = [], [], []
        for i0 in acq:
            r = ln.send(i0 * STEP, q[i0] + raw_bytes)
            tot = r[0] + r[1] + r[2]
            raw.append(tot)
            passes.append(n_passes(k, i0 * STEP, i0 * STEP + tot))
            qa.append(q[i0])
        bf = {}
        for run, c in cnn.items():
            tt = []
            for i0 in acq:
                t = i0 * STEP + c["proc_s"]
                r = ln.send(t, q[int(t / STEP)] + c["sel_bytes"])
                tt.append(c["proc_s"] + r[0] + r[1] + r[2])
            bf[run] = tt
        bp = {run: [c["proc_s"] + sum(ln.send(i0 * STEP + c["proc_s"], c["sel_bytes"])) for i0 in acq]
              for run, c in cnn.items()}
        out["sweep"][k].append(dict(d=float(d), raw=raw, passes=passes, q_acq=qa, b_fifo=bf, b_prio=bp))
        print(k, d, "rå p50 {:.1f} min".format(np.median(raw) / 60))

# Tidsserie for figuren som viser mekanismen: kjernestasjoner, én bestemt brann-overflyvning
i_ex = acq[len(acq) // 2]
lo_, hi_ = i_ex - int(1.0 * T_o / STEP), i_ex + int(3.2 * T_o / STEP)
ts = dict(t_min=((np.arange(lo_, hi_) - i_ex) * STEP / 60).tolist()[::5], vis=links["core"].vis[lo_:hi_][::5].tolist(),
          img=desc[lo_:hi_][::5].tolist())
for d in (0.02, 0.025):
    q = queue("core", d)
    r = links["core"].send(i_ex * STEP, q[i_ex] + raw_bytes)
    ts["q_{}".format(d)] = (q[lo_:hi_][::5] / 1e9).tolist()
    ts["deliv_{}".format(d)] = (r[0] + r[1]) / 60
    ts["qacq_{}".format(d)] = q[i_ex] / 1e9
out["timeseries"] = ts
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out))
print("->", OUT, len(cnn), "CNN-er, grenser", limit)
