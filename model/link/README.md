# Link simulation: acquisition to alert

Answers the thesis question *"What is the end-to-end latency from acquisition to delivered alert,
including the wait for the next ground-station pass?"*. `model/edge/` measures the milliseconds on
the Jetson. This folder simulates the minutes to hours around them.

```
edge/results/*.json (measured Jetson time per patch) ─┐
tle/sentinel2_*.tle (real orbit, SGP4) ───────────────┼─▶ linksim.py ─▶ results/linksim_<stamp>.json
israel_rflink.py (Israel's link budget, D2D rate) ────┘                        │
                                                          edge/report.py ◀─────┘  "Acquisition to alert"
```

Runs on the Mac. It's light numpy/skyfield work with no ML, so the "nothing runs locally" rule in
`../AGENTS.md` doesn't apply:

```bash
cd model/link
../../.venv/bin/python linksim.py                     # ~1 min: Sentinel-2A, 60 days, 5×5 fire points
../../.venv/bin/python linksim.py --days 6 --grid 1   # quick smoke test (may find 0 overpasses)
cd ../edge && ../../.venv/bin/python report.py        # picks up the newest linksim JSON
```

`--help` lists every parameter, and all of them are stored in the JSON next to the samples.

## What is simulated

1. **Orbit:** Sentinel-2A from a CelesTrak TLE (fetched 2026-11-10, in `tle/`), propagated with SGP4
   in 2 s steps. This includes the sun-synchronous orbit and J2.
2. **Acquisition:** the times when the fire is imaged. These are descending (daylight) passes with the
   fire within half the 290 km MSI swath, one sample per pass, for each point in a grid over SE NSW.
   Times are *not* sampled at random, since the satellite can only detect a fire it flies over.
3. **Ready:** for onboard scenarios, ready = acquisition + measured Jetson time for one scene (the sum of
   `per_patch_ms.end_to_end` over the 504 test patches). For raw scenarios, ready = acquisition.
4. **Delivery:** wait for the first contact, then send. Data that doesn't fit in one pass carries over
   to the next. Propagation delay is taken at the end of the transfer.

| Scenario | Link | Rate |
|---|---|---|
| `A_raw_s2core` | X-band to Svalbard, Matera, Maspalomas, ε ≥ 5° | fixed 520 Mbit/s (Sentinel-2 MMFU) |
| `A_raw_ksat` | X-band to the 26 KSAT stations (best case for downlink-all) | fixed 520 Mbit/s |
| `A_raw_edrs` | S2 core stations **or** EDRS-A/C laser relay (line of sight) | fixed, `--edrs-mbps` |
| `B_onboard_*` | as A, sending only the selected patches + one score per patch | fixed 520 Mbit/s |
| `C_onboard_d2d` | S-band direct-to-device to a terminal at the fire, ε ≥ 10° | Israel's `RFLink` + DVB-S2 table, per step |

## Where Israel's code is used, and where it is not

- **Used, unchanged:** `RFLink` and the DVB-S2 spectral-efficiency tables (`israel_rflink.py`), and
  the KSAT station list (`stations.py`). Both come from `SatelliteGroupCNT/BasicSimulator/`; the file
  headers give the md5 of the source files. Positions from SGP4 are passed to `RFLink` through the small
  `Node` adapter in `linksim.py`.
- **Not used:** his `Satellite`/`Constellation` orbit model (a circular orbit without J2). SGP4
  replaces it.
- **Fixed in the wrapper, not in his code:** `GroundtoSatelliteLinks` sets `min_elevation = 25` but
  never passes it on, so the link uses 0°. Here the minimum elevation is passed explicitly. Visibility
  is decided with WGS84 elevation, and the rate with `RFLink.get_data_rate()`.
- **Credit:** still to be agreed with Israel.

## Assumptions to state in the thesis

These are listed in each JSON under `assumptions`. The ones that change conclusions:

- **A is a lower bound.** There is no ground processing (`--ground-proc-s`, 0 by default; near-real-time
  services deliver 1–3 h after acquisition), no backlog of earlier acquisitions (`--backlog-gb`), and no
  forwarding from the ground station to the user. With KSAT, a station in NZ or Australia is often in view
  over NSW already, so the wait is 0.
- **EDRS is optimistic.** The relay is treated as available whenever it is in line of sight, with no
  scheduling.
- **D2D parameters are assumptions** (`D2D` in `linksim.py`): 2 W, 6 dBi on the satellite, 0 dBi
  handheld, 2 GHz, NF 7 dB, **15 kHz** (one NB-IoT NTN tone). With 180 kHz (one PRB) the SNR is −1.2 dB at zenith and −11.4 dB at
  10°, against the lowest DVB-S2 threshold of −2.85 dB, so the link only closes with the satellite almost overhead.
  With 15 kHz it closes over the whole pass, but with only 2.3 dB margin at 10° elevation.
- **Fire location** is approximate: (−33.1°, 150.2°), read off the map in Xu et al. 2024 (Fig. 1), ±0.3°. Neither the paper, the Zenodo record nor the .npz files give coordinates or tile IDs. Replace it once an exact value is found (match scene 4 RGB to a Sentinel-2 tile, or ask the authors).
- **Only one satellite** (Sentinel-2A). Use `--sat SENTINEL-2B` for the other one; together they give
  roughly half the revisit time, which affects how often a fire is seen but not the latency after it is seen.

## Sanity checks (printed and stored under `checks`)

- The orbital period from the TLE should be about 100.6 min.
- The maximum simulated pass over each S2 core station should match the analytic T_o·α/π
  (02_background.typ). On 2026-11-10 it was 12.6 min vs. 12.5–12.6 min.
- `C_in_view_at_ready`: the share of overpasses where the D2D terminal is still in view when processing
  finishes. It is 100 % with ~7 s of processing, as expected, since the satellite is right above the fire.
