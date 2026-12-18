# Jetson results: format, protocol and report

How a measurement on the Jetson Nano becomes a number in the thesis. Board rules (what the
Nano can and cannot do) are in the edge `AGENTS.md`; access is in
`agentic/Skills/gpu-accessing/SKILL.md`.

```
aulus:  export_onnx.py ──▶ artifacts/<RUN>/         (model.onnx, meta.json, test data, references)
Mac:    ./bench.sh      ──▶ Jetson: build_engine.sh + run_pipeline.py
                        ◀── results/*.json + trtexec logs          (the raw library; never edited)
Mac:    report.py       ──▶ reports/report.md + reports/*.png       (derived; regenerate any time)
```

## Running a measurement

From `model/edge/` on the Mac, with `ssh jetson` working:

```bash
TAG=r1 ./bench.sh                      # fp16 + fp32 in the current power mode
../../.venv/bin/python report.py       # rebuild reports/ from everything in results/
```

`bench.sh` syncs the artifacts and scripts, builds missing engines, sets the board clock from
the Mac (if allowed), runs both precisions, and pulls `results/` back. It never changes power
mode or clocks; that is a deliberate per-campaign step.

### A thesis-grade campaign

One-time, by the user (asks for the Nano password, which the agent never sees):

```bash
ssh -t jetson 'sudo bash ~/edge/setup_bench_sudo.sh && sudo reboot'
```

This allows exactly `jetson_clocks`, `nvpmodel`, `tegrastats` and `date` without a password and
turns the desktop off. Then, per power mode (MAXN = 10 W is mode 0, 5 W is mode 1):

```bash
ssh jetson 'sudo -n nvpmodel -m 0' && ssh jetson 'sudo reboot'     # mode change needs a reboot
# wait ~1 min, then for each repeat r1, r2, r3 (reboot between repeats):
ssh jetson 'sudo -n jetson_clocks'                                 # does not survive reboot
TAG=r1 ./bench.sh
```

`report.py` only marks a run ✓ when the run itself recorded locked clocks, no desktop, no swap
in use, and a sane board clock. A missing fan is listed as an issue too; either fit one or
state in the text that runs may be thermally throttled.

## Result file (`results/<run>_<precision>_<mode>_<tag>_<stamp>.json`, schema 2)

| Key | Meaning |
|---|---|
| `schema`, `run`, `precision`, `tag`, `stamp` | identity; `stamp` comes from the Mac (the board clock may be wrong) |
| `onnx_sha256`, `engine_bytes`, `engine_load_s` | which model, engine size, deserialisation time (an honest overhead) |
| `memory_mb` | process RSS before loading the engine and after the run |
| `latency_ms.<stage>` | p50/p95/p99/max/mean/std over all patches; stages `io`, `preprocess`, `infer`, `score`, `end_to_end` |
| `per_patch_ms.<stage>` | the raw time per patch in run order, so any statistic or plot can be redone later |
| `per_patch_score` | patch score per test patch (same order as `test_fire.npy`) |
| `accuracy` | patch AUROC on the board vs. host, threshold from val, downlink count, tp/fp/fn/tn, recall, precision |
| `numerics_vs_torch_fp32` | max abs difference vs. the torch FP32 reference on the first `n` patches |
| `power` | `measured`; if true: idle and load mean mW per rail (`POM_5V_IN/GPU/CPU`), patches/s, and `energy_per_patch_j` (`board`, `board_minus_idle`, `gpu_rail`). If false: `reason` |
| `protocol` | what the run observed: `nvpmodel`, GPU/CPU min/max/cur clocks, `clocks_locked`, `headless`, `swap_used_mb`, `fan_pwm`, `board_clock_ok`, `issues`, `thesis_grade` |
| `temps_c` | every thermal zone at start and end (°C) |
| `env` | L4T, TensorRT, Python and numpy versions |

Files without `schema` (the first runs, 2026-11-08) have only summary latencies; `report.py`
lists and skips them.

### Definitions

- **Latency phase:** 50 warm-up calls, then each of the 504 test patches once, batch 1, in
  order. `infer` includes host→GPU and GPU→host copies; the GPU-only time is in the trtexec
  log (`GPU Compute Time`) and in the report's "GPU-tid" column.
- **Power phase:** separate from the latency phase. `--idle-seconds` (10 s) of idle, then
  `--power-seconds` (30 s) of the full pipeline cycling over the test patches, with `tegrastats`
  every 100 ms. Energy per patch = mean power × duration / patches. `POM_5V_IN` is the whole
  carrier board (USB, fan, modem HAT if powered), so it is an upper bound for a flight module;
  `board_minus_idle` is the fairer number against a downlink energy budget.
- **Downlink (report only, arithmetic):** a raw Sen2Fire patch is taken as 13 × 512 × 512 ×
  uint16 = 6.8 MB; onboard selection sends the chosen patches raw plus a 4-byte score for every
  patch. Change `RAW_PATCH_BYTES` in `report.py` if the thesis uses another raw format.
- **Acquisition to alert (simulated):** if `../link/results/linksim_*.json` exists, the report adds a
  section from the newest one: wait for contact, transmission and propagation from an SGP4 orbit
  simulation, plus the onboard time measured here. Format, scenarios and assumptions are in
  `model/link/README.md`.

## Report (`reports/`)

| Figure | Question it answers |
|---|---|
| `latency_breakdown.png` | Where does the time go? Median per stage, stacked, with p99 end-to-end |
| `latency_cdf.png` | How bad is the tail? Cumulative distribution of end-to-end latency |
| `latency_trace.png` | Is the run stable? Latency per patch in order (throttling, clock ramp, jitter) |
| `downlink.png` | How much data does onboard selection save, and at what recall? |
| `energy.png` | Energy per patch, whole board and above idle (only when power was measured) |
| `alert_cdf.png` | How long from acquisition until data reaches the ground or the user, per architecture? |
| `alert_parts.png` | Which component (processing, waiting for contact, transmission) sets that time? |

### Plot colours

All figures use one fixed palette ("In the sky with diamonds"), defined as `SERIES` at the top of
`report.py`. It applies **only to data marks** (bars, lines, markers). Text, axes, grid and the
white background stay neutral (`INK`, `INK2`, `GRID`). Use these colours, in this order, for any new
figure too, so plots in the thesis match:

| # | Hex | Name | Default use |
|---|---|---|---|
| 0 | `#1a2f38` | dark slate | read patch; downlink all raw; whole board; 1st configuration |
| 1 | `#f49575` | peach | preprocessing; onboard selection; above idle; 2nd configuration |
| 2 | `#a92d7b` | magenta | inference; 3rd configuration |
| 3 | `#516e6f` | grey-teal | ground side in the thesis diagrams; only where it does not sit next to dark slate or magenta |
| 4 | `#d98399` | pink | 5th configuration |
| 5 | `#55083d` | plum | 6th configuration |
| 6 | `#2fa3b0` | sky teal | decision; 4th configuration; use instead of grey-teal next to dark slate or magenta |

The order is deliberate: neighbouring colours contrast, so don't sort by hue. Pink sits next to peach,
and plum next to dark slate, so avoid plotting those pairs side by side when you can. Configurations
take colours in the order they appear in the report, following `CYCLE` in `report.py` (dark slate, peach,
magenta, sky teal, pink, plum); with more than six, colours repeat.

Sky teal (#6) is a lighter, more saturated step of grey-teal (#3). Grey-teal reads like dark slate as a
thin line, and for colour-blind readers it is almost the same as magenta (deutan ΔE 1.4). Dark slate,
peach, magenta and sky teal pass the colour-blind separation check on every pair (dataviz
`validate_palette.js --pairs all`, smallest CVD ΔE 9.7), so use that four-colour set when a figure needs
four groups that must be told apart. `orin/orin_deepdive.py` uses it.

`report.md` holds the summary table (mean ± sd over repeats per model × precision × mode), a
per-run table with protocol status and temperatures, and the environment. Copy figures you use
into `thesis/thesis_text/images/`; don't edit `reports/` by hand.
