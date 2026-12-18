# Onboard wildfire detection versus raw downlink

Code, results and trained weights for the 9th-semester project thesis (NTNU, December 2026) by
Andrea Gladhaug, supervised by Kimmo Juhani Kansanen (NTNU) and Israel Leyva-Mayorga (Aalborg University).
The thesis itself is [`thesis/thesis.pdf`](thesis/thesis.pdf).

The thesis asks whether a satellite should detect wildfires on board with a small CNN, or send the raw scene to
the ground. It compares 26 CNNs with the hot-pixel test of Murphy et al. (2016), HOTMAP, on the Sen2Fire
dataset. It measures what each model costs on an embedded GPU (Jetson Nano, Jetson Orin), and simulates the time
from acquisition until the alert reaches the user, through ground stations or direct to a device.

Docstrings and comments are in Norwegian. Script names, environment variables and this README are in English.

## Layout

Run every script from `model/` unless its docstring says otherwise. The folders follow the steps of the thesis.

| Thesis | What | Code |
|---|---|---|
| 3.2 Data | Sen2Fire download, downsampling to 128 × 128 px (40 m), standardisation, 12-band copy without the aerosol index | `sen2fire_dataset.py`, `preprocess.py`, `make_noaero_npz.py` |
| 2.3, 3.2 Figures | scene map, band composites, spectra | `scene_mosaic.py`, `band_viz.py` |
| 3.3 HOTMAP | Murphy et al. hot-pixel test scored with the CNN metrics | `hotpixel_eval.py` (`SWAP=1` for the swapped scenes) |
| 3.3 Models | the CNN architectures, training with early stopping, the 26-model sweep | `archs.py`, `server/cloudscout.py`, `server/sweep_cloudscout.sh` |
| 3.3 Scoring | stitched scenes, strict cell-F1, F1 within 1 km, false alarms, optimal-transport cost | `server/eval_spatial.py` |
| 4.1 No aerosol index | the same models trained on 12 bands | `server/cloudscout_noaero.py`, `server/eval_spatial_noaero.py`, `server/noaero_all.sh`, `features.py` |
| 4.1 Validation/test swap | scenes 3 and 4 swapped | `server/swap_sweep.sh`, `server/swap_worker.sh`, `server/swap_jobs.txt`, `swap_fig.py` |
| 4.1 Input resolution | 10 m to 320 m input | `fullres/` (training), `server/cloudscout_fullres.py` (512 px cache), `fullres_fig.py`, logs in `server/logs/fullres/` |
| 4.1 Figures | PR curves, event sweep, per-model quality, metric examples, scene evaluation | `quality_figs.py`, `metric_example_fig.py`, `server/metric_example.py`, `scene_eval_fig.py` |
| 3.4, 4.2 Jetson Nano | ONNX export, TensorRT engines, timed pipeline with power, reports | `edge/` (read `edge/RESULTS.md`) |
| 3.4, 4.2 Jetson Orin | GPU-clock sweep and latency model | `edge/orin/` |
| 3.5, 4.3 Link simulation | orbit, contact windows, downlink and direct-to-device alert, downlink queue | `link/` (read `link/README.md`) |
| 4.4 Quality against cost | the overview figures | `result_figs.py`, `edge/arch_scatter.py` |
| Appendix | layer tables | `server/arch_layers.py`, `server/summarize_results.py` |

Results the thesis reports are tracked as small files:

- `model/results/`: one JSON per training run (val/test metrics, configuration) and the scored scenes in `spatial*/` and `spatial*.csv`.
- `model/edge/results/`: one JSON per Jetson measurement.
- `model/edge/orin/data/`: raw Orin timings.
- `model/link/results/`: simulation output.

## Reproducing

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cd model
../.venv/bin/python sen2fire_dataset.py      # downloads Sen2Fire (6.35 GB) to ~/.cache/sen2fire/
../.venv/bin/python preprocess.py            # -> data/preprocessed.npz
../.venv/bin/python make_noaero_npz.py       # -> data/preprocessed_noaero.npz
```

Training and scene scoring need a CUDA GPU. They are run from `model/server/`, see the docstring of each script.
The thesis trained on two RTX 3090 cards with Python 3.10 and PyTorch 2.11. The figure scripts and the link
simulation need no GPU. They read the tracked result files and write the figures to `thesis/thesis_text/images/`.

The Jetson Nano scripts (`edge/run_pipeline.py`, `edge/build_engine.sh`) run on the board itself (Python 3.6,
TensorRT 8.2) and need no packages beyond those.

## Trained weights

The weights of the 13-band and 12-band runs are attached to the
[`v1.0-thesis` release](https://github.com/andrgla/onboard-wildfire-detection/releases/tag/v1.0-thesis) as
`weights.zip`. Unzip it into `model/weights/`. `archs.build()` rebuilds each model from the configuration in its
`model/results/<run>.json`.

## Data

Sen2Fire (Xu et al. 2024, [Zenodo 10881058](https://zenodo.org/records/10881058)) is not included. The download
script fetches it. The official split is used: scenes 1 and 2 train, scene 3 validation, scene 4 test.

## Credits and licence

- `model/link/israel_rflink.py` and the KSAT station list in `model/link/stations.py` are copied, with
  permission, from the SatelliteGroupCNT simulator by Israel Leyva-Mayorga (Aalborg University).
- The Jetson Orin measurements in `model/edge/orin/data/` were made by Nicolai at Aalborg University and are
  shared with permission.
- The hot-pixel test follows Murphy et al., "HOTMAP: Global hot target detection at moderate spatial resolution",
  Remote Sensing of Environment 177 (2016).

The rest of the code is under the MIT licence (`LICENSE`). The result files and the thesis are under
CC BY 4.0. The copied files above stay with their authors.
