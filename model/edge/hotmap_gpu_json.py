"""Hot-pixel-testen på Nano-GPU-en (hotmap_bench.cu, 2026-12-14) -> én resultat-JSON i samme format som run_pipeline.py.

Målingen ble gjort i autoresearch-worktreen (branch autoresearch/dec13, se model/autoresearch/HANDOFF.md der) med
hotmap_bench.cu på de samme 504 testpatchene som CPU-kjøringen (artifacts/hotmap/test_swir.npy fra export_hotmap.py).
Rådataene ligger i results/hotmap_gpu/:
    timing_nano_gpu_hotmap504.csv        per patch: io, h2d, hot, score, d2h (ms), siste repetisjon
    tegrastats_power_run_hotmap_gpu.log  tegrastats med tidsstempel, 100 ms
    phases_power_run_hotmap_gpu.txt      idle 30 s, så 504 x 40 patcher i løkke

Stegene legges inn under run_pipeline.py sine navn, så arch_scatter.py, report.py og linksim.py leser den som andre
kjøringer: io = io, preprocess = h2d (DN -> refleksjon skjer i kjernen), infer = hot + score, score = d2h.
end_to_end = summen. Patch-scoren er lik CPU-kjøringen innen 2e-8 og ingen beslutning endres (HANDOFF), så
"accuracy" kopieres fra CPU-JSON-en. Ikke protokollkjøring (thesis_grade = False): ren CUDA tidtatt med vertsklokka,
ikke run_pipeline.py, og ingen vifte.

Kjør fra model/edge/:  ../../.venv/bin/python hotmap_gpu_json.py
"""
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "results/hotmap_gpu"
CPU = HERE / "results/hotmap_cpu_MAXN_arch2_20261213_130929.json"
N_LOOP = 504 * 40                                                  # patcher i effektfasen


def stats(x):
    x = np.asarray(x, dtype=float)
    return dict(p50=float(np.percentile(x, 50)), p95=float(np.percentile(x, 95)), p99=float(np.percentile(x, 99)),
                max=float(x.max()), mean=float(x.mean()), std=float(x.std()), n=int(x.size))


def main():
    t = np.genfromtxt(RAW / "timing_nano_gpu_hotmap504.csv", delimiter=",", names=True)
    stages = dict(io=t["io_ms"], preprocess=t["h2d_ms"], infer=t["hot_ms"] + t["score_ms"], score=t["d2h_ms"])
    stages["end_to_end"] = sum(stages.values())

    ph = dict((k, float(v)) for k, v in (l.split() for l in open(RAW / "phases_power_run_hotmap_gpu.txt")))
    log = []
    for line in open(RAW / "tegrastats_power_run_hotmap_gpu.log"):
        rails = {k: int(v) for k, v in re.findall(r"(POM_5V_\w+) (\d+)/", line)}
        log.append((float(line.split()[0]), rails))

    def mean_mw(a, b):                                              # samme marginer som arch_scatter_trees.py
        s = [r for ts, r in log if ph[a] + 0.5 <= ts <= ph[b] - 0.2]
        return {k: float(np.mean([r[k] for r in s])) for k in s[0]}, len(s)

    idle, n_idle = mean_mw("idle_start", "idle_end")
    load, n_load = mean_mw("load1_start", "load1_end")
    load_s, idle_s = ph["load1_end"] - ph["load1_start"], ph["idle_end"] - ph["idle_start"]
    per_patch = lambda mw: mw * load_s / N_LOOP / 1e3               # mW * s / patcher -> J per patch

    cpu = json.loads(CPU.read_text())
    stamp = "20261214_143355"                                       # idle_start i fasefila
    out = dict(
        schema=2, run="hotmap", precision="gpu", tag="hotmap_gpu", stamp=stamp, batch=1, input=cpu["input"],
        n_patches=int(t.size), warmup=1, onnx_sha256=None, engine_bytes=0, engine_load_s=0.0,
        source="hotmap_bench.cu (CUDA, nvcc -O3 -arch=sm_53), konvertert av hotmap_gpu_json.py",
        stage_map=dict(io="io", preprocess="h2d", infer="hot + score", score="d2h"),
        latency_ms={k: stats(v) for k, v in stages.items()},
        per_patch_ms={k: [round(float(x), 4) for x in v] for k, v in stages.items()},
        power=dict(measured=True, interval_ms=100, idle_s=idle_s, load_s=load_s, patches=N_LOOP,
                   patches_per_s=N_LOOP / load_s, idle_mw=idle, load_mw=load,
                   n_samples=dict(idle=n_idle, load=n_load),
                   energy_per_patch_j=dict(board=per_patch(load["POM_5V_IN"]),
                                           board_minus_idle=per_patch(load["POM_5V_IN"] - idle["POM_5V_IN"]),
                                           gpu_rail=per_patch(load["POM_5V_GPU"])),
                   note="POM_5V_IN er inngang til hele kortet; effektfasen er 504 x 40 patcher i løkke"),
        accuracy=cpu["accuracy"],
        protocol=dict(nvpmodel="MAXN", clocks_locked=True, fan_pwm=0, thesis_grade=False,
                      issues=["CUDA-benk tidtatt med vertsklokka, ikke run_pipeline.py",
                              "klokker låst ifølge tegrastats (CPU 1479 MHz, GPU 921 MHz), nvpmodel ikke logget",
                              "no fan detected"]),
    )
    f = HERE / "results/hotmap_gpu_MAXN_hotmap_gpu_{}.json".format(stamp)
    f.write_text(json.dumps(out, indent=1))
    e = out["power"]["energy_per_patch_j"]
    print("skrev {}: e2e p50 {:.2f} ms, {:.1f} mJ/patch over idle, {:.1f} mJ kort, scene {:.2f} s".format(
        f.name, out["latency_ms"]["end_to_end"]["p50"], e["board_minus_idle"] * 1e3, e["board"] * 1e3,
        sum(out["per_patch_ms"]["end_to_end"]) / 1e3))


if __name__ == "__main__":
    main()
