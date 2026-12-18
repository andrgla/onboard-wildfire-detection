"""Onboard-pipeline på Jetson Nano: les patch -> forbehandle -> TensorRT -> poengsett -> avgjør nedlink.

Kjøres PÅ kortet (Python 3.6, numpy 1.13, TensorRT 8.2; ingen pip-pakker trengs) fra ~/edge/:
    python3 run_pipeline.py artifacts/cloudscout_best_d4_s0 --precision fp16 --tag r1 --stamp 20261108_1600
Krever at build_engine.sh er kjørt først. Formatet på resultatfila er beskrevet i RESULTS.md.

To faser:
1. Latens: hver test-patch mates én og én (batch 1), og hvert steg tas tid på for seg: io (les fra mmap),
   preprocess (klipp + standardiser med train-statistikk fra meta.json), infer (H2D + kjøring + D2H) og
   score (terskel -> avgjørelse). Tidene per patch lagres rått, så rapporten kan tegne fordelinger.
2. Effekt (bare hvis `sudo -n tegrastats` er lov, se setup_bench_sudo.sh): tomgang i --idle-seconds, så
   kontinuerlig pipeline i --power-seconds mens tegrastats logger effekten hvert 100 ms. Gir energi per
   patch, både absolutt og med tomgang trukket fra. Effektfasen er skilt fra latensfasen så tegrastats
   ikke forstyrrer latenstallene.

Skriptet setter ikke klokker eller effektmodus selv (det bryter sammenlignbarheten midt i en
målekampanje); det leser tilstanden og skriver i "protocol" om kjøringen holder mål for oppgaven.

Python 3.6: ingen walrus, ingen f"{x=}", ingen list[int]-typer, ingen subprocess capture_output.
"""

import argparse
import ctypes
import glob
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np
import tensorrt as trt

# Over ikke-interaktiv SSH er locale POSIX, og Python 3.6 skriver da ASCII (æøå krasjer); 3.6 har ikke reconfigure().
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

WARMUP = 50
SCHEMA = 2
STAGES = ("io", "preprocess", "infer", "score", "end_to_end")


# --- Minimal CUDA via ctypes (pycuda finnes ikke på et nyflashet kort, og må kompileres) ---
_cuda = ctypes.CDLL("libcudart.so")
H2D, D2H = 1, 2


def _check(err, what):
    if err != 0:
        raise RuntimeError("{} feilet med CUDA-feilkode {}".format(what, err))


def cuda_malloc(nbytes):
    p = ctypes.c_void_p()
    _check(_cuda.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(nbytes)), "cudaMalloc")
    return p


def cuda_stream():
    s = ctypes.c_void_p()
    _check(_cuda.cudaStreamCreate(ctypes.byref(s)), "cudaStreamCreate")
    return s


def memcpy_async(dst, src, nbytes, kind, stream):
    _check(_cuda.cudaMemcpyAsync(dst, src, ctypes.c_size_t(nbytes), kind, stream), "cudaMemcpyAsync")


def sync(stream):
    _check(_cuda.cudaStreamSynchronize(stream), "cudaStreamSynchronize")


# --- Små hjelpere ---
def cmd(c):
    try:
        return subprocess.run(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              universal_newlines=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return "ukjent ({})".format(e)


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except Exception:  # noqa: BLE001
        return None


def auroc(y, s):
    """Mann-Whitney, uten sklearn."""
    y = np.asarray(y).astype(bool)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    n_pos, n_neg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def stats_ms(t):
    t = np.asarray(t) * 1e3
    return {"p50": float(np.percentile(t, 50)), "p95": float(np.percentile(t, 95)),
            "p99": float(np.percentile(t, 99)), "max": float(t.max()), "mean": float(t.mean()),
            "std": float(t.std()), "n": int(len(t))}


def temps():
    """Temperatur per termisk sone, i °C, med sonenavn (GPU-therm, CPU-therm, ...)."""
    out = {}
    for z in sorted(glob.glob("/sys/devices/virtual/thermal/thermal_zone*")):
        name, t = read(z + "/type"), read(z + "/temp")
        if name and t and t.lstrip("-").isdigit():
            out[name] = int(t) / 1000.0
    return out


def protocol_state():
    """Leser (uten sudo) om kjøringen følger benchmark-protokollen i AGENTS.md."""
    gpu = (glob.glob("/sys/devices/gpu.0/devfreq/*") or [None])[0]
    g = {k: read("{}/{}_freq".format(gpu, k)) if gpu else None for k in ("min", "max", "cur")}
    c = {k: read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_{}_freq".format(k)) for k in ("min", "max", "cur")}
    nvp = cmd("nvpmodel -q 2>/dev/null")
    m = re.search(r"NV Power Mode:\s*(\S+)", nvp)
    swap = cmd("free -m | awk '/Swap/{print $3}'")
    st = {
        "nvpmodel": m.group(1) if m else None,
        "gpu_freq_hz": g, "cpu0_freq_khz": c,
        "clocks_locked": bool(g["min"] and g["min"] == g["max"] and c["min"] and c["min"] == c["max"]),
        "default_target": cmd("systemctl get-default"),
        "display_manager": cmd("systemctl is-active display-manager"),
        "swap_used_mb": int(swap) if swap.isdigit() else None,
        "fan_pwm": read("/sys/devices/pwm-fan/cur_pwm"),
        "board_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    st["headless"] = st["default_target"] == "multi-user.target" and st["display_manager"] != "active"
    st["board_clock_ok"] = int(time.strftime("%Y")) >= 2026
    return st


def protocol_issues(st):
    issues = []
    if not st["clocks_locked"]:
        issues.append("clocks not locked (run sudo jetson_clocks)")
    if not st["headless"]:
        issues.append("desktop is running (set multi-user.target and reboot)")
    if st["swap_used_mb"] != 0:
        issues.append("swap in use ({} MB)".format(st["swap_used_mb"]))
    if not st["board_clock_ok"]:
        issues.append("board clock is wrong ({}), use --stamp from the Mac".format(st["board_time"]))
    if st["fan_pwm"] in (None, "0"):
        issues.append("no fan detected (pwm {}); report thermal throttling".format(st["fan_pwm"]))
    return issues


class Tegrastats:
    """`sudo -n tegrastats` i bakgrunnen; samler POM_5V_IN/GPU/CPU (mW). Feiler stille uten sudo-lov."""
    RAIL = re.compile(r"(POM_5V_\w+) (\d+)/(\d+)")

    def __init__(self, interval_ms=100):
        self.samples, self.error = [], None
        try:
            self.p = subprocess.Popen(["sudo", "-n", "/usr/bin/tegrastats", "--interval", str(interval_ms)],
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        except Exception as e:  # noqa: BLE001
            self.p, self.error = None, str(e)
            return
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        for line in self.p.stdout:
            rails = {k: int(v) for k, v, _ in self.RAIL.findall(line)}
            if rails:
                self.samples.append((time.perf_counter(), rails))
            elif "password" in line or "not allowed" in line:
                self.error = line.strip()

    def window(self, t0, t1):
        return [r for t, r in self.samples if t0 <= t <= t1]

    def stop(self):
        """tegrastats kjører som root (via sudo), så vi får ikke sende signal selv: `tegrastats --stop` er
        dekket av samme sudoers-linje og stopper den. Blir den hengende, går vi videre (den er en daemon-tråd)."""
        if self.p:
            subprocess.call(["sudo", "-n", "/usr/bin/tegrastats", "--stop"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                self.p.wait(timeout=5)
            except Exception:  # noqa: BLE001
                try:
                    self.p.terminate()
                except OSError:
                    pass


def mean_rails(rows):
    if not rows:
        return None
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in rows[0]}


class Engine:
    def __init__(self, path):
        logger = trt.Logger(trt.Logger.WARNING)
        t0 = time.perf_counter()
        with open(path, "rb") as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.load_s = time.perf_counter() - t0
        self.nbytes = os.path.getsize(path)
        self.stream = cuda_stream()
        self.host, self.dev, self.bindings, self.inputs, self.outputs = {}, {}, [], [], []
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            self.host[name] = np.zeros(shape, dtype=dtype)
            self.dev[name] = cuda_malloc(self.host[name].nbytes)
            self.bindings.append(self.dev[name].value)
            (self.inputs if self.engine.binding_is_input(i) else self.outputs).append(name)

    def __call__(self, x):
        name = self.inputs[0]
        np.copyto(self.host[name], x)
        h = self.host[name]
        memcpy_async(self.dev[name], h.ctypes.data_as(ctypes.c_void_p), h.nbytes, H2D, self.stream)
        self.ctx.execute_async_v2(self.bindings, self.stream.value)
        for o in self.outputs:
            memcpy_async(self.host[o].ctypes.data_as(ctypes.c_void_p), self.dev[o], self.host[o].nbytes, D2H,
                         self.stream)
        sync(self.stream)
        return {o: self.host[o] for o in self.outputs}


class Hotmap:
    """Hot-pixel-testen (Murphy et al. 2016, første steg) på CPU-en med numpy, i stedet for en TensorRT-motor.

    Inn: (1, 3, 512, 512) refleksjon (B8A, B11, B12). Ut som motorene: "prob" = andel varme piksler per 4 x 4-blokk
    (128 x 128), "patch_score" = høyeste snitt over faste celler på meta["cell"] px. Samme regning som export_hotmap.py.
    """

    def __init__(self, meta):
        self.ratio, self.min_b12, self.cell = meta["ratio"], meta["min_b12"], meta["cell"]
        self.load_s, self.nbytes = 0.0, 0

    def __call__(self, x):
        b8a, b11, b12 = x[0]
        hot = (b12 / (b11 + 1e-6) >= self.ratio) & (b12 / (b8a + 1e-6) >= self.ratio) & (b12 >= self.min_b12)
        share = hot.reshape(128, 4, 128, 4).mean(axis=(1, 3))
        n, c = 128 // self.cell, self.cell
        score = share[:n * c, :n * c].reshape(n, c, n, c).mean(axis=(1, 3)).max()
        return {"prob": share[None, None], "patch_score": np.array([score], np.float32)}


def rss_mb():
    s = read("/proc/self/status") or ""
    m = re.search(r"VmRSS:\s+(\d+) kB", s)
    return int(m.group(1)) / 1024.0 if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--precision", choices=["fp16", "fp32", "cpu"], default="fp16")
    ap.add_argument("--limit", type=int, default=0, help="bare de første N test-patchene (0 = alle)")
    ap.add_argument("--tag", default="", help="fritt merke, f.eks. r1/r2/r3 for gjentak")
    ap.add_argument("--stamp", default="", help="tidsstempel fra Mac-en (kortets klokke kan være feil)")
    ap.add_argument("--power-seconds", type=float, default=30, help="0 = ingen effektmåling")
    ap.add_argument("--idle-seconds", type=float, default=10)
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.dir, "meta.json")))
    hotmap = meta.get("kind") == "hotmap"
    if hotmap != (args.precision == "cpu"):
        raise SystemExit("hot-pixel-testen kjøres med --precision cpu, og bare den")
    onnx_hash = None
    if not hotmap:
        with open(os.path.join(args.dir, "model.onnx"), "rb") as f:
            onnx_hash = hashlib.sha256(f.read()).hexdigest()
        if onnx_hash != meta["onnx_sha256"]:
            raise SystemExit("model.onnx stemmer ikke med meta.json (sha256); kopier artefaktene på nytt")

    proto = protocol_state()
    temp_start = temps()

    thr = meta["thr_patch"]
    if hotmap:
        scale = np.float32(meta["input"]["scale"])

        def prep(x):                                                # DN -> refleksjon, ingen klipping/standardisering
            return x.astype(np.float32) * scale
    else:
        bs = meta["band_stats"]
        shape = (1, 13, 1, 1)
        lo, hi = [np.asarray(bs[k], np.float32).reshape(shape) for k in ("clip_lo", "clip_hi")]
        mean, std = [np.asarray(bs[k], np.float32).reshape(shape) for k in ("mean", "std")]

        def prep(x):                                                # samme forbehandling som preprocess.py
            return ((np.clip(x, lo, hi) - mean) / std).astype(np.float32)

    rss_before = rss_mb()
    if hotmap:
        eng = Hotmap(meta)
        raw = np.load(os.path.join(args.dir, "test_swir.npy"), mmap_mode="r")
    else:
        eng = Engine(os.path.join(args.dir, "engine.{}.trt".format(args.precision)))
        raw = np.load(os.path.join(args.dir, "test_raw.npy"), mmap_mode="r")
    fire = np.load(os.path.join(args.dir, "test_fire.npy")).astype(bool)
    n = len(raw) if args.limit <= 0 else min(args.limit, len(raw))

    def step(i):
        t0 = time.perf_counter()
        x = np.array(raw[i:i + 1])                                  # les patchen (fra mmap -> RAM)
        t1 = time.perf_counter()
        x = prep(x)
        t2 = time.perf_counter()
        out = eng(x)
        t3 = time.perf_counter()
        s = float(out["patch_score"][0])
        d = s >= thr                                                # nedlink denne patchen?
        t4 = time.perf_counter()
        return (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0), s, d, out

    # Oppvarming: CUDA-kontekst og første kjøringer skal ikke inn i snittet.
    for i in range(WARMUP):
        step(i % n)

    # --- Fase 1: latens ---
    times = np.zeros((n, 5))
    scores, decisions, probs_ref = np.zeros(n, np.float32), np.zeros(n, bool), []
    n_ref = meta["n_ref"]
    for i in range(n):
        times[i], scores[i], decisions[i], out = step(i)
        if i < n_ref and not hotmap:
            probs_ref.append(out["prob"].copy())
    rss_after = rss_mb()

    if hotmap:                                                      # ingen prob-referanse, bare patch-scoren
        ref_patch = np.load(os.path.join(args.dir, "ref_patch.npy"))[:n]
        d_prob, d_patch, n_checked = None, float(np.abs(scores[:n] - ref_patch).max()), n
    else:
        ref_prob = np.load(os.path.join(args.dir, "ref_prob.npy"))[:len(probs_ref)]
        ref_patch = np.load(os.path.join(args.dir, "ref_patch.npy"))[:len(probs_ref)]
        d_prob = float(np.abs(np.concatenate(probs_ref) - ref_prob).max()) if probs_ref else None
        d_patch = float(np.abs(scores[:len(probs_ref)] - ref_patch).max()) if probs_ref else None
        n_checked = len(probs_ref)

    # --- Fase 2: effekt og energi ---
    power = {"measured": False}
    if args.power_seconds > 0:
        ts = Tegrastats(100)
        time.sleep(1.0)
        if not ts.samples:
            power["reason"] = ts.error or "ingen tegrastats-data (sudo -n tegrastats ikke tillatt? se setup_bench_sudo.sh)"
            ts.stop()
        else:
            i0 = time.perf_counter()
            time.sleep(args.idle_seconds)
            i1 = l0 = time.perf_counter()
            count = 0
            while time.perf_counter() - l0 < args.power_seconds:
                step(count % n)
                count += 1
            l1 = time.perf_counter()
            time.sleep(0.3)
            ts.stop()
            idle, load = mean_rails(ts.window(i0, i1)), mean_rails(ts.window(l0, l1))
            dur = l1 - l0
            e_in = load["POM_5V_IN"] / 1e3 * dur / count
            e_in_net = (load["POM_5V_IN"] - idle["POM_5V_IN"]) / 1e3 * dur / count
            power = {"measured": True, "interval_ms": 100, "idle_s": i1 - i0, "load_s": dur, "patches": count,
                     "patches_per_s": count / dur, "idle_mw": idle, "load_mw": load,
                     "n_samples": {"idle": len(ts.window(i0, i1)), "load": len(ts.window(l0, l1))},
                     "energy_per_patch_j": {"board": e_in, "board_minus_idle": e_in_net,
                                            "gpu_rail": load.get("POM_5V_GPU", 0) / 1e3 * dur / count},
                     "note": "POM_5V_IN er inngang til hele kortet (bærekort, USB, vifte); øvre grense for en modul"}

    tp = int((decisions[:n] & fire[:n]).sum()); fp = int((decisions[:n] & ~fire[:n]).sum())
    fn = int((~decisions[:n] & fire[:n]).sum()); tn = int((~decisions[:n] & ~fire[:n]).sum())
    issues = protocol_issues(proto)
    stamp = args.stamp or time.strftime("%Y%m%d_%H%M%S")

    res = {
        "schema": SCHEMA, "run": meta["run"], "precision": args.precision, "tag": args.tag, "stamp": stamp,
        "batch": 1, "input": meta["input"]["shape"], "n_patches": n, "warmup": WARMUP,
        "onnx_sha256": onnx_hash, "engine_bytes": eng.nbytes, "engine_load_s": eng.load_s,
        "memory_mb": {"rss_before_engine": rss_before, "rss_after_run": rss_after},
        "latency_ms": {k: stats_ms(times[:, j]) for j, k in enumerate(STAGES)},
        "per_patch_ms": {k: [round(float(v) * 1e3, 4) for v in times[:, j]] for j, k in enumerate(STAGES)},
        "per_patch_score": [round(float(s), 5) for s in scores],
        "power": power,
        "numerics_vs_torch_fp32": {"prob_max_abs": d_prob, "patch_score_max_abs": d_patch, "n": n_checked},
        "accuracy": {"patch_auroc": auroc(fire[:n], scores) if 0 < fire[:n].sum() < n else None,
                     "patch_auroc_host": meta["test_metrics_host"]["patch_auroc"], "thr_patch": thr,
                     "downlinked": int(decisions.sum()), "of": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1)},
        "protocol": dict(proto, issues=issues, thesis_grade=not issues),
        "temps_c": {"start": temp_start, "end": temps()},
        "env": {"l4t": cmd("head -1 /etc/nv_tegra_release"), "tensorrt": trt.__version__,
                "python": sys.version.split()[0], "numpy": np.__version__},
    }
    os.makedirs("results", exist_ok=True)
    tag = "_" + args.tag if args.tag else ""
    out_path = "results/{}_{}_{}{}_{}.json".format(meta["run"], args.precision, proto["nvpmodel"], tag, stamp)
    with open(out_path, "w") as f:
        json.dump(res, f)

    L = res["latency_ms"]
    print("{} {} ({}): {} patcher, motor lastet på {:.2f} s".format(
        meta["run"], args.precision, proto["nvpmodel"], n, eng.load_s))
    for k in STAGES:
        print("  {:11s} p50 {:7.2f}  p95 {:7.2f}  p99 {:7.2f}  maks {:7.2f} ms".format(
            k, L[k]["p50"], L[k]["p95"], L[k]["p99"], L[k]["max"]))
    a = res["accuracy"]
    f3 = lambda x: "–" if x is None else "{:.3f}".format(x)   # vert-AUROC mangler for noen eksporter
    print("  patch-AUROC {} (vert {}); nedlinket {} av {}, recall {:.2f}, presisjon {:.2f}".format(
        f3(a["patch_auroc"]), f3(a["patch_auroc_host"]), a["downlinked"], n, a["recall"], a["precision"]))
    if power["measured"]:
        e = power["energy_per_patch_j"]
        print("  effekt: tomgang {:.0f} mW, last {:.0f} mW; {:.1f} mJ/patch ({:.1f} mJ over tomgang)".format(
            power["idle_mw"]["POM_5V_IN"], power["load_mw"]["POM_5V_IN"], e["board"] * 1e3,
            e["board_minus_idle"] * 1e3))
    else:
        print("  effekt: ikke målt ({})".format(power.get("reason", "slått av")))
    print("  protokoll: " + ("OK for oppgaven" if not issues else "IKKE oppgave-klar: " + "; ".join(issues)))
    print("-> " + out_path)


if __name__ == "__main__":
    main()
