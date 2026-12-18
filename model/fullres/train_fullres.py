"""Røyktest: beste CNN (mobilenet_aspp w0.5, 12 bånd) trent på full oppløsning (512 x 512 ved 10 m) i stedet for 128 x 128.

Spørsmål (veileder): er nedskaleringen 512 -> 128 årsaken til at modellene er svake?
Alt annet er som train.py (piksel-BCE med full pos_weight, Adadelta lr 1.0, batch 16, rot90/flip, early stopping på
val-scenens celle-AP med tålmodighet 10, beste vekter beholdes, samme utvalgsbudsjett i patcher).

Data: ../data/fullres_<split>.npy (13 bånd, float16, standardisert med train-statistikk, laget av
server/cloudscout_fullres.py); aerosol (kanal 12) droppes, som i preprocessed_noaero.npz.
Metrikk: nøyaktig samme som prepare.py (val_f1 = streng ~1 km celle-F1 på hele val-scenen). Full-oppløsnings-
sannsynligheten snittes 4 x 4 ned til 128 x 128 og går inn i prepare.py sin scene-kode med 128 px-fasiten, så tallene
kan sammenlignes direkte med 128 px-baseline (val_f1 0.524 over 8 kjøringer). Cellesnittet av et 4 x 4-snitt er det
samme som cellesnittet i full oppløsning, så nedsnittingen endrer ikke metrikken.

Kjør fra model/fullres/ på GPU-serveren:
  SEEDS=0 EPOCHS=1 CUDA_VISIBLE_DEVICES=0 ../../.venv/bin/python train_fullres.py     (røyktest av koden)
  SEEDS=0,1 CUDA_VISIBLE_DEVICES=0 ../../.venv/bin/python train_fullres.py
Grovere enn 128 px (RES=64 eller 32, 80 m / 160 m): 128 px-dataene snittes 2 x 2 / 4 x 4 ned, fasiten likeså med
flertallsregel (snitt >= 0.5, samme regel som 512 -> 128); sannsynligheten blåses opp igjen til 128 px med nærmeste nabo
før scoring, så metrikken er den samme. RES=16 (320 m) går likt (8 x 8).
Mellom 512 og 128 px (RES=256, 20 m): full-oppløsningsdataene snittes 2 x 2 mens de leses, fasiten med flertallsregel;
sannsynligheten snittes 2 x 2 ned til 128 px før scoring.

Miljøvariabler: SEEDS (0,1,2,3), RUN (a; navn på vektfila), RES (512 | 256 | 128 | 64 | 32 | 16: 128 og grovere bruker 128 px-dataene),
                ARCH/DEPTH/WIDTH (standard: prepare.py sin mobilenet_aspp w0.5; f.eks. cloudscout 4 0.5), EPOCHS (budsjett i epoker, 40), BS (16), AMP (0; 1 = bf16 autocast hvis minnet ikke holder).
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import prepare as P

BS = int(os.environ.get("BS", 16))
LR = 1.0
PATIENCE = 10
EPOCHS = int(os.environ.get("EPOCHS", 40))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2,3").split(",")]
AMP = os.environ.get("AMP", "0") == "1"
RUN = os.environ.get("RUN", "a")                                     # skiller gjentatte kjøringer av samme seed
FULL = "../data/fullres_{}.npy"
RES = int(os.environ.get("RES", 512))
POOL = max(RES // 128, 1)                                            # snitt ned til 128 px før scoring (1 = ingen)
UP = max(128 // RES, 1)                                              # RES < 128: blås opp til 128 px før scoring
P.ARCH = os.environ.get("ARCH", P.ARCH)                              # lettere modeller: overstyrer prepare.py sitt valg
P.DEPTH = int(os.environ.get("DEPTH", P.DEPTH))
P.WIDTH = float(os.environ.get("WIDTH", P.WIDTH))


def load(split):
    """(N, 12, 512, 512) float16 og (N, 1, 512, 512) uint8 som CPU-tensorer (aerosol droppet); RES=128: 128 px-dataene."""
    if RES <= 128:                                                   # 128 px: samme filer som prepare.py/train.py
        d = np.load(P.DATA)
        x = torch.from_numpy(d[split].astype(np.float16))
        m = torch.from_numpy(d[split + "_mask"].astype(np.uint8))[:, None]
        if UP > 1:                                                   # grovere: snitt bånd, flertall for fasiten
            x = torch.cat([F.avg_pool2d(b.float(), UP).half() for b in x.split(256)])
            m = (F.avg_pool2d(m.float(), UP) >= 0.5).to(torch.uint8)
        print(f"{split}: {tuple(x.shape)} {x.dtype}, brannpiksler {m.float().mean():.2%}", flush=True)
        return x, m
    t0 = time.time()
    # Sekvensiell lesing i biter: mmap over NFS-hjemmeområdet ga ~3 MB/s (sidefeil), vanlig lesing ~100 MB/s
    with open(FULL.format(split), "rb") as f:
        version = np.lib.format.read_magic(f)
        shape, _, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        k = shape[2] // RES                                          # 1 ved 512 px, 2 ved 256 px
        x = np.empty((shape[0], 12, RES, RES), dtype)
        per = int(np.prod(shape[1:]))
        for i in range(0, shape[0], 32):
            n = min(32, shape[0] - i)
            b = np.fromfile(f, dtype=dtype, count=n * per).reshape((n,) + tuple(shape[1:]))[:, :12]
            if k > 1:                                                # snitt k x k mens vi leser (sparer minne)
                b = F.avg_pool2d(torch.from_numpy(b).float(), k).half().numpy()
            x[i:i + n] = b
    x = torch.from_numpy(x)
    m = torch.from_numpy(np.load(FULL.format(split + "_mask")))[:, None]
    if k > 1:                                                        # flertallsregel, som 512 -> 128
        m = (F.avg_pool2d(m.float(), k) >= 0.5).to(torch.uint8)
    print(f"{split}: {tuple(x.shape)} {x.dtype}, brannpiksler {m.float().mean():.2%}, {time.time() - t0:.0f} s", flush=True)
    return x, m


def augment(xb, mb):
    k = int(torch.randint(4, (1,)))
    xb, mb = torch.rot90(xb, k, (2, 3)), torch.rot90(mb, k, (2, 3))
    if torch.rand(1) < 0.5:
        xb, mb = xb.flip(3), mb.flip(3)
    return xb, mb


@torch.no_grad()
def predict128(model, x):
    """(N, 12, 512, 512) -> (N, 128, 128): sannsynlighet i full oppløsning, snittet 4 x 4 (én vanlig forward per patch)."""
    model.eval()
    out = []
    for b in x.split(16):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
            p = torch.sigmoid(model(b.to(P.device).float()).float())
        out.append((F.avg_pool2d(p, POOL) if UP == 1 else F.interpolate(p, scale_factor=UP, mode="nearest")).cpu())
    return torch.cat(out).numpy()[:, 0]


def cell_probs(model, scene, x):
    return P._cells(P._mosaic(predict128(model, x), scene.pos, scene.rows, scene.cols), scene.mask)[0]


def evaluate(model, scene, x):
    pc = cell_probs(model, scene, x)
    thr = P.best_threshold(scene.true, pc)
    pred = pc >= thr
    return {"val_f1": P._tol_f1(pred, scene.true, 0), "val_f1_r1": P._tol_f1(pred, scene.true, 1),
            "val_ap": float(P.average_precision_score(scene.true.ravel(), pc.ravel())), "thr": thr}


def train(seed, X, M, scene, xv):
    torch.manual_seed(seed); np.random.seed(seed)
    model = P.build_model()
    ratio = ((M.numel() - M.sum(dtype=torch.float64)) / M.sum(dtype=torch.float64)).item()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio, device=P.device))
    opt = torch.optim.Adadelta(model.parameters(), lr=LR)
    best, best_state, wait, t0, ep = -1.0, None, 0, time.time(), 0
    torch.cuda.reset_peak_memory_stats()
    for ep in range(1, EPOCHS + 1):
        model.train()
        te, tot = time.time(), 0.0
        for idx in torch.randperm(len(X)).split(BS):
            xb, mb = augment(X[idx].to(P.device, non_blocking=True).float(), M[idx].to(P.device).float())
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                loss = loss_fn(model(xb).float(), mb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        ap = P.average_precision_score(scene.true.ravel(), cell_probs(model, scene, xv).ravel())
        print(f"  seed {seed} epoke {ep}: tap {tot / len(X):.4f}  val celle-AP {ap:.4f}  {time.time() - te:.0f} s  "
              f"maks GPU-minne {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if ap > best:
            best, wait = ap, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, ep, time.time() - t0


if __name__ == "__main__":
    t0 = time.time()
    X, M = load("train")
    xv, mv = load("val")
    d = np.load(P.DATA)
    m128 = torch.from_numpy(d["val_mask"].astype(np.float32))[:, None]
    # sjekk at 128 px-fasiten er den nedskalerte 512 px-fasiten (samme patch-rekkefølge)
    if UP == 1:
        agree = (F.avg_pool2d(mv.float(), POOL) >= 0.5).float().eq(m128).float().mean().item()
        print(f"128 px-fasit vs nedskalert {RES} px-fasit: {agree:.4%} like piksler", flush=True)
    else:                                                            # hvor mye fasit flertallsregelen mister
        up = F.interpolate(mv.float(), scale_factor=UP, mode="nearest")
        print(f"grov fasit blåst opp vs 128 px-fasit: {up.eq(m128).float().mean().item():.4%} like piksler, "
              f"brannpiksler {up.mean().item():.3%} vs {m128.mean().item():.3%}", flush=True)
    scene = P.Scene("val", xv, m128)
    print(f"modell {P.ARCH} d{P.DEPTH} w{P.WIDTH:g}, {RES} px, {sum(p.numel() for p in P.build_model().parameters())} parametre", flush=True)
    os.makedirs("weights", exist_ok=True)
    res = []
    for seed in SEEDS:
        model, ep, secs = train(seed, X, M, scene, xv)
        r = evaluate(model, scene, xv)
        torch.save(model.state_dict(), f"weights/{P.ARCH}_d{P.DEPTH}_w{P.WIDTH:g}_{RES}px_{RUN}_s{seed}.pt")
        print(f"seed {seed}: " + "  ".join(f"{k} {v:.4f}" for k, v in r.items()) + f"  epochs {ep}  {secs / 60:.1f} min",
              flush=True)
        res.append(r)
    print("---")
    for k in ("val_f1", "val_f1_r1", "val_ap"):
        print(f"{k}: {np.mean([r[k] for r in res]):.6f}")
    print("val_f1_seeds: " + " ".join(f"{r['val_f1']:.4f}" for r in res))
    if len(res) > 1:
        f = np.array([r["val_f1"] for r in res])
        print(f"val_f1_se: {f.std(ddof=1) / np.sqrt(len(f)):.4f}")
    print(f"total_seconds: {time.time() - t0:.1f}")
