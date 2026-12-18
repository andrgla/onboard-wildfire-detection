"""Treningen som autoresearch-agenten endrer (alt her er lov å endre; prepare.py er fast).
Kopiert hit fra autoresearch-løkka (grenen autoresearch/dec13) for oppløsningstesten i oppgaven (5.1.4).
Denne versjonen (commit de58552) ga 128 px-kjøringene til MobileNet-ASPP ×0.5 i oppløsningstesten.

Utgangspunkt = dagens oppsett fra server/cloudscout_noaero.py: piksel-BCE med full pos_weight, Adadelta lr 1.0,
tilfeldig rot90/flip, early stopping på val (her scene-celle-AP) med tålmodighet 10, beste vekter beholdes.
Kjør fra model/fullres/:  CUDA_VISIBLE_DEVICES=0 ../../.venv/bin/python train.py > run.log 2>&1
"""

import os
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn

import prepare as P

BS = 16
LR = 1.0
PATIENCE = 10


def augment(xb, mb):
    k = int(torch.randint(4, (1,)))
    xb, mb = torch.rot90(xb, k, (2, 3)), torch.rot90(mb, k, (2, 3))
    if torch.rand(1) < 0.5:
        xb, mb = xb.flip(3), mb.flip(3)
    return xb, mb


def train(seed, data, val_scene):
    torch.manual_seed(seed); np.random.seed(seed)
    model = P.build_model()
    X, M = data["train"]
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X, M), batch_size=BS, shuffle=True, drop_last=False)
    ratio = ((1 - M).sum() / M.sum()).item()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio, device=P.device))
    opt = torch.optim.Adadelta(model.parameters(), lr=LR)
    seen, best, best_state, wait, t0 = 0, -1.0, None, 0, time.time()
    while seen + len(X) <= P.SAMPLE_BUDGET:
        model.train()
        for xb, mb in loader:
            xb, mb = augment(xb.to(P.device), mb.to(P.device))
            loss = loss_fn(model(xb), mb)
            opt.zero_grad(); loss.backward(); opt.step()
        seen += len(X)
        ap = val_scene.ap(model)
        if ap > best:
            best, wait = ap, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
        assert time.time() - t0 < P.TIME_CAP_S, "over tidstaket"
    model.load_state_dict(best_state)
    return model, seen


if __name__ == "__main__":
    t0 = time.time()
    data = P.load_data()
    val_scene = P.Scene("val", *data["val"])
    commit = os.environ.get("COMMIT") or subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], capture_output=True,
                                                        text=True).stdout.strip() or "nogit"   # serveren har ikke git-kopien
    os.makedirs("weights", exist_ok=True)
    res = []
    for seed in P.SEEDS:
        model, seen = train(seed, data, val_scene)
        r = P.evaluate_val(model, val_scene)
        torch.save(model.state_dict(), f"weights/{commit}_s{seed}.pt")
        print(f"seed {seed}: " + "  ".join(f"{k} {v:.4f}" for k, v in r.items()) + f"  epochs {seen / len(data['train'][0]):.0f}",
              flush=True)
        res.append(r)
    print("---")
    for k in ("val_f1", "val_f1_r1", "val_ap"):
        print(f"{k}: {np.mean([r[k] for r in res]):.6f}")
    print("val_f1_seeds: " + " ".join(f"{r['val_f1']:.4f}" for r in res))
    f = np.array([r["val_f1"] for r in res])
    print(f"val_f1_se: {f.std(ddof=1) / np.sqrt(len(f)):.4f}")              # standardfeil på seed-snittet
    print(f"total_seconds: {time.time() - t0:.1f}")
