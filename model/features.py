"""Ekstra inngangskanaler regnet fra de standardiserte Sen2Fire-båndene (FEAT i server/cloudscout_noaero.py).

FEAT=hot legger til tre kanaler bak de 12 båndene: log(B12/B11), log(B12/B8A) (forholdene i Murphy et al. 2016
sin varmpiksel-test) og NBR = (B8A - B12) / (B8A + B12). Forhold er uavhengige av en felles lysstyrke/forsterkning,
så de bør overføres bedre mellom scener enn rå refleksjon. Arkitekturen er den samme; bare første lag får 15 kanaler
inn i stedet for 12.

Refleksjonen fås tilbake fra de standardiserte verdiene med train-statistikken fra preprocess.band_stats (lagret i
edge/artifacts/*/meta.json av edge/export_onnx.py og sjekket der mot preprocessed.npz; de 12 første båndene).
Kanalene standardiseres med middel/std fra train (feat_stats), som lagres i run-JSON så evalueringen bruker de samme.
"""

import numpy as np

MEAN = np.array([0.06353919940125997, 0.06806549433129348, 0.07741902736558556, 0.0870114135709488,
                 0.11314452984225108, 0.15600061179846067, 0.17663439937001071, 0.19366563327106215,
                 0.20219921953474831, 0.2026285172282341, 0.23950203240594933, 0.1703416405167098], np.float32)
STD = np.array([0.05156622459695344, 0.050073466144273424, 0.043772807660849726, 0.043668895401393425,
                0.04118377211749326, 0.04053001326041656, 0.044417020296037724, 0.04827958058735994,
                0.04864144755274879, 0.048719369520029886, 0.0994608894590062, 0.0898722873735099], np.float32)
B8A, B11, B12 = 8, 10, 11
N_FEAT = {"none": 0, "hot": 3}
EPS = 1e-3


def raw_feats(x):
    """(N, 12, H, W) standardiserte bånd -> (N, 3, H, W) log(B12/B11), log(B12/B8A), NBR (ikke standardisert)."""
    r = lambda b: np.maximum(x[:, b] * STD[b] + MEAN[b], EPS)
    b8a, b11, b12 = r(B8A), r(B11), r(B12)
    return np.stack([np.log(b12 / b11), np.log(b12 / b8a), (b8a - b12) / (b8a + b12)], 1).astype(np.float32)


def feat_stats(x_train):
    """Middel og std per ekstra kanal på train (liste, til JSON)."""
    f = raw_feats(x_train)
    return f.mean(axis=(0, 2, 3)).tolist(), (f.std(axis=(0, 2, 3)) + 1e-6).tolist()


def add_feats(x, feat, mean=None, std=None):
    """(N, 12, H, W) -> (N, 12 + N_FEAT[feat], H, W); mean/std fra feat_stats."""
    if feat == "none":
        return x
    f = raw_feats(x)
    f = (f - np.asarray(mean, np.float32)[None, :, None, None]) / np.asarray(std, np.float32)[None, :, None, None]
    return np.concatenate([x, f], 1)
