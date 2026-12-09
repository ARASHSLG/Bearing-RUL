"""Per-bearing preprocessing. Everything except the failure LABEL is causal (uses only the past)."""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd

from .data_io import IDX, LOG_IDX, condition_of

I_MAX, I_RMS = IDX["max"], IDX["rms"]


@dataclass
class BearingData:
    name: str
    cond: str
    n_files: int
    fail: int                       # index of the failure file (first max|amp| >= threshold)
    anchor: int                     # self-detected start of degradation (own data only)
    ks: np.ndarray                  # prediction indices
    Zs: np.ndarray                  # baseline-normalised, compressed, causally smoothed features
    Fs: np.ndarray                  # causally smoothed raw features
    Bmax: float                     # healthy level of max|amp| (median of baseline)
    # filled by features.build_features
    X: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None  # log(RUL / elapsed)  (dimensionless)
    w: Optional[np.ndarray] = None
    lr: Optional[np.ndarray] = None # log-ratio predictions of the 3 physical degradation models
    elapsed: Optional[np.ndarray] = None
    P: Optional[np.ndarray] = None
    feat_names: list = field(default_factory=list)


def causal_median(a, w):
    return pd.DataFrame(a).rolling(w, min_periods=1).median().to_numpy()


def detect_onset(log_rms, n0, k_sigma=3.0, persist=5, min_rise=0.15):
    mu, sd = log_rms[:n0].mean(), max(log_rms[:n0].std(), 0.02)
    above = log_rms > mu + max(k_sigma * sd, min_rise)
    for i in range(n0, len(log_rms) - persist):
        if above[i:i + persist].all():
            return i
    return None


def prepare(name, F_raw, cfg):
    n_all, mx = len(F_raw), F_raw[:, I_MAX]
    if cfg.fail_mode == "first-cross":
        hit = np.where(mx >= cfg.threshold)[0]
        fail = int(hit[0]) if len(hit) else n_all - 1
        if not len(hit):
            print(f"   [warn] {name}: max|amp| never reaches {cfg.threshold}; last file used as failure")
    elif cfg.fail_mode == "persist":
        above = (causal_median(mx[:, None], cfg.window)[:, 0] >= cfg.threshold).astype(int)
        run = pd.Series(above).rolling(cfg.fail_persist).sum().to_numpy()
        hit = np.where(run >= cfg.fail_persist)[0]
        fail = int(hit[0]) - cfg.fail_persist + 1 if len(hit) else n_all - 1
    else:                                   # "end": the record stops at failure
        fail = n_all - 1
    F = F_raw[:fail + 1]
    n0 = cfg.baseline_n
    if fail < n0 + cfg.start_after + 3:
        print(f"   [skip] {name}: too short ({fail + 1} files up to failure)")
        return None
    Bmax = float(np.median(F[:n0, I_MAX]))
    if Bmax >= cfg.threshold:
        print(f"   [skip] {name}: healthy max|amp| already above the threshold")
        return None

    L = F.copy()
    L[:, LOG_IDX] = np.log(L[:, LOG_IDX] + 1e-12)
    base = L[:n0]
    z = (L - np.median(base, axis=0)) / np.maximum(base.std(axis=0), 0.05)   # own healthy baseline
    z = np.sign(z) * np.log1p(np.abs(z))
    Zs, Fs = causal_median(z, cfg.window), causal_median(F, cfg.window)

    anchor = detect_onset(L[:, I_RMS], n0, cfg.onset_sigma, 5, cfg.onset_min_rise)
    anchor = n0 if anchor is None else anchor
    k0 = anchor + cfg.start_after
    if k0 >= fail:
        print(f"   [skip] {name}: nothing to predict (anchor {anchor}, failure {fail})")
        return None
    ks = np.arange(k0, fail)
    if len(ks) > cfg.max_rows:
        ks = np.unique(np.linspace(k0, fail - 1, cfg.max_rows).astype(int))
    return BearingData(name, condition_of(name), len(F_raw), fail, anchor, ks, Zs, Fs, Bmax)