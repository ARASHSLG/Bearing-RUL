"""Bearing discovery, CSV reading and per-file feature extraction (with disk cache)."""
import hashlib, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

FEATS = ["max", "rms", "std", "var", "mean_abs", "p2p", "crest", "shape", "impulse",
         "kurt", "skew", "centroid"] + [f"band{i}" for i in range(6)]
IDX = {n: i for i, n in enumerate(FEATS)}
LOG_IDX = [IDX[n] for n in FEATS if n in ("max", "rms", "std", "var", "mean_abs", "p2p") or n.startswith("band")]

SKIP_DIRS = {"venv", "env", "site-packages", "__pycache__", "node_modules", "results", ".git"}
_warned = False


def _natural_key(p):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", p.name)]


def find_bearings(root, min_files=10):
    """Every directory that directly holds >= min_files CSVs is ONE bearing (files sorted by name)."""
    root = Path(root).resolve()
    groups = {}
    for f in root.rglob("*.csv"):
        parts = f.relative_to(root).parts[:-1]
        if any(p.startswith(".") or p.lower() in SKIP_DIRS for p in parts):
            continue
        groups.setdefault(f.parent, []).append(f)
    out = {}
    for d, fs in sorted(groups.items()):
        if len(fs) < min_files:
            continue
        rel = d.relative_to(root)
        out[str(rel) if str(rel) != "." else root.name] = sorted(fs, key=_natural_key)
    return out


def condition_of(name):
    """'Bearing2_3' -> '2' (operating condition); unknown pattern -> the name itself."""
    m = re.search(r"(\d+)[_\-](\d+)\s*$", Path(name).name)
    return m.group(1) if m else name


def read_signal(path, col):
    global _warned
    df = pd.read_csv(path, sep=None, engine="python", header=None)
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.iloc[0].isna().any():                       # text header row
        df = df.iloc[1:]
    df = df.dropna(axis=1, how="all")
    if df.shape[1] == 0:
        raise ValueError(f"no numeric columns in {path}")
    auto = 4 if df.shape[1] >= 6 else 0               # PRONOSTIA: col 4, XJTU-SY: col 0 (horizontal)
    if col is None:
        col = auto
    elif col >= df.shape[1]:
        if not _warned:
            print(f"[warn] --col {col} does not exist ({df.shape[1]} columns); using column {auto}")
            _warned = True
        col = auto
    return df.iloc[:, col].dropna().to_numpy(float)


def file_features(x, fs):
    """18 features of one snapshot: time-domain (incl. variance/std/RMS/kurtosis) + 6 spectral bands."""
    eps = 1e-12
    ax = np.abs(x)
    rms, std, mean_abs, mx = np.sqrt(np.mean(x ** 2)), x.std(), ax.mean(), ax.max()
    spec = np.abs(np.fft.rfft(x - x.mean())) ** 2 / len(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
    centroid = float((freqs * spec).sum() / (spec.sum() + eps) / (fs / 2.0))
    edges = np.geomspace(100.0, fs / 2.0, 7)
    bands = [spec[(freqs >= edges[i]) & (freqs < edges[i + 1])].sum() for i in range(6)]
    return np.array([mx, rms, std, std ** 2, mean_abs, x.max() - x.min(), mx / (rms + eps),
                     rms / (mean_abs + eps), mx / (mean_abs + eps), kurtosis(x, fisher=False),
                     skew(x), centroid] + bands, float)


def load_raw_features(name, files, cfg):
    key = hashlib.md5(f"{files[0].parent}|{len(files)}|{cfg.col}|{cfg.fs}".encode()).hexdigest()[:12]
    cp = Path(cfg.cache) / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}_{key}.npy"
    if cp.exists():
        return np.load(cp)
    F = np.array([file_features(read_signal(f, cfg.col), cfg.fs) for f in files])
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.save(cp, F)
    return F
