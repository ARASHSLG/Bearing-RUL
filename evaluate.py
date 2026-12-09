"""Metrics, post-processing and the validation schemes (cross-bearing, cross-condition, sanity check)."""
from pathlib import Path
import numpy as np
import pandas as pd

from .models import EnsembleRUL
from .degradation_models import LR_MIN, LR_MAX


# ------------------------------- metrics -------------------------------
def cra(act, est):
    act, est = np.asarray(act, float), np.asarray(est, float)
    ok = (act > 0) & np.isfinite(est)
    if ok.sum() < 2:
        return np.nan
    ra = 1 - np.abs(act[ok] - est[ok]) / act[ok]
    w = np.arange(1, len(ra) + 1)
    return float(np.sum(w / w.sum() * ra))


def convergence(T, act, est):
    T, e = np.asarray(T, float), np.abs(np.asarray(act, float) - np.asarray(est, float))
    ok = np.isfinite(e)
    T, e = T[ok], e[ok]
    if len(T) < 2:
        return np.nan
    trapz = getattr(np, "trapezoid", None) or np.trapz
    area = trapz(e, T)
    if area <= 0:
        return 0.0
    return float(np.hypot(trapz(T * e, T) / area - T[0], trapz(0.5 * e ** 2, T) / area))


def late_mask(bd, act_steps):
    return act_steps <= 0.25 * (bd.fail - bd.anchor)


def metrics(bd, T, act, est, lo=None, hi=None, cfg=None):
    r = dict(CRA=cra(act, est), Convergence=convergence(T, act, est))
    ok = np.isfinite(est)
    r["MAE"] = float(np.mean(np.abs(act[ok] - est[ok]))) if ok.any() else np.nan
    r["bias"] = float(np.mean(est[ok] - act[ok])) if ok.any() else np.nan
    lm = late_mask(bd, act / cfg.dt) & ok
    r["late_MAE"] = float(np.mean(np.abs(act[lm] - est[lm]))) if lm.any() else np.nan
    if lo is not None:
        r["interval_cover"] = float(np.mean((act >= lo) & (act <= hi)))
    return r


# ------------------------------- post-processing -------------------------------
def finalize(bd, yh, ylo, yhi, cfg):
    """log-ratio -> RUL in time units, with causal smoothing of the predicted FAILURE time."""
    rul = bd.elapsed * np.exp(yh)
    tf = bd.ks + np.maximum(rul, 1.0)
    tfs = np.empty_like(tf, dtype=float)
    tfs[0] = tf[0]
    for i in range(1, len(tf)):
        tfs[i] = cfg.smooth * tf[i] + (1 - cfg.smooth) * tfs[i - 1]
    est = np.maximum(tfs - bd.ks, 1.0) * cfg.dt
    lo = np.minimum(bd.elapsed * np.exp(ylo), est / cfg.dt) * cfg.dt
    hi = np.maximum(bd.elapsed * np.exp(yhi), est / cfg.dt) * cfg.dt
    return est, lo, hi


def predict_bearing(ens, bd, cfg):
    yh, ylo, yhi = ens.predict(bd.X, bd.lr)
    return finalize(bd, yh, ylo, yhi, cfg)


def evaluate_bearing(bd, ens, cfg, const_y):
    T = bd.ks * cfg.dt
    act = (bd.fail - bd.ks) * cfg.dt
    est, lo, hi = predict_bearing(ens, bd, cfg)
    rows = {"ensemble": metrics(bd, T, act, est, lo, hi, cfg)}
    # baseline 1: constant ratio (no features at all) -> do the features add anything?
    cy = np.full(len(bd.ks), np.clip(const_y, LR_MIN, LR_MAX))
    rows["const_ratio"] = metrics(bd, T, act, finalize(bd, cy, cy, cy, cfg)[0], cfg=cfg)
    # baseline 2: each physical degradation model alone (valid points only)
    for j, mn in enumerate(["lin", "quad", "exp"]):
        e = np.where(np.isfinite(bd.lr[:, j]), bd.elapsed * np.exp(np.nan_to_num(bd.lr[:, j])) * cfg.dt, np.nan)
        m = metrics(bd, T, act, e, cfg=cfg)
        m["coverage"] = float(np.isfinite(e).mean())
        rows[f"phys_{mn}"] = m
    df = pd.DataFrame(dict(bearing=bd.name, file=bd.ks + 1, time=T, rul_actual=act, rul_ensemble=est,
                           rul_low=lo, rul_high=hi))
    return rows, df


# ------------------------------- validation schemes -------------------------------
def cross_validate(bearings, cfg, group_by="bearing", sanity=False, names=None):
    """group_by='bearing' : leave-one-bearing-out (cross-bearing learning)
       group_by='condition': leave-one-operating-condition-out (cross-condition transfer)
       sanity=True        : train on shuffled labels; scores must collapse, otherwise there is leakage."""
    key = (lambda b: b.name) if group_by == "bearing" else (lambda b: b.cond)
    groups = sorted({key(b) for b in bearings})
    if len(groups) < 2:
        raise ValueError(f"need at least 2 groups for {group_by} CV, found {groups}")
    res, preds, imps = [], [], []
    for g in groups:
        train = [b for b in bearings if key(b) != g]
        test = [b for b in bearings if key(b) == g]
        ens = EnsembleRUL(cfg).fit(train, shuffle=sanity)
        const_y = float(np.median(np.concatenate([b.y for b in train])))
        imps.append(ens.importance)
        print(f"[{group_by}-CV{' SANITY' if sanity else ''}] hold out {g}: "
              f"weights(ridge,rf,et,gbr,lin,quad,exp)={np.round(ens.weights, 2)}")
        for b in test:
            rows, df = evaluate_bearing(b, ens, cfg, const_y)
            for model, m in rows.items():
                res.append(dict(bearing=b.name, cond=b.cond, model=model, **m))
            preds.append(df)
    return pd.DataFrame(res), pd.concat(preds), np.mean(imps, axis=0)


def summarise(res):
    cols = [c for c in ["CRA", "Convergence", "MAE", "late_MAE", "bias", "interval_cover", "coverage"] if c in res]
    g = res.groupby("model")[cols]
    return pd.concat([g.mean().add_suffix("_mean"), g.std().add_suffix("_std")], axis=1).round(3)
