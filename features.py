"""
Dimensionless trajectory features (behaviour, not timing).

Nothing here uses an absolute duration, an absolute rate, the total life, the onset time or a fixed
curve parameter of another bearing. Every quantity is expressed relative to the bearing's OWN healthy
baseline, its OWN elapsed degradation time or the (standard) failure threshold.

Target:  y = log( RUL / elapsed ),  elapsed = time since the self-detected onset.
Prediction: RUL = elapsed * exp(y_hat)   -> the ML models only learn *how far through its degradation
path* a bearing looks (a dimensionless life-fraction), not how many minutes are left.
"""
import numpy as np

from .data_io import FEATS, IDX
from .preprocess import I_MAX, I_RMS
from .degradation_models import fit_all, MODELS

I_KURT = IDX["kurt"]
LOW_BANDS = [IDX[f"band{i}"] for i in range(3)]
HIGH_BANDS = [IDX[f"band{i}"] for i in range(3, 6)]

EXTRA = ["progress", "rel_slope", "accel", "newmax_frac", "roughness", "kurt_peak_ratio",
         "spec_shift", "drawdown"]
PHYS = [f"{m}_{s}" for m in MODELS for s in ("lr", "valid", "rmse")] + \
       ["exp_b", "exp_c", "quad_g", "lin_b", "lr_std", "lr_min", "lr_max", "n_valid"]
FEATURE_NAMES = [f"z_{n}" for n in FEATS] + EXTRA + PHYS


def _slope(a):
    return float(np.polyfit(np.arange(len(a)), a, 1)[0]) if len(a) >= 2 else 0.0


def build_features(bd, cfg):
    thr, B = cfg.threshold, bd.Bmax
    mx_s = bd.Fs[:, I_MAX]
    logB = np.log(B)
    P = np.clip((np.log(mx_s + 1e-12) - logB) / (np.log(thr) - logB), 0.0, 1.5)   # progress to threshold
    cm = np.maximum.accumulate(P)
    log_rms = np.log(bd.Fs[:, I_RMS] + 1e-12)
    kurt = bd.Fs[:, I_KURT]
    Kb = float(np.median(kurt[:cfg.baseline_n]))

    X, LR, elapsed, Pk = [], [], [], []
    for k in bd.ks:
        since = k - bd.anchor
        if since <= 0:
            continue
        m = int(max(3, min(10, since // 2)))
        s_rec = _slope(P[k - m + 1:k + 1])
        s_prev = _slope(P[max(0, k - 2 * m + 1):k - m + 1])
        rel_slope = s_rec * since                                    # progress gained per own duration
        accel = (s_rec - s_prev) / (abs(s_rec) + abs(s_prev) + 1e-6)
        newmax = float(np.mean(P[k - m + 1:k + 1] >= cm[k - m + 1:k + 1] - 1e-12))
        d = np.diff(log_rms[k - m:k + 1])
        rough = float(np.clip(d.std() / (abs(d.mean()) + 1e-3), 0, 20))
        peak = kurt[bd.anchor:k + 1].max()
        kratio = float(np.clip((kurt[k] - Kb) / (peak - Kb + 1e-6), -1, 1.5))
        shift = float(bd.Zs[k, HIGH_BANDS].mean() - bd.Zs[k, LOW_BANDS].mean())
        draw = float(cm[k] - P[k])

        idx = np.unique(np.linspace(bd.anchor, k, min(cfg.fit_points, since)).astype(int))
        x = (idx - bd.anchor) / max(k - bd.anchor, 1)
        y = (mx_s[idx] - B) / (thr - B)
        fits = fit_all(x, y)

        lrs = np.array([fits[mn][0] for mn in MODELS])
        valid = np.isfinite(lrs)
        fill = float(np.median(lrs[valid])) if valid.any() else 0.0
        phys = []
        for mn, v in zip(MODELS, lrs):
            phys += [v if np.isfinite(v) else fill, float(np.isfinite(v)), fits[mn][1]]
        e_b, e_c = fits["exp"][2]
        phys += [np.clip(e_b, 0, 30), np.clip(e_c, -1, 1), np.clip(fits["quad"][2][0], -20, 20),
                 np.clip(fits["lin"][2][0], -5, 20),
                 float(lrs[valid].std()) if valid.sum() > 1 else 0.0,
                 float(lrs[valid].min()) if valid.any() else fill,
                 float(lrs[valid].max()) if valid.any() else fill, float(valid.sum())]
        X.append(np.concatenate([bd.Zs[k], [P[k], rel_slope, accel, newmax, rough, kratio, shift, draw], phys]))
        LR.append(lrs)
        elapsed.append(since)
        Pk.append(P[k])

    bd.X, bd.lr = np.array(X), np.array(LR)
    bd.elapsed, bd.P = np.array(elapsed, float), np.array(Pk)
    bd.y = np.log((bd.fail - bd.ks) / bd.elapsed)                           # dimensionless target
    w = 1.0 + cfg.late_weight * np.clip(bd.P, 0, 1)                         # emphasise late stage
    bd.w = w / w.sum()                                                      # every bearing weighs 1
    bd.feat_names = FEATURE_NAMES
    return bd
