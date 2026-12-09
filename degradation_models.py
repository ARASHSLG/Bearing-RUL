"""
Mathematical degradation models fitted to the bearing's OWN history (never transferred as numbers).

Coordinates are dimensionless:
    x in [0, 1]   time since the self-detected onset, divided by the elapsed duration (x = 1 is "now")
    y             (max|amp| - healthy level) / (threshold - healthy level)   -> y = 1 means failure
A model's extrapolated hit time x* gives the RUL as a RATIO of the elapsed duration:  RUL = (x* - 1) * elapsed.
We return log of that ratio, so no absolute time scale ever enters.
"""
import warnings
import numpy as np
from scipy.optimize import least_squares

LR_MIN, LR_MAX = np.log(0.01), np.log(150.0)


def _to_lr(xs):
    if xs is None or not np.isfinite(xs):
        return np.nan
    return float(np.clip(np.log(max(xs - 1.0, 0.01)), LR_MIN, LR_MAX))


def fit_linear(x, y):
    b, a = np.polyfit(x, y, 1)
    rmse = float(np.sqrt(np.mean((y - (a + b * x)) ** 2)))
    return _to_lr((1 - a) / b if b > 1e-6 else np.nan), rmse, [b]


def fit_quadratic(x, y):
    g, b, a = np.polyfit(x, y, 2)
    rmse = float(np.sqrt(np.mean((y - np.polyval([g, b, a], x)) ** 2)))
    xs = np.nan
    if abs(g) < 1e-9:
        xs = (1 - a) / b if b > 1e-6 else np.nan
    else:
        r = np.roots([g, b, a - 1.0])
        r = r[np.isreal(r)].real
        r = [v for v in r if v >= 0 and 2 * g * v + b > 1e-6]      # first rising crossing of y = 1
        xs = min(r) if r else np.nan
    return _to_lr(xs), rmse, [g]


def fit_exponential(x, y):
    try:
        sol = least_squares(lambda p: p[0] * np.exp(p[1] * x) + p[2] - y, [0.1, 3.0, min(y.min(), 0.5)],
                            bounds=([1e-6, 0.05, -1.0], [50.0, 30.0, 1.0]), loss="soft_l1", f_scale=0.1)
    except Exception:
        return np.nan, 1.0, [0.0, 0.0]
    a, b, c = sol.x
    rmse = float(np.sqrt(np.mean((a * np.exp(b * x) + c - y) ** 2)))
    xs = np.log((1 - c) / a) / b if (1 - c) / a > 0 else np.nan
    return _to_lr(xs), rmse, [b, c]


MODELS = {"lin": fit_linear, "quad": fit_quadratic, "exp": fit_exponential}   # add more here


def fit_all(x, y):
    """-> {name: (log_ratio_or_nan, rmse, [shape params])}"""
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, fn in MODELS.items():
            try:
                out[name] = fn(x, y)
            except Exception:
                out[name] = (np.nan, 1.0, [0.0] * (2 if name == "exp" else 1))
    return out
