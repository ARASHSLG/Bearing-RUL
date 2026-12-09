"""
Stacked ensemble in log-ratio space.

Members (7):  Ridge, RandomForest, ExtraTrees, GradientBoosting(huber)   -> learned from other bearings
              linear / quadratic / exponential degradation models         -> physics, fitted on the bearing itself
Stacking weights come from leave-one-bearing-out predictions INSIDE the training set (non-negative least
squares), are normalised to sum 1 and shrunk toward equal weights.
"""
import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from .degradation_models import LR_MIN, LR_MAX

ML_NAMES = ["ridge", "rf", "et", "gbr"]
PHYS_NAMES = ["lin", "quad", "exp"]
MEMBERS = ML_NAMES + PHYS_NAMES


class EnsembleRUL:
    def __init__(self, cfg):
        self.cfg = cfg

    def _make(self):
        c = self.cfg
        return [
            make_pipeline(StandardScaler(), Ridge(alpha=30.0)),
            RandomForestRegressor(n_estimators=c.n_trees, max_depth=6, min_samples_leaf=8, max_features=0.4,
                                  n_jobs=-1, random_state=c.seed),
            ExtraTreesRegressor(n_estimators=c.n_trees, max_depth=7, min_samples_leaf=8, max_features=0.5,
                                n_jobs=-1, random_state=c.seed),
            GradientBoostingRegressor(loss="huber", n_estimators=150, max_depth=3, learning_rate=0.05,
                                      subsample=0.7, min_samples_leaf=8, random_state=c.seed),
        ]

    def _fit_ml(self, X, y, w):
        ms = self._make()
        ms[0].fit(X, y, ridge__sample_weight=w)
        for m in ms[1:]:
            m.fit(X, y, sample_weight=w)
        return ms

    @staticmethod
    def _members(ms, X, lr):
        P = np.column_stack([m.predict(X) for m in ms])
        fill = P.mean(axis=1, keepdims=True)
        phys = np.where(np.isfinite(lr), lr, fill)       # invalid physics fit -> neutral (mean of ML)
        phys = np.clip(phys, LR_MIN, np.log(10.0))        # RUL > 10x elapsed time is not credible
        return np.hstack([P, phys])

    def fit(self, bearings, shuffle=False):
        X = np.vstack([b.X for b in bearings]); y = np.concatenate([b.y for b in bearings])
        w = np.concatenate([b.w for b in bearings]); lr = np.vstack([b.lr for b in bearings])
        g = np.concatenate([[i] * len(b.y) for i, b in enumerate(bearings)])
        if shuffle:                                       # sanity check: destroy the label/feature link
            y = np.random.default_rng(self.cfg.seed).permutation(y)
        n_m = len(MEMBERS)
        weights = np.full(n_m, 1.0 / n_m)
        if len(bearings) >= 3:
            oof = np.zeros((len(y), n_m))
            for i in range(len(bearings)):
                tr, te = g != i, g == i
                oof[te] = self._members(self._fit_ml(X[tr], y[tr], w[tr]), X[te], lr[te])
            sw = np.sqrt(w)
            nn, _ = nnls(oof * sw[:, None], y * sw)
            if nn.sum() > 0:
                weights = (1 - self.cfg.shrink) * nn / nn.sum() + self.cfg.shrink / n_m
        self.models, self.weights = self._fit_ml(X, y, w), weights
        imps = [m.feature_importances_ for m in self.models[1:]]
        self.importance = np.mean(imps, axis=0)
        return self

    def predict(self, X, lr):
        """-> (y_hat, y_low, y_high) in log-ratio space (clipped)."""
        M = self._members(self.models, X, lr)
        yh = np.clip(M @ self.weights, LR_MIN, LR_MAX)
        ml = M[:, :len(ML_NAMES)]
        return yh, np.clip(ml.min(axis=1), LR_MIN, LR_MAX), np.clip(ml.max(axis=1), LR_MIN, LR_MAX)