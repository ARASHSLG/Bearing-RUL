"""
Command line entry point.

  Cross-validation (honest evaluation; every bearing is tested by a model that never saw it):
      python -m rul_ml.main cv  --train-dir data/all_bearings
      python -m rul_ml.main cv  --train-dir data/all_bearings --group condition   # cross-condition
      python -m rul_ml.main cv  --train-dir data/all_bearings --sanity            # shuffled-label leak check
  Fixed split:
      python -m rul_ml.main fit --train-dir data/train --test-dir data/test
Run from the folder that CONTAINS the rul_ml package.
"""
import argparse
from dataclasses import fields
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from .config import Config
from .pipeline import load_bearings
from .models import EnsembleRUL
from .features import FEATURE_NAMES
from .evaluate import cross_validate, summarise, evaluate_bearing


def plot(df, name, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4))
        plt.fill_between(df.time, df.rul_low, df.rul_high, alpha=0.2, label="member range")
        plt.plot(df.time, df.rul_actual, "k:", label="actual")
        plt.plot(df.time, df.rul_ensemble, "r-", label="ensemble")
        plt.xlabel("time"); plt.ylabel("RUL"); plt.title(name); plt.legend(); plt.tight_layout()
        plt.savefig(Path(out) / f"{name.replace('/', '_').replace(chr(92), '_')}_rul.png", dpi=120)
        plt.close()
    except ImportError:
        pass


def report(res, preds, imp, out, tag, cfg):
    Path(out).mkdir(parents=True, exist_ok=True)
    res.to_csv(Path(out) / f"{tag}_per_bearing.csv", index=False)
    preds.to_csv(Path(out) / f"{tag}_predictions.csv", index=False)
    pd.Series(imp, index=FEATURE_NAMES).sort_values(ascending=False).to_csv(
        Path(out) / f"{tag}_feature_importance.csv", header=["importance"])
    for name, df in preds.groupby("bearing"):
        plot(df, f"{tag}_{name}", out)
    pd.set_option("display.width", 220)
    print(f"\n=== {tag}: ensemble per bearing ===")
    print(res[res.model == "ensemble"].drop(columns="model").round(3).to_string(index=False))
    print(f"\n=== {tag}: mean/std over bearings (ensemble vs baselines) ===")
    print(summarise(res).to_string())
    print("\ntop features:", ", ".join(pd.Series(imp, index=FEATURE_NAMES).sort_values(ascending=False).index[:10]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv", "fit"])
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--test-dir")
    ap.add_argument("--group", default="bearing", choices=["bearing", "condition"])
    ap.add_argument("--sanity", action="store_true")
    d = Config()
    for f in fields(Config):
        v = getattr(d, f.name)
        if f.name == "col":
            ap.add_argument("--col", type=int, default=None)
        else:
            ap.add_argument("--" + f.name.replace("_", "-"), type=type(v), default=v)
    a = ap.parse_args()
    cfg = Config(**{f.name: getattr(a, f.name) for f in fields(Config)})

    train = load_bearings(a.train_dir, cfg)
    if not train:
        raise SystemExit("no usable bearings found")
    if a.mode == "cv":
        res, preds, imp = cross_validate(train, cfg, a.group, a.sanity)
        report(res, preds, imp, cfg.out, f"cv_{a.group}{'_sanity' if a.sanity else ''}", cfg)
    else:
        if not a.test_dir:
            raise SystemExit("--test-dir is required for mode 'fit'")
        test = load_bearings(a.test_dir, cfg)
        ens = EnsembleRUL(cfg).fit(train)
        Path(cfg.out).mkdir(parents=True, exist_ok=True)
        joblib.dump(ens, Path(cfg.out) / "ensemble.joblib")
        const_y = float(np.median(np.concatenate([b.y for b in train])))
        res, preds = [], []
        for b in test:
            rows, df = evaluate_bearing(b, ens, cfg, const_y)
            res += [dict(bearing=b.name, cond=b.cond, model=m, **v) for m, v in rows.items()]
            preds.append(df)
        report(pd.DataFrame(res), pd.concat(preds), ens.importance, cfg.out, "fit", cfg)


if __name__ == "__main__":
    main()
