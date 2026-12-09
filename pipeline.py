"""Glue: folders -> BearingData with features."""
from .data_io import find_bearings, load_raw_features
from .preprocess import prepare
from .features import build_features


def load_bearings(root, cfg):
    out = []
    for name, files in find_bearings(root, cfg.min_files).items():
        print(f"[load] {name}: {len(files)} files")
        F = load_raw_features(name, files, cfg)
        bd = prepare(name, F, cfg)
        if bd is None:
            continue
        build_features(bd, cfg)
        print(f"   failure at file {bd.fail + 1}, onset at file {bd.anchor + 1}, {len(bd.ks)} prediction points")
        out.append(bd)
    return out
