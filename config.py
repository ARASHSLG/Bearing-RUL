"""Central settings. Every value can be overridden from the command line (see main.py)."""
from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    # --- data ---
    col: Optional[int] = None      # signal column (None = auto: XJTU-SY -> 0 (horizontal), PRONOSTIA -> 4)
    fs: float = 25600.0            # sampling frequency in Hz (XJTU-SY: 25.6 kHz)
    dt: float = 1.0                # time between two files (XJTU-SY: 1 minute)
    threshold: float = 20.0        # reference level of max|amplitude| for "progress" (paper: 20 g)
    fail_mode: str = "end"         # how the failure file (the label) is defined:
                                   #   end         : last file of the folder (XJTU-SY runs were stopped at failure)
                                   #   persist     : first time the smoothed max stays >= threshold
                                   #   first-cross : first time the RAW max >= threshold (spike-sensitive)
    fail_persist: int = 3          # consecutive files for fail_mode=persist
    min_files: int = 10            # folders with fewer CSVs are not bearings
    # --- preprocessing ---
    baseline_n: int = 10           # first N files = healthy baseline of THIS bearing
    window: int = 5                # causal median window (smoothing)
    onset_sigma: float = 3.0       # onset = log-RMS above baseline mean + max(sigma*std, min_rise)
    onset_min_rise: float = 0.15   # at least ~16% rise in RMS, so a tiny drift is not called "onset"
    start_after: int = 10          # files after the onset before the first prediction
    max_rows: int = 150            # max prediction points per bearing (equal weight per bearing)
    fit_points: int = 120          # max points used by each degradation-model fit
    # --- model ---
    n_trees: int = 200
    late_weight: float = 2.0       # extra training weight for late-stage rows
    shrink: float = 0.5            # stacking weights are shrunk toward equal weights
    smooth: float = 0.3            # EMA on the predicted failure time (causal)
    seed: int = 0
    # --- io ---
    cache: str = ".rul_cache"
    out: str = "results"