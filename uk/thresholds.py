"""Calibration-positive order-statistic threshold used by the benchmark."""
import numpy as np

def review_cut(y, s, alpha):
    values = np.sort(s[y.max(1) == 1])
    k = int(np.floor(alpha * (len(values) + 1)))
    return float(values[k-1]) if k else 0.
