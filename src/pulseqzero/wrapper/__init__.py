"""The meat of pulseq-zero: functions that mimic what's available in pypulseq
but internally store the inputs to forward them either to MR-zero or to
pypulseq. This allows pulseq-zero to provide functions like seq.write() where
the pulseq sequence is built on the fly, as well as seq.to_mr0() where the
sequence is converted to MR-zero while keeping the gradients intact."""

import math
import numpy as np


def _n(x):
    """Detach to numpy: None -> None, scalar -> float, array/tensor -> np.ndarray."""
    # Fast path for plain Python numbers, which are the most common input
    t = type(x)
    if t is float:
        return x
    if isinstance(x, float):  # numpy.float64
        return float(x)
    if t is int:
        return float(x)
    if x is None:
        return None
    if hasattr(x, "detach"):
        # Fast path for one-element tensors, same shapes as the check below
        if x.dim() == 0 or (x.dim() == 1 and x.shape[0] == 1):
            return float(x.item())
        x = x.detach().cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    arr = np.asarray(x)
    if arr.shape == () or (arr.ndim == 1 and arr.shape[0] == 1):
        return float(arr.item())
    return arr

def _r(x, raster):
    """Ceil to raster_time"""
    if type(x) is float:
        # Fast path, same result as below: np.round(decimals=4) multiplies by
        # 1e4, rounds half to even (like Python's round) and divides by 1e4
        return math.ceil(round(x / raster * 1e4) / 1e4) * raster
    result = np.ceil(np.round(x / raster, decimals=4), dtype=np.float64) * raster
    if np.isscalar(x):
        return float(result)
    return result

