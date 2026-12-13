"""Differentiable rounding and interpolation.

Tensors are handled with torch (straight-through gradients), everything else
with numpy / math. torch is only imported once a tensor is passed.
"""

from __future__ import annotations
import builtins
import math
from functools import cache
from typing import TYPE_CHECKING, overload

import numpy as np

from ._backend import is_tensor, ops

if TYPE_CHECKING:
    import torch


@cache
def _autograd_functions():
    """torch.autograd.Functions for ceil / floor / round that pass the gradient
    through unchanged (identity in the backward pass)."""
    import torch

    def make(op):
        class Rounding(torch.autograd.Function):
            @staticmethod
            def forward(x):
                return op(x)

            @staticmethod
            def setup_context(ctx, inputs, output):
                pass

            @staticmethod
            def backward(ctx, *grad_outputs):
                return grad_outputs

        return Rounding

    return make(torch.ceil), make(torch.floor), make(torch.round)


@overload
def ceil(x: int) -> int: ...
@overload
def ceil(x: float) -> float: ...
@overload
def ceil(x: torch.Tensor) -> torch.Tensor: ...
def ceil(x: int | float | torch.Tensor) -> int | float | torch.Tensor:
    """Differentiable version of torch.ceil.
    For gradient calculation, this mimicks the identity function."""
    if isinstance(x, int):
        return x
    elif isinstance(x, float):
        return math.ceil(x)
    if is_tensor(x):
        return _autograd_functions()[0].apply(x)
    return np.ceil(x)


@overload
def floor(x: int) -> int: ...
@overload
def floor(x: float) -> float: ...
@overload
def floor(x: torch.Tensor) -> torch.Tensor: ...
def floor(x: int | float | torch.Tensor) -> int | float | torch.Tensor:
    """Differentiable version of torch.floor.
    For gradient calculation, this mimicks the identity function."""
    if isinstance(x, int):
        return x
    elif isinstance(x, float):
        return math.floor(x)
    if is_tensor(x):
        return _autograd_functions()[1].apply(x)
    return np.floor(x)


@overload
def round(x: int) -> int: ...
@overload
def round(x: float) -> float: ...
@overload
def round(x: torch.Tensor) -> torch.Tensor: ...
def round(x: int | float | torch.Tensor) -> int | float | torch.Tensor:
    """Differentiable version of torch.round.
    For gradient calculation, this mimicks the identity function."""
    if isinstance(x, int):
        return x
    elif isinstance(x, float):
        return builtins.round(x)
    if is_tensor(x):
        return _autograd_functions()[2].apply(x)
    return np.round(x)


def interp(x, xp, fp, left=None, right=None, tol=None):
    """Autograd-compatible 1D linear interpolation, mirroring numpy.interp.

    Linear within ``[xp[0], xp[-1]]``; outside it returns ``left`` (for
    ``x < xp[0]``) and ``right`` (for ``x > xp[-1]``), defaulting to the edge
    values ``fp[0]`` / ``fp[-1]`` like numpy. Pass ``left=right=0`` to zero-fill
    (a gradient that is not playing outside its support).

    ``tol`` is the slack on the support test (beyond numpy): the default few-ULP
    slack lets a query landing exactly on a boundary survive float rounding (e.g.
    when ``xp`` and ``x`` are computed in different dtypes); pass ``tol=0`` for a
    strict boundary when the query grid is built from the exact ``xp``.

    Differentiable in x, xp and fp if any of them is a tensor (the result is
    a tensor then, a numpy array otherwise). ``xp`` must be sorted ascending.
    """
    xs = ops(x, xp, fp)
    x, xp, fp = xs.asarray(x), xs.asarray(xp), xs.asarray(fp)
    xp = xp.to(x.dtype) if is_tensor(xp) else xp.astype(np.result_type(x.dtype, np.float64))
    m = xs.diff(fp) / xs.diff(xp)  # slope
    b = fp[:-1] - m * xp[:-1]  # offset

    idx = xs.clip(xs.searchsorted(xp, x) - 1, 0, len(xp) - 2)
    y = m[idx] * x + b[idx]

    if tol is None:
        tol = 8 * xs.eps(x) * abs(xp).max()  # << raster, >> noise
    left = fp[0] if left is None else left
    right = fp[-1] if right is None else right
    y = xs.where(x < xp[0] - tol, xs.asarray(left, dtype=y.dtype), y)
    y = xs.where(x > xp[-1] + tol, xs.asarray(right, dtype=y.dtype), y)
    return y


def round_half_up(n, decimals=0):
    """Differentiable version of rouding (avoiding banker's rounding).
    
    BUG: will strip signs - same as pypulseq impl!
    """
    # Pass trhough on backwards pass - using pulseq-zeros floor impl
    multiplier = 10 ** decimals
    return floor(abs(n) * multiplier + 0.5) / multiplier
