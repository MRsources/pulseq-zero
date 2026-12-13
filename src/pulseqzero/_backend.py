"""numpy or torch, depending on the inputs.

torch is optional. A value can only be a tensor if torch was imported, so
torch is never imported here: `is_tensor` looks it up in `sys.modules`. A
sequence script that uses tensors has imported torch itself, and every
function then computes with torch, keeping autograd intact. Without tensors,
everything runs on numpy and torch does not need to be installed.
"""

import sys

import numpy as np


def is_tensor(x) -> bool:
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(x, torch.Tensor)


def any_tensor(*xs) -> bool:
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    tensor = torch.Tensor
    for x in xs:
        if isinstance(x, tensor):
            return True
        if isinstance(x, (list, tuple)) and any(isinstance(y, tensor) for y in x):
            return True
    return False


def detach_float(x) -> float:
    """A float of a number, numpy scalar or one-element tensor."""
    if is_tensor(x):
        return float(x.detach())
    return float(x)


class NumpyOps:
    """The array functions used by pulseq-zero, implemented with numpy."""

    @staticmethod
    def asarray(x, dtype=None):
        return np.asarray(x, dtype=np.float64 if dtype is float else dtype)

    @staticmethod
    def stack(xs, axis=0):
        return np.stack([np.asarray(x) for x in xs], axis=axis)

    @staticmethod
    def cat(xs, axis=0):
        return np.concatenate(xs, axis=axis)

    @staticmethod
    def sort(x):
        return np.sort(x)

    @staticmethod
    def searchsorted(xp, x):
        return np.searchsorted(xp, x, side="left")

    @staticmethod
    def clip(x, lo=None, hi=None):
        return np.clip(x, lo, hi)

    @staticmethod
    def where(cond, a, b):
        return np.where(cond, a, b)

    @staticmethod
    def norm(x):
        return np.linalg.norm(x)

    @staticmethod
    def eps(x) -> float:
        return float(np.finfo(np.asarray(x).dtype).eps)

    @staticmethod
    def zeros_like_shape(ref, shape):
        return np.zeros(shape, dtype=np.asarray(ref).dtype)

    @staticmethod
    def arange(n):
        return np.arange(n)

    sqrt = staticmethod(np.sqrt)
    dot = staticmethod(np.dot)
    cos = staticmethod(np.cos)
    sin = staticmethod(np.sin)
    diff = staticmethod(np.diff)
    all = staticmethod(np.all)


class TorchOps:
    """The same functions as `NumpyOps`, implemented with torch."""

    def __init__(self):
        import torch

        self.torch = torch
        self.sqrt = torch.sqrt
        self.dot = torch.dot
        self.cos = torch.cos
        self.sin = torch.sin
        self.diff = torch.diff
        self.all = torch.all

    def asarray(self, x, dtype=None):
        torch = self.torch
        return torch.as_tensor(x, dtype=torch.float64 if dtype is float else dtype)

    def stack(self, xs, axis=0):
        return self.torch.stack([self.torch.as_tensor(x) for x in xs], dim=axis)

    def cat(self, xs, axis=0):
        return self.torch.cat([self.torch.as_tensor(x) for x in xs], dim=axis)

    def sort(self, x):
        return self.torch.sort(x)[0]

    def searchsorted(self, xp, x):
        return self.torch.searchsorted(xp, x, right=False)

    def clip(self, x, lo=None, hi=None):
        return self.torch.clamp(x, min=lo, max=hi)

    def where(self, cond, a, b):
        return self.torch.where(cond, a, b)

    def norm(self, x):
        return self.torch.linalg.norm(x)

    def eps(self, x) -> float:
        return self.torch.finfo(x.dtype).eps

    def zeros_like_shape(self, ref, shape):
        return ref.new_zeros(shape)

    def arange(self, n):
        # float64 like numpy: an integer arange times a float is float32 in torch
        return self.torch.arange(n, dtype=self.torch.float64)


_NUMPY = NumpyOps()
_TORCH = None


def ops(*xs) -> NumpyOps | TorchOps:
    """torch if any argument is a tensor, numpy otherwise."""
    global _TORCH
    if any_tensor(*xs):
        if _TORCH is None:
            _TORCH = TorchOps()
        return _TORCH
    return _NUMPY
