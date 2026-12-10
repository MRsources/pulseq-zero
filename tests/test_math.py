"""The differentiable rounding helpers ``pp.round``, ``pp.ceil``, ``pp.floor``."""

import pytest
import torch

import pulseqzero as pp


@pytest.mark.parametrize("fn, expected", [(pp.round, 2), (pp.ceil, 3), (pp.floor, 2)])
def test_python_numbers(fn, expected):
    # Python ints and floats take the non-autograd path (pp.round used to recurse).
    assert fn(3) == 3
    assert fn(2.4) == expected


@pytest.mark.parametrize("fn", [pp.round, pp.ceil, pp.floor])
def test_straight_through(fn):
    x = torch.tensor(1.3, requires_grad=True)
    y = fn(3 * x)
    y.backward()
    assert x.grad == 3
