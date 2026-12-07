"""Pulseq-zero: differentiable PyPulseq sequences for MR-zero.

A drop-in replacement for pypulseq (``import pulseqzero as pp``): sequence
scripts run unmodified, but every call is recorded into an intermediate,
differentiable event graph instead of pypulseq's native objects. From that
graph, ``seq.write()`` / ``seq.plot()`` reconstruct a real pypulseq
``Sequence`` on demand, and ``seq.to_mr0()`` builds an ``MRzeroCore.Sequence``
directly from the live torch tensors - so gradients from any
``requires_grad=True`` sequence parameter flow through PDG simulation and back
via backpropagation, without ever leaving the tensor graph.

See the README for usage and the differentiability contract, and Endres &
Zaiss, "Pulseq-zero: PyPulseq sequence scripts in a differentiable
optimization loop" (ISMRM 2025, abstract/abstract.md) for the underlying idea.
"""

# Imports are interleaved with __version__ / numpy-patch / __all__ setup below,
# so module-level imports don't all sit at the top of the file - intentional.
# ruff: noqa: E402

# We mimic the version of the installed pypulseq in case users rely on it
import importlib.metadata
__version__ = importlib.metadata.version("pypulseq")

import numpy

# some package version combinations rely on these types which were removed;
# only patch them in if the installed numpy doesn't already provide them
if not hasattr(numpy, "complex"):
    numpy.complex = numpy.complex128  # ty: ignore[unresolved-attribute]
if not hasattr(numpy, "float"):
    numpy.float = numpy.float64  # ty: ignore[unresolved-attribute]
if not hasattr(numpy, "int"):
    numpy.int = numpy.int_  # ty: ignore[unresolved-attribute]
if not hasattr(numpy, "bool"):
    numpy.bool = numpy.bool_

__all__ = [
    "Opts",
    "Sequence",
    "SigpyPulseOpts",
    "add_gradients",
    "align",
    "calc_SAR",
    "calc_adc_segments",
    "calc_duration",
    "calc_ramp",
    "calc_rf_bandwidth",
    "calc_rf_center",
    "ceil",
    "disable_trace",
    "enable_trace",
    "eps",
    "floor",
    "get_supported_labels",
    "get_supported_rf_uses",
    "make_adc",
    "make_adiabatic_pulse",
    "make_arbitrary_grad",
    "make_arbitrary_rf",
    "make_block_pulse",
    "make_delay",
    "make_digital_output_pulse",
    "make_extended_trapezoid",
    "make_extended_trapezoid_area",
    "make_gauss_pulse",
    "make_label",
    "make_rf_shim",
    "make_sinc_pulse",
    "make_slr",
    "make_sms",
    "make_soft_delay",
    "make_trapezoid",
    "make_trigger",
    "points_to_waveform",
    "rotate",
    "round",
    "round_half_up",
    "scale_grad",
    "sigpy_n_seq",
    "split_gradient",
    "split_gradient_at",
    "traj_to_grad",
]

# Re-exports that only exist in newer pulseq versions
try:
    from pypulseq import calc_adc_segments
except ImportError:
    pass

# does not need to be differentiable, use directly from pypulseq
from pypulseq import Opts, eps, get_supported_labels
from pypulseq.supported_labels_rf_use import get_supported_rf_uses
Opts.default = Opts()

# differentiable math helper functions
from .math import ceil, floor, round, round_half_up

from .wrapper.helpers import (
    calc_duration,
    calc_rf_bandwidth,
    calc_rf_center,
    align,
    traj_to_grad,
)
from .wrapper.calc_ramp import calc_ramp
from .wrapper.make_basic import (
    make_adc,
    make_delay,
    make_trigger,
    make_digital_output_pulse,
    make_label,
    make_rf_shim,
    make_soft_delay,
)
from .wrapper.make_pulse import (
    make_block_pulse,
    make_gauss_pulse,
    make_sinc_pulse,
    make_arbitrary_rf,
)
from .wrapper.make_grad import (
    make_trapezoid,
    make_arbitrary_grad,
    make_extended_trapezoid,
    make_extended_trapezoid_area,
)
from .wrapper.grad_funcs import (
    scale_grad,
    points_to_waveform,
    rotate,
    split_gradient,
    split_gradient_at,
    add_gradients,
)
from .wrapper.sequence import Sequence

# No pulseq-zero support (documented), calling will raise NotImplementedError.
from .not_implemented import (
    calc_SAR,
    enable_trace,
    disable_trace,
    SigpyPulseOpts,
    sigpy_n_seq,
    make_adiabatic_pulse,
    make_slr,
    make_sms,
)
