"""Shapes of RF pulses.

An `RfPulse` stores the parameters its waveform is generated from in
`rf.waveform` instead of the waveform itself (not `rf.shape`, which numpy and
user code read as an array shape). The shape classes are frozen dataclasses:
they compare by value and can be used as keys of cached functions, so
everything that needs the samples generates each distinct waveform once
(see `sample_shape`).

`sample` generates the waveform without pypulseq, matching pypulseq 1.5.0
(post2). `to_pulseq` builds the matching pypulseq pulse for plotting etc. The
time-dependent and differentiable parameters (flip angle, delay, duration,
offsets) are taken from the `RfPulse`, not from the shape.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import cache, lru_cache
from types import SimpleNamespace
from typing import TYPE_CHECKING
import inspect as _inspect
import numpy as np

from .opts import Opts, to_pypulseq_opts
from .wrapper import _n, _r

if TYPE_CHECKING:
    from .events import RfPulse


# pypulseq is only imported to convert pulses (to_pulseq), not to build them.
@cache
def _pp():
    """pypulseq and the features of the installed version."""
    from ._imports import pypulseq as import_pypulseq

    pypulseq = import_pypulseq()

    arb_params = _inspect.signature(pypulseq.make_arbitrary_rf).parameters
    return SimpleNamespace(
        pp=pypulseq,
        # pypulseq 1.5+ added freq_ppm / phase_ppm to all pulse factories
        has_ppm="freq_ppm" in _inspect.signature(pypulseq.make_block_pulse).parameters,
        # pypulseq 1.5+ added center and no_signal_scaling to make_arbitrary_rf
        arb_has_center="center" in arb_params,
        arb_has_no_signal_scaling="no_signal_scaling" in arb_params,
        # Martin's pTx pypulseq takes a shim array
        ptx=hasattr(pypulseq, "set_tx_mode"),
    )


def _pulse_args(rf: RfPulse, system: Opts) -> dict:
    """Arguments shared by all pypulseq pulse factories, taken from the pulse."""
    pp = _pp()
    return dict(
        flip_angle=_n(rf.flip_angle),
        delay=_r(_n(rf.delay), system.rf_raster_time),
        freq_offset=_n(rf.freq_offset),
        phase_offset=_n(rf.phase_offset),
        system=to_pypulseq_opts(system),
        use=rf.use,
        **({"freq_ppm": _n(rf.freq_ppm), "phase_ppm": _n(rf.phase_ppm)} if pp.has_ppm else {}),
        **({"shim_array": rf.shim_array} if pp.ptx else {}),
    )


# Gradients are constructed separately by pulseq-zero, these disable them
_NO_GRADIENT = dict(max_grad=0.0, max_slew=0.0, return_gz=False, slice_thickness=0.0)


@dataclass(frozen=True)
class BlockShape:
    def sample(self, duration: float, rf_raster: float) -> tuple[np.ndarray, np.ndarray]:
        # pypulseq 1.5: only two samples, at the start and the end of the pulse
        n_samples = round(duration / rf_raster)
        times = np.array([0, n_samples]) * rf_raster
        return times, np.full(2, 1 / duration)

    def to_pulseq(self, rf: RfPulse, system: Opts) -> SimpleNamespace:
        return _pp().pp.make_block_pulse(
            duration=_r(_n(rf.shape_dur), system.rf_raster_time),
            bandwidth=None,
            time_bw_product=None,
            **_pulse_args(rf, system),
        )


@dataclass(frozen=True)
class GaussShape:
    apodization: float
    bandwidth: float
    center_pos: float
    dwell: float
    time_bw_product: float

    def sample(self, duration: float, rf_raster: float) -> tuple[np.ndarray, np.ndarray]:
        bandwidth = self.bandwidth or self.time_bw_product / duration
        return _sample_windowed(
            lambda tt: np.exp(-np.pi * np.square(bandwidth * tt)),
            duration, _r(self.dwell, rf_raster) or rf_raster,
            self.center_pos, self.apodization,
        )

    def to_pulseq(self, rf: RfPulse, system: Opts) -> SimpleNamespace:
        return _pp().pp.make_gauss_pulse(
            apodization=self.apodization,
            bandwidth=self.bandwidth,
            center_pos=self.center_pos,
            dwell=_r(self.dwell, system.rf_raster_time),
            duration=_r(_n(rf.shape_dur), system.rf_raster_time),
            time_bw_product=self.time_bw_product,
            **_NO_GRADIENT,
            **_pulse_args(rf, system),
        )


@dataclass(frozen=True)
class SincShape:
    apodization: float
    center_pos: float
    dwell: float
    time_bw_product: float

    def sample(self, duration: float, rf_raster: float) -> tuple[np.ndarray, np.ndarray]:
        bandwidth = self.time_bw_product / duration
        return _sample_windowed(
            lambda tt: np.sinc(bandwidth * tt),
            duration, _r(self.dwell, rf_raster) or rf_raster,
            self.center_pos, self.apodization,
        )

    def to_pulseq(self, rf: RfPulse, system: Opts) -> SimpleNamespace:
        return _pp().pp.make_sinc_pulse(
            apodization=self.apodization,
            center_pos=self.center_pos,
            dwell=_r(self.dwell, system.rf_raster_time),
            duration=_r(_n(rf.shape_dur), system.rf_raster_time),
            time_bw_product=self.time_bw_product,
            **_NO_GRADIENT,
            **_pulse_args(rf, system),
        )


@dataclass(frozen=True)
class ArbitraryShape:
    signal: tuple[float, ...]  # already scaled, a tuple to stay hashable
    dwell: float
    center: float

    def sample(self, duration: float, rf_raster: float) -> tuple[np.ndarray, np.ndarray]:
        # The duration is given by the samples, the argument is ignored
        dwell = _r(self.dwell, rf_raster) or rf_raster
        signal = np.asarray(self.signal)
        times = (np.arange(1, len(signal) + 1) - 0.5) * dwell
        return times, signal

    def to_pulseq(self, rf: RfPulse, system: Opts) -> SimpleNamespace:
        pp = _pp()
        return pp.pp.make_arbitrary_rf(
            signal=np.asarray(self.signal),
            bandwidth=0.0,  # for grads only
            dwell=_r(self.dwell, system.rf_raster_time),
            time_bw_product=0.0,  # for grads only
            **({"no_signal_scaling": True} if pp.arb_has_no_signal_scaling else {}),
            **({"center": self.center} if pp.arb_has_center else {}),
            **_NO_GRADIENT,
            **_pulse_args(rf, system),
        )


def _sample_windowed(
    kernel, duration: float, dwell: float, center_pos: float, apodization: float
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss and sinc pulses of pypulseq 1.5: an apodized kernel, sampled at
    the dwell centers and normalized to a flip angle of 2*pi."""
    n_samples = round(duration / dwell)
    times = (np.arange(1, n_samples + 1) - 0.5) * dwell
    tt = times - duration * center_pos
    window = 1 - apodization + apodization * np.cos(2 * np.pi * tt / duration)
    signal = window * kernel(tt)
    flip = np.sum(signal) * dwell * 2 * np.pi
    signal = signal * (2 * np.pi) / flip
    # pypulseq replaces -0.0 with 0.0, adding 0.0 does the same
    return times, signal + 0.0


RfShape = BlockShape | GaussShape | SincShape | ArbitraryShape


@lru_cache(maxsize=256)
def sample_shape(
    shape: RfShape, duration: float, rf_raster: float
) -> tuple[np.ndarray, np.ndarray]:
    """Sample times and amplitudes of an RF shape, cached for all users (e.g.
    `to_mr0()`).

    The samples only depend on the shape parameters, the shape duration and the
    RF raster - not on the flip angle, delay or offsets of a pulse - so these
    are the arguments and the cache key. Block, gauss and sinc shapes are
    sampled for a flip angle of 2*pi, which normalizes their integral to 1;
    scale by ``flip_angle / (2 * pi)`` to get the pulse. Arbitrary shapes keep
    their absolute samples (they ignore the flip angle, see `ArbitraryShape`).

    Returns
    -------
    times : np.ndarray
        Sample times [s], relative to the shape start (without delay)
    signal : np.ndarray
        Samples [Hz], real (complex only for complex arbitrary shapes)

    Both arrays are shared by all callers through the cache and read-only.
    The duration is rastered first, like `to_pulseq` does.
    """
    times, signal = shape.sample(_r(float(duration), rf_raster), rf_raster)
    times = np.array(times, dtype=np.float64)
    signal = np.array(signal)
    times.flags.writeable = False
    signal.flags.writeable = False
    return times, signal
