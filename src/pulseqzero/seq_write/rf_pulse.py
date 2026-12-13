"""
An RfPulse becomes one [RF] row: SeqFileRfPulse. Its shapes are referenced
by id; the shape library holds SeqFileMagShape / SeqFilePhaseShape /
SeqFileRfTimeShape markers that all point to a CachedRfSignal - the sampled
waveform, analyzed once per distinct (shape, duration) thanks to the
rf_signal_cache.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from functools import cached_property
import numpy as np
from . import common
from ..wrapper import _n, _r
from ..rf_shapes import ArbitraryShape, RfShape, sample_shape
from ..events import RfPulse
from ..opts import Opts


@dataclass(frozen=True)
class CachedRfSignal:
    """Samples of an RF waveform, independent of flip angle and offsets.

    Block, gauss and sinc pulses are sampled for a flip angle of 2*pi, which
    normalizes them to an integral of 1; the actual flip angle only scales the
    amplitude. Arbitrary pulses store their samples already scaled (pulseq-zero
    passes ``no_signal_scaling``), so they are used as they are.
    """

    shape: RfShape
    duration: float  # rastered
    system: Opts = field(compare=False, repr=False)

    @property
    def is_scaled_by_flip_angle(self) -> bool:
        return not isinstance(self.shape, ArbitraryShape)

    @cached_property
    def _samples(self) -> tuple[np.ndarray, np.ndarray]:
        return sample_shape(self.shape, self.duration, self.system.rf_raster_time)

    @cached_property
    def samples(self) -> np.ndarray:
        """Complex samples [Hz]"""
        return _read_only(np.asarray(self._samples[1], dtype=np.complex128))

    @cached_property
    def mag_samples(self) -> np.ndarray:
        """Magnitude, normalized to a maximum of 1"""
        mag = np.abs(self.samples)
        return _read_only(mag / self.peak if self.peak > 0 else mag)

    @cached_property
    def phase_samples(self) -> np.ndarray:
        """Phase in [0, 1), as fraction of 2*pi"""
        phase = np.angle(self.samples) / (2 * np.pi)
        return _read_only(np.where(phase < 0, phase + 1, phase))

    @property
    def sample_times(self) -> np.ndarray:
        """Sample times [s], relative to the pulse start (without delay)"""
        return self._samples[0]

    @cached_property
    def shape_dur(self) -> float:
        """Duration of the sampled shape [s], as pypulseq defines it"""
        # Block pulses are sampled at start and end, all others at the centers
        # of their dwell times, so the first sample is 0 or half a dwell time
        return float(self.sample_times[0] + self.sample_times[-1])

    @cached_property
    def has_default_time_shape(self) -> bool:
        """Samples at (i + 0.5) * rf_raster: written as time_shape_id 0"""
        raster = self.system.rf_raster_time
        default = (np.arange(len(self.sample_times)) + 0.5) * raster
        return bool(np.allclose(self.sample_times, default, rtol=0, atol=1e-3 * raster))

    @cached_property
    def peak(self) -> float:
        return float(np.max(np.abs(self.samples)))

    @cached_property
    def is_mag_const(self) -> bool:
        return bool(np.all(self.mag_samples == self.mag_samples[0]))

    @cached_property
    def phase_as_const(self) -> float | None:
        """The phase if it is the same for all samples, otherwise None"""
        if np.all(self.phase_samples == self.phase_samples[0]):
            return float(self.phase_samples[0])
        return None


# The shape markers define their own __eq__ / __hash__ through _key, so that
# shapes with equal samples but different parameters are deduplicated - e.g.
# the magnitude of all block pulses with the same number of samples.


@dataclass(frozen=True, eq=False)
class SeqFileMagShape:
    signal: CachedRfSignal

    @property
    def _key(self) -> tuple:
        if self.signal.is_mag_const:
            return ("const", len(self.signal.samples))
        return ("signal", self.signal)

    @property
    def samples(self) -> np.ndarray:
        return self.signal.mag_samples

    def __eq__(self, other) -> bool:
        return type(other) is SeqFileMagShape and self._key == other._key

    def __hash__(self) -> int:
        return hash((SeqFileMagShape, self._key))


@dataclass(frozen=True, eq=False)
class SeqFilePhaseShape:
    signal: CachedRfSignal
    negate: bool  # a negative flip angle adds pi to the phase

    @property
    def _key(self) -> tuple:
        phase = self.signal.phase_as_const
        if phase is not None:
            phase = (phase + 0.5 * self.negate) % 1.0
            return ("const", round(phase, 9), len(self.signal.samples))
        return ("signal", self.signal, self.negate)

    @property
    def samples(self) -> np.ndarray:
        if self.negate:
            return (self.signal.phase_samples + 0.5) % 1.0
        return self.signal.phase_samples

    def __eq__(self, other) -> bool:
        return type(other) is SeqFilePhaseShape and self._key == other._key

    def __hash__(self) -> int:
        return hash((SeqFilePhaseShape, self._key))


@dataclass(frozen=True)
class SeqFileRfTimeShape:
    signal: CachedRfSignal

    @property
    def samples(self) -> np.ndarray:
        return self.signal.sample_times / self.signal.system.rf_raster_time


@dataclass(frozen=True)
class SeqFileRfPulse:
    """One row of the [RF] section, rounded like pypulseq's event library.

    Times are stored in seconds. `render()` converts to the .seq format.
    """

    amplitude: float  # Hz
    mag_id: int
    phase_id: int
    time_id: int  # 0: default timing
    center: float  # s, relative to the pulse start (without delay)
    delay: float  # s
    freq_ppm: float
    phase_ppm: float
    freq_offset: float  # Hz
    phase_offset: float  # rad
    use: str  # initial of the use
    # Contribution to the block duration [s], not part of the row
    duration: float = field(compare=False, repr=False)

    @staticmethod
    def memo_key(pulse: RfPulse) -> tuple:
        """The inputs of from_event, see common.Memo"""
        k = common.scalar_key
        return (
            pulse.waveform,
            k(pulse.shape_dur),
            k(pulse.flip_angle),
            k(pulse.delay),
            k(pulse.center),
            k(pulse.freq_ppm),
            k(pulse.phase_ppm),
            k(pulse.freq_offset),
            k(pulse.phase_offset),
            pulse.use,
        )

    @classmethod
    def from_event(
        cls,
        pulse: RfPulse,
        system: Opts,
        rf_signal_cache: common.Cache[CachedRfSignal],
        shape_lib: common.Library,
    ) -> SeqFileRfPulse:
        raster = system.rf_raster_time
        duration = _r(_n(pulse.shape_dur), raster)

        # canonicalize to first encountered signal to re-use its cached props
        signal = rf_signal_cache.canonicalize(
            CachedRfSignal(pulse.waveform, duration, system)
        )

        scale = (
            _n(pulse.flip_angle) / (2 * np.pi)
            if signal.is_scaled_by_flip_angle
            else 1.0
        )
        # Shapes are inserted in the order of pypulseq: magnitude, phase, time
        mag_id = shape_lib.insert(SeqFileMagShape(signal))
        phase_id = shape_lib.insert(SeqFilePhaseShape(signal, negate=scale < 0))
        if signal.has_default_time_shape:
            time_id = 0
        else:
            time_id = shape_lib.insert(SeqFileRfTimeShape(signal))

        delay = _r(_n(pulse.delay), raster)

        r = common.round_sig
        return cls(
            amplitude=r(abs(scale) * signal.peak, 6),
            mag_id=mag_id,
            phase_id=phase_id,
            time_id=time_id,
            center=r(_n(pulse.center), 6),
            delay=r(delay, 6),
            freq_ppm=r(_n(pulse.freq_ppm), 6),
            phase_ppm=r(_n(pulse.phase_ppm), 6),
            freq_offset=r(_n(pulse.freq_offset), 6),
            phase_offset=r(_n(pulse.phase_offset), 6),
            use=(pulse.use or "undefined")[0],
            duration=delay + signal.shape_dur + system.rf_ringdown_time,
        )

    def render(self) -> str:
        return (
            f"{self.amplitude:12g} "
            f"{self.mag_id:.0f} "
            f"{self.phase_id:.0f} "
            f"{self.time_id:.0f} "
            f"{self.center * 1e6:g} "
            f"{self.delay * 1e6:.0f} "
            f"{self.freq_ppm:g} "
            f"{self.phase_ppm:g} "
            f"{self.freq_offset:g} "
            f"{self.phase_offset:g} "
            f"{self.use:s}"
        )


def _read_only(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array
