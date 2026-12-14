"""
A TrapGrad becomes one [TRAP] row: SeqFileTrap. ArbitraryGrad and ExtTrapGrad
become one [GRADIENTS] row: SeqFileArbGrad, whose amplitude and time shapes
are referenced by id. Both share the ids of the grad library, as [TRAP] and
[GRADIENTS] are numbered together in a .seq file.

Unlike RF pulses, gradient waveforms are not generated from hashable shape
parameters but given as (possibly differentiable) arrays, so their shapes are
deduplicated by the samples themselves: SeqFileGradShape.

Follows pypulseq 1.5.0 (post2): the raster ceiling of ``to_pulseq`` and the
row layout and rounding of ``register_grad_event``.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from functools import cached_property
import numpy as np
from . import common
from ..wrapper import _n, _r
from ..events import TrapGrad, ArbitraryGrad, ExtTrapGrad
from ..opts import Opts


@dataclass(frozen=True)
class SeqFileTrap:
    """One row of the [TRAP] section, rounded like pypulseq's event library.

    Times are stored in seconds. `render()` converts to the .seq format.
    """

    amplitude: float  # Hz/m
    rise_time: float  # s
    flat_time: float  # s
    fall_time: float  # s
    delay: float  # s
    # Contribution to the block duration [s], not part of the row
    duration: float = field(compare=False, repr=False)

    @staticmethod
    def memo_key(trap: TrapGrad) -> tuple:
        """The inputs of from_event, see common.Memo"""
        k = common.scalar_key
        return (
            k(trap.amplitude),
            k(trap.rise_time),
            k(trap.flat_time),
            k(trap.fall_time),
            k(trap.delay),
        )

    @classmethod
    def from_event(cls, trap: TrapGrad, system: Opts) -> SeqFileTrap:
        raster = system.grad_raster_time
        rise_time = _r(_n(trap.rise_time), raster)
        fall_time = _r(_n(trap.fall_time), raster)
        # pypulseq's make_trapezoid: a missing ramp takes the other one
        rise_time, fall_time = rise_time or fall_time, fall_time or rise_time
        flat_time = _r(_n(trap.flat_time), raster)
        delay = _r(_n(trap.delay), raster)

        return cls(
            amplitude=common.round_sig(_n(trap.amplitude), 6),
            rise_time=round(rise_time, 6),
            flat_time=round(flat_time, 6),
            fall_time=round(fall_time, 6),
            delay=round(delay, 6),
            duration=delay + rise_time + flat_time + fall_time,
        )

    def render(self) -> str:
        return (
            f"{self.amplitude:12g} "
            f"{round(self.rise_time * 1e6):3.0f} "
            f"{round(self.flat_time * 1e6):4.0f} "
            f"{round(self.fall_time * 1e6):3.0f} "
            f"{round(self.delay * 1e6):3.0f}"
        )


@dataclass(frozen=True, eq=False)
class SeqFileGradShape:
    """A shape given by its samples: the normalized amplitude or the timing of
    a SeqFileArbGrad. Equal samples (after rounding to 9 significant digits,
    like pypulseq) share one shape id, also between amplitude and time."""

    samples: np.ndarray

    @classmethod
    def from_samples(cls, samples: np.ndarray) -> SeqFileGradShape:
        samples = common.round_sig_array(samples, 9)
        samples.flags.writeable = False
        return cls(samples)

    @cached_property
    def _key(self) -> tuple:
        return (len(self.samples), self.samples.tobytes())

    def __eq__(self, other) -> bool:
        return type(other) is SeqFileGradShape and self._key == other._key

    def __hash__(self) -> int:
        return hash((SeqFileGradShape, self._key))


# time_id values with a special meaning in [GRADIENTS]
_DEFAULT_TIMING = 0  # samples at (i + 0.5) * grad_raster
_HALF_RASTER_TIMING = -1  # samples at (i + 1) * grad_raster / 2 (oversampling)


@dataclass(frozen=True)
class SeqFileArbGrad:
    """One row of the [GRADIENTS] section, rounded like pypulseq's event library.

    Times are stored in seconds. `render()` converts to the .seq format.
    """

    amplitude: float  # Hz/m, signed like the first non-zero sample
    first: float  # Hz/m
    last: float  # Hz/m
    amp_id: int
    time_id: int  # 0: default timing, -1: half raster (oversampling)
    delay: float  # s
    # Contribution to the block duration [s], not part of the row
    duration: float = field(compare=False, repr=False)

    @staticmethod
    def memo_key(grad: ArbitraryGrad | ExtTrapGrad, array_keys: common.ArrayKeys) -> tuple:
        """The inputs of from_event, see common.Memo"""
        k = common.scalar_key
        if isinstance(grad, ExtTrapGrad):
            return ("ext", array_keys.get(grad.waveform), array_keys.get(grad._times))
        return (
            "arb",
            array_keys.get(grad.waveform),
            k(grad.delay),
            k(grad.first),
            k(grad.last),
            grad.oversampling,
        )

    @classmethod
    def from_event(
        cls,
        grad: ArbitraryGrad | ExtTrapGrad,
        system: Opts,
        shape_lib: common.Library,
    ) -> SeqFileArbGrad:
        raster = system.grad_raster_time

        if isinstance(grad, ExtTrapGrad):
            # Corner points at arbitrary (rastered) times
            times = np.atleast_1d(_r(_n(grad._times), raster))
            delay = round(times[0] / raster) * raster
            sample_times = times - delay
            waveform = np.atleast_1d(_n(grad.waveform)).astype(np.float64)
            first, last = waveform[0], waveform[-1]
        else:
            delay = _r(_n(grad.delay), raster)
            sample_times = grad.tt
            waveform = np.atleast_1d(_n(grad.waveform)).astype(np.float64)
            first, last = _n(grad.first), _n(grad.last)

        # The amplitude is the peak, with the sign of the first non-zero sample
        amplitude = float(np.max(np.abs(waveform)))
        nonzero = np.flatnonzero(waveform)
        if len(nonzero) > 0 and waveform[nonzero[0]] < 0:
            amplitude = -amplitude
        normalized = waveform / amplitude if amplitude != 0 else waveform
        # Insert the amplitude before the time shape, like pypulseq
        amp_id = shape_lib.insert(SeqFileGradShape.from_samples(normalized))

        time_samples = sample_times / raster
        n = len(time_samples)
        if np.allclose(time_samples, np.arange(n) + 0.5):
            time_id = _DEFAULT_TIMING
        elif np.allclose(time_samples, (np.arange(n) + 1) * 0.5):
            time_id = _HALF_RASTER_TIMING
        else:
            time_id = shape_lib.insert(SeqFileGradShape.from_samples(time_samples))

        return cls(
            amplitude=common.round_sig(amplitude, 6),
            first=round(float(first), 6),
            last=round(float(last), 6),
            amp_id=amp_id,
            time_id=time_id,
            delay=round(delay, 6),
            # The last sample time, ceiled to the raster
            duration=delay + np.ceil(sample_times[-1] / raster - 1e-10) * raster,
        )

    def render(self) -> str:
        return (
            f"{self.amplitude:12g} "
            f"{self.first:12g} "
            f"{self.last:12g} "
            f"{self.amp_id:.0f} "
            f"{self.time_id:.0f} "
            f"{round(self.delay * 1e6):.0f}"
        )
