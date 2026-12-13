"""
An Adc becomes one [ADC] row: SeqFileAdc.

Follows pypulseq 1.5.0 (post2): the raster ceiling of ``to_pulseq``, the dead
time of ``make_adc`` and the row layout and rounding of ``register_adc_event``.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from . import common
from ..wrapper import _n, _r
from ..events import Adc
from ..opts import Opts


@dataclass(frozen=True)
class SeqFileAdc:
    """One row of the [ADC] section, rounded like pypulseq's event library.

    Times are stored in seconds. `render()` converts to the .seq format.
    """

    num_samples: int
    dwell: float  # s
    delay: float  # s
    freq_ppm: float
    phase_ppm: float  # rad/MHz
    freq_offset: float  # Hz
    phase_offset: float  # rad
    phase_id: int  # phase modulation shape, 0: none
    # Contribution to the block duration [s], not part of the row
    duration: float = field(compare=False, repr=False)

    @staticmethod
    def memo_key(adc: Adc) -> tuple:
        """The inputs of from_event, see common.Memo"""
        k = common.scalar_key
        return (
            int(adc.num_samples),
            k(adc.dwell),
            k(adc.delay),
            k(adc.freq_ppm),
            k(adc.phase_ppm),
            k(adc.freq_offset),
            k(adc.phase_offset),
        )

    @classmethod
    def from_event(cls, adc: Adc, system: Opts) -> SeqFileAdc:
        # pypulseq rasters the ADC delay to the RF raster, the dwell to the ADC
        # raster, and moves the ADC to the end of the dead time if it is earlier
        delay = max(_r(_n(adc.delay), system.rf_raster_time), system.adc_dead_time)
        dwell = _r(_n(adc.dwell), system.adc_raster_time)
        r = common.round_sig

        return cls(
            num_samples=int(adc.num_samples),
            dwell=round(dwell, 9),
            delay=round(delay, 6),
            freq_ppm=r(_n(adc.freq_ppm), 6),
            phase_ppm=r(_n(adc.phase_ppm), 6),
            freq_offset=r(_n(adc.freq_offset), 6),
            phase_offset=r(_n(adc.phase_offset), 6),
            phase_id=0,  # pulseq-zero does not support phase modulation yet
            duration=delay + adc.num_samples * dwell + system.adc_dead_time,
        )

    def render(self) -> str:
        return (
            f"{self.num_samples:.0f} "
            f"{self.dwell * 1e9:.0f} "
            f"{self.delay * 1e6:.0f} "
            f"{self.freq_ppm:g} "
            f"{self.phase_ppm:g} "
            f"{self.freq_offset:g} "
            f"{self.phase_offset:g} "
            f"{self.phase_id:.0f}"
        )
