"""
Timing check of a sequence as pulseq-zero writes it, without pypulseq.

Follows pypulseq 1.5.0 (post2): the checks of ``check_timing`` and the
gradient checks that ``Sequence.add_block`` raises as exceptions. The report
has the same form as pypulseq's (``is_ok, [SimpleNamespace]`` with ``block``,
``event``, ``field``, ``error_type``, ``value`` ...), plus a readable
``message``.

All checks run on the rows of the .seq file (see seq_file.SeqFile): the times
after rounding to the rasters, the amplitudes as written. Differences to
pypulseq, which checks its own sequence:

- pulseq-zero rounds times up to their raster when writing, so the raster
  checks of delays and ramp times can only fail for negative values. Trigger
  times are not rounded and checked. Like pypulseq (whose ADC from get_block
  has no duration), the ADC duration samples * dwell need not be on a raster.
- Delay events are not checked against the gradient raster: they are not
  written, only the block duration they cause, which is checked.
- Gradient continuity is checked at every block boundary, also where the
  following block has no gradient on that axis and after the last block.
  pypulseq only checks a block's own gradients, so it misses a gradient that
  ends non-zero before a block without gradient on that axis.
- Structural errors that pypulseq raises (two RF pulses in a block, ...) are
  reported instead.
"""

from __future__ import annotations
from types import SimpleNamespace
from typing import TYPE_CHECKING

from ..opts import eps
from .adc import SeqFileAdc
from .gradient import SeqFileTrap
from .seq_file import SeqFile, SeqFileBlock

if TYPE_CHECKING:
    from ..wrapper.sequence import Sequence

AXES = "xyz"


def check_timing(seq: Sequence) -> tuple[bool, list[SimpleNamespace]]:
    """Check the sequence as it would be written to a .seq file.

    Returns ``(is_ok, error_report)``, the report sorted by block.
    """
    seq_file = SeqFile(seq, strict=False)
    system = seq.system
    report = list(seq_file.errors)

    for block in seq_file.contents:
        report += _block_errors(block, system)
    report += _gradient_errors(seq_file.contents, system)
    report += _soft_delay_errors(seq_file.contents)

    report.sort(key=lambda e: e.block)  # stable: per block in check order
    return len(report) == 0, report


def format_report(report: list[SimpleNamespace], max_errors: int | None = 10) -> str:
    """The report as text, grouped by block, like pypulseq's print_error_report
    (without the trace of where a block was created)."""
    shown = report if max_errors is None else report[:max_errors]
    lines = []
    current_block = None
    for e in shown:
        if e.block != current_block:
            lines.append(f"Block {e.block}:")
            current_block = e.block
        lines.append(f"- {e.event}.{e.field}: {e.message}")
    hidden = report[len(shown):]
    if hidden:
        blocks = [e.block for e in hidden]
        lines.append(
            f"--- {len(hidden)} more errors in blocks {min(blocks)} to {max(blocks)} hidden ---"
        )
    return "\n".join(lines)


def error(block: int, event: str, field: str, error_type: str, message: str, **values) -> SimpleNamespace:
    """One entry of the report."""
    return SimpleNamespace(
        block=block, event=event, field=field, error_type=error_type,
        message=message, **values,
    )


def _us(t: float) -> str:
    return f"{t * 1e6:.2f} us"


# =============================================================================
# Checks of a single block
# =============================================================================

def _raster_error(block: int, event: str, field: str, value: float, raster: float, raster_name: str):
    """A RASTER error if `value` is not a multiple of `raster` (1e-6 relative,
    like pypulseq), None otherwise."""
    n = value / raster
    n_rounded = round(n)
    if abs(n - n_rounded) < 1e-6:
        return None
    unit, scale = ("ns", 1e9) if field == "dwell" else ("us", 1e6)
    return error(
        block, event, field, "RASTER",
        f"{value * scale:.2f} {unit} does not align to {raster_name} "
        f"(nearest valid value: {n_rounded * raster * scale:.0f} {unit}, "
        f"error: {(value - n_rounded * raster) * scale:.2f} {unit})",
        value=value, value_rounded=n_rounded * raster,
        error=value - n_rounded * raster, raster=raster_name,
    )


def _delay_errors(block: int, event: str, delay: float, raster: float, raster_name: str) -> list:
    errors = []
    if delay < -eps:
        errors.append(error(
            block, event, "delay", "NEGATIVE_DELAY", f"Delay is negative ({_us(delay)})",
            value=delay,
        ))
    errors.append(_raster_error(block, event, "delay", delay, raster, raster_name))
    return errors


def _block_errors(block: SeqFileBlock, system) -> list[SimpleNamespace]:
    i = block.index
    duration = block.duration
    # The written duration is rounded to the raster: check the events' end
    errors = [_raster_error(
        i, "block", "duration", block.events_duration,
        system.block_duration_raster, "block_duration_raster",
    )]

    rf = block.rf
    if rf is not None:
        errors += _delay_errors(i, "rf", rf.delay, system.rf_raster_time, "rf_raster_time")
        if rf.delay - system.rf_dead_time < -eps:
            errors.append(error(
                i, "rf", "delay", "RF_DEAD_TIME",
                f"Delay of {_us(rf.delay)} is smaller than the RF dead time "
                f"{_us(system.rf_dead_time)}",
                value=rf.delay, dead_time=system.rf_dead_time,
            ))
        # rf.duration is delay + shape + ringdown
        if rf.duration - duration > eps:
            end = rf.duration - system.rf_ringdown_time
            errors.append(error(
                i, "rf", "duration", "RF_RINGDOWN_TIME",
                f"Time between the end of the RF pulse at {_us(end)} and the end "
                f"of the block at {_us(duration)} is shorter than rf_ringdown_time "
                f"({_us(system.rf_ringdown_time)})",
                value=end, duration=duration, ringdown_time=system.rf_ringdown_time,
            ))

    for axis, grad in zip(AXES, block.grads):
        if grad is None:
            continue
        event = "g" + axis
        raster = system.grad_raster_time
        errors += _delay_errors(i, event, grad.delay, raster, "grad_raster_time")
        if type(grad) is SeqFileTrap:
            for field in ("rise_time", "flat_time", "fall_time"):
                errors.append(_raster_error(
                    i, event, field, getattr(grad, field), raster, "grad_raster_time"
                ))

    adc = block.adc
    if adc is not None:
        errors += _adc_errors(i, adc, duration, system)

    for trigger in block.triggers:
        raster = system.grad_raster_time
        errors += _delay_errors(i, "trigger", trigger.delay, raster, "grad_raster_time")
        errors.append(_raster_error(
            i, "trigger", "duration", trigger.shape_dur, raster, "grad_raster_time"
        ))

    return [e for e in errors if e is not None]


def _adc_errors(i: int, adc: SeqFileAdc, duration: float, system) -> list:
    # The ADC starts on the RF raster, its samples are on the ADC raster
    errors = _delay_errors(i, "adc", adc.delay, system.rf_raster_time, "rf_raster_time")
    errors.append(_raster_error(
        i, "adc", "dwell", adc.dwell, system.adc_raster_time, "adc_raster_time"
    ))
    if adc.delay - system.adc_dead_time < -eps:
        errors.append(error(
            i, "adc", "delay", "ADC_DEAD_TIME",
            f"ADC delay is smaller than the ADC dead time "
            f"({_us(adc.delay)} < {_us(system.adc_dead_time)})",
            value=adc.delay, dead_time=system.adc_dead_time,
        ))
    # adc.duration includes the dead time after the last sample
    if adc.duration > duration + eps:
        end = adc.duration - system.adc_dead_time
        errors.append(error(
            i, "adc", "duration", "POST_ADC_DEAD_TIME",
            f"Post-ADC dead time exceeds the block duration "
            f"({_us(end)} + {_us(system.adc_dead_time)} > {_us(duration)})",
            value=end, duration=duration, dead_time=system.adc_dead_time,
        ))
    return errors


# =============================================================================
# Checks across blocks
# =============================================================================

def _gradient_errors(blocks: list[SeqFileBlock], system) -> list[SimpleNamespace]:
    """Gradients must be continuous: a gradient starts and ends at zero, or at
    the block boundary with the amplitude of the neighboring block.

    These are the checks of pypulseq's add_block, at every block boundary.
    The amplitude may change by max_slew * grad_raster_time per raster step.
    """
    tolerance = system.max_slew * system.grad_raster_time
    errors = []
    # Amplitude at the end of the previous block, per axis
    previous_last = [0.0, 0.0, 0.0]

    for block in blocks:
        i = block.index
        for a, (axis, grad) in enumerate(zip(AXES, block.grads)):
            event = "g" + axis
            first = last = 0.0
            if grad is not None and type(grad) is not SeqFileTrap:
                first, last = grad.first, grad.last
                if abs(first) > tolerance and grad.delay > eps:
                    errors.append(error(
                        i, event, "delay", "GRAD_DELAY_NONZERO_START",
                        f"A gradient that starts at {first:g} Hz/m needs a delay "
                        f"of 0, not {_us(grad.delay)}",
                        value=grad.delay, first=first,
                    ))
                    first = 0.0  # reported, the block starts at zero
                if abs(last) > tolerance and abs(grad.duration - block.duration) > 1e-7:
                    errors.append(error(
                        i, event, "duration", "GRAD_NONZERO_END_NOT_ALIGNED",
                        f"A gradient that ends at {last:g} Hz/m needs to end at "
                        f"the block boundary ({_us(grad.duration)} != {_us(block.duration)})",
                        value=grad.duration, duration=block.duration, last=last,
                    ))
                    last = 0.0  # reported, the block ends at zero

            if abs(previous_last[a] - first) > tolerance:
                errors.append(error(
                    i, event, "first", "GRAD_DISCONTINUITY",
                    f"The gradient starts at {first:g} Hz/m, but the previous "
                    f"block ends at {previous_last[a]:g} Hz/m",
                    value=first, previous_last=previous_last[a],
                ))
            previous_last[a] = last

    if blocks:
        for axis, last in zip(AXES, previous_last):
            if abs(last) > tolerance:
                errors.append(error(
                    blocks[-1].index, "g" + axis, "last", "GRAD_DISCONTINUITY",
                    f"The sequence ends with a gradient of {last:g} Hz/m",
                    value=last, previous_last=last,
                ))
    return errors


def _soft_delay_errors(blocks: list[SeqFileBlock]) -> list[SimpleNamespace]:
    """The default duration of all soft delays with the same numID must agree
    (as derived from the block durations)."""
    errors = []
    defaults: dict[int, float] = {}

    for block in blocks:
        delay = block.soft_delay
        if delay is None:
            continue
        i = block.index
        values = dict(hint=delay.hint, numID=delay.num_id)
        name = f"{delay.hint}/{delay.num_id}"

        if delay.num_id < 0:
            errors.append(error(
                i, "soft_delay", "numID", "SOFT_DELAY_INVALID_NUMID",
                f"Soft delay {name}: numeric IDs must not be negative",
                value=delay.num_id, **values,
            ))
        if delay.factor == 0:
            errors.append(error(
                i, "soft_delay", "factor", "SOFT_DELAY_FACTOR",
                f"Soft delay {name} has a factor of zero, which makes the "
                "duration calculation undefined",
                value=delay.factor, **values,
            ))
            continue

        default = (block.duration - delay.offset) * delay.factor
        previous = defaults.setdefault(delay.num_id, default)
        if abs(default - previous) > 1e-7:  # 0.1 us, like pypulseq
            errors.append(error(
                i, "soft_delay", "delay", "SOFT_DELAY_DUR_INCONSISTENCY",
                f"Soft delay {name}: the default duration derived from this "
                f"block ({_us(default)}) differs from the previous one ({_us(previous)})",
                value=default, previous=previous, **values,
            ))
    return errors
