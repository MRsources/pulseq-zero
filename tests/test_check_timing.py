"""check_timing() without pypulseq: the same verdict as pypulseq on valid
sequences, and each kind of error on a sequence that has it."""

import numpy as np
import pytest

import pulseqzero as pp
from sequences import ALL

SYSTEM = dict(
    max_grad=28, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s",
    rf_ringdown_time=20e-6, rf_dead_time=100e-6, adc_dead_time=20e-6,
)


def error_types(seq) -> list[tuple[int, str, str]]:
    ok, report = seq.check_timing()
    assert ok == (len(report) == 0)
    return [(e.block, e.event, e.error_type) for e in report]


@pytest.mark.parametrize("name", sorted(ALL))
def test_valid_sequences(name):
    pypulseq = pytest.importorskip("pypulseq")  # noqa: F841
    seq = ALL[name](pp)
    assert seq.check_timing() == (True, [])
    assert seq.check_timing(use_installed_pypulseq=True)[0]


def ramp(system, amplitude, delay=0.0):
    """An extended trapezoid from 0 to `amplitude` within 100 us."""
    return pp.make_extended_trapezoid(
        "x", times=np.array([0, 100e-6]) + delay, amplitudes=[0, amplitude], system=system
    )


def test_gradient_continuity():
    system = pp.Opts(**SYSTEM)
    seq = pp.Sequence(system)
    seq.add_block(ramp(system, 1e5))  # 1: ends at 1e5 Hz/m
    seq.add_block(pp.make_delay(1e-3))  # 2: no gradient, pypulseq misses this
    seq.add_block(ramp(system, 1e5))  # 3: ok again
    seq.add_block(pp.make_extended_trapezoid(  # 4: starts at 2e5 instead of 1e5
        "x", times=[0, 100e-6], amplitudes=[2e5, 0], system=system))
    seq.add_block(ramp(system, 1e5))  # 5: the sequence ends at 1e5
    assert error_types(seq) == [
        (2, "gx", "GRAD_DISCONTINUITY"),
        (4, "gx", "GRAD_DISCONTINUITY"),
        (5, "gx", "GRAD_DISCONTINUITY"),
    ]


def test_gradient_continuity_like_pypulseq():
    """The jump that pypulseq's add_block refuses."""
    pytest.importorskip("pypulseq")
    system = pp.Opts(**SYSTEM)
    seq = pp.Sequence(system)
    seq.add_block(ramp(system, 1e5))
    seq.add_block(pp.make_extended_trapezoid(
        "x", times=[0, 100e-6], amplitudes=[2e5, 0], system=system))
    assert error_types(seq) == [(2, "gx", "GRAD_DISCONTINUITY")]
    with pytest.raises(RuntimeError, match="same amplitude"):
        seq.check_timing(use_installed_pypulseq=True)


def test_gradient_start_and_end():
    pytest.importorskip("pypulseq")
    system = pp.Opts(**SYSTEM)

    # Starts at a non-zero amplitude after a delay
    seq = pp.Sequence(system)
    seq.add_block(pp.make_extended_trapezoid(
        "x", times=[100e-6, 200e-6], amplitudes=[1e5, 0], system=system))
    assert error_types(seq) == [(1, "gx", "GRAD_DELAY_NONZERO_START")]
    with pytest.raises(ValueError, match="must connect to previous block"):
        seq.check_timing(use_installed_pypulseq=True)

    # Ends at a non-zero amplitude before the end of the block
    seq = pp.Sequence(system)
    seq.add_block(ramp(system, 1e5), pp.make_delay(1e-3))
    seq.add_block(pp.make_extended_trapezoid(
        "x", times=[0, 100e-6], amplitudes=[1e5, 0], system=system))
    assert error_types(seq) == [
        (1, "gx", "GRAD_NONZERO_END_NOT_ALIGNED"),
        (2, "gx", "GRAD_DISCONTINUITY"),
    ]
    with pytest.raises(RuntimeError, match="aligned to the block boundary"):
        seq.check_timing(use_installed_pypulseq=True)


def test_block_duration_raster():
    seq = pp.Sequence()
    seq.add_block(pp.make_delay(1.005e-3))
    assert error_types(seq) == [(1, "block", "RASTER")]
    # Writing refuses it
    with pytest.raises(ValueError, match="block duration raster"):
        seq.write("never_written.seq")


def test_rf_dead_time_and_negative_delay():
    system = pp.Opts(**SYSTEM)
    seq = pp.Sequence(system)
    rf = pp.make_block_pulse(np.pi / 2, duration=1e-3, system=system, use="excitation")
    rf.delay = 50e-6  # below the dead time of 100 us
    seq.add_block(rf)
    rf = pp.make_block_pulse(np.pi / 2, duration=1e-3, system=system, use="excitation")
    rf.delay = -10e-6
    seq.add_block(rf, pp.make_delay(2e-3))
    assert error_types(seq) == [
        (1, "rf", "RF_DEAD_TIME"),
        (2, "rf", "NEGATIVE_DELAY"),
        (2, "rf", "RF_DEAD_TIME"),
    ]


def test_trigger_raster():
    system = pp.Opts(**SYSTEM)
    seq = pp.Sequence(system)
    seq.add_block(
        pp.make_trigger("physio1", delay=5e-6, duration=1e-3, system=system),
        pp.make_delay(2e-3),
    )
    assert error_types(seq) == [(1, "trigger", "RASTER")]


def test_multiple_events():
    system = pp.Opts(**SYSTEM)
    rf = pp.make_block_pulse(np.pi / 2, duration=1e-3, system=system, use="excitation")
    gx = pp.make_trapezoid("x", area=1000, system=system)
    seq = pp.Sequence(system)
    seq.add_block(rf, rf, gx, gx)
    assert error_types(seq) == [
        (1, "rf", "MULTIPLE_EVENTS"),
        (1, "gx", "MULTIPLE_EVENTS"),
    ]
    # Writing refuses it, instead of writing only one of them
    with pytest.raises(ValueError, match="more than one RF pulse"):
        seq.write("never_written.seq")


def test_soft_delays():
    seq = pp.Sequence()
    zero_factor = pp.make_soft_delay("TE", default_duration=1e-3)
    zero_factor.factor = 0  # make_soft_delay refuses it, a script could set it
    seq.add_block(zero_factor)
    seq.add_block(pp.make_soft_delay("TR", default_duration=1e-3))
    seq.add_block(pp.make_soft_delay("TR", default_duration=2e-3))
    seq.add_block(pp.make_soft_delay("TR", default_duration=1e-3), pp.make_trapezoid("x", area=1000))
    assert error_types(seq) == [
        (1, "soft_delay", "SOFT_DELAY_FACTOR"),
        (3, "soft_delay", "SOFT_DELAY_DUR_INCONSISTENCY"),
        (4, "soft_delay", "SOFT_DELAY_WITH_EVENTS"),
    ]


def test_print_errors(capsys):
    seq = pp.Sequence()
    seq.add_block(pp.make_delay(1.005e-3))
    seq.check_timing(print_errors=True)
    out = capsys.readouterr().out
    assert out.startswith("Block 1:\n- block.duration: 1005.00 us does not align")
