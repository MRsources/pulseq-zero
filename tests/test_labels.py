"""to_mr0() provides the pulseq labels of every ADC sample, like MR-zero's
pulseq importer does for a .seq file."""

import io
import contextlib

import pytest
import torch
import MRzeroCore as mr0

import pulseqzero as pp
from pulseqzero.seq_convert import MR0_LABELS
from pulseqzero.seq_convert_cached import clear_cache
from sequences import ALL, soft_delay_values


def setup_function():
    clear_cache()


def adc_labels(seq: mr0.Sequence, name: str) -> torch.Tensor:
    """Labels of all ADC samples. Unlike Sequence.get_adc_labels, this skips
    repetitions without ADC, which the importer gives no labels."""
    return torch.cat([
        rep.adc_labels[name][rep.adc_usage > 0]
        for rep in seq if (rep.adc_usage > 0).any()
    ])


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("name", sorted(ALL))
def test_labels_match_import(name, cached, tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        seq = ALL[name](pp)
    path = tmp_path / f"{name}.seq"
    seq.write(str(path))
    imported = mr0.Sequence.import_file(str(path), soft_delays=soft_delay_values(seq))
    converted = seq.to_mr0(cached=cached)

    for label in MR0_LABELS:
        expected = adc_labels(imported, label)
        actual = adc_labels(converted, label)
        assert torch.equal(actual, expected), label


def _seq(labels):
    seq = pp.Sequence()
    seq.add_block(pp.make_block_pulse(flip_angle=0.3, duration=1e-3))
    seq.add_block(pp.make_adc(num_samples=4, duration=1e-3), *labels)
    seq.add_block(pp.make_delay(1e-3))  # a repetition without ADC
    seq.add_block(pp.make_block_pulse(flip_angle=0.3, duration=1e-3))
    seq.add_block(pp.make_adc(num_samples=4, duration=1e-3),
                  pp.make_label("LIN", "INC", 1))
    return seq


@pytest.mark.parametrize("cached", [False, True])
def test_set_is_applied_before_inc(cached):
    # The order of the events in the block does not matter
    for labels in [("SET", "INC"), ("INC", "SET")]:
        events = [
            pp.make_label("LIN", typ, 5 if typ == "SET" else 1) for typ in labels
        ]
        seq = _seq(events).to_mr0(cached=cached)
        assert seq.get_adc_labels("lin").tolist() == [6] * 4 + [7] * 4


def test_cached_conversion_updates_labels():
    first = _seq([pp.make_label("LIN", "SET", 5)]).to_mr0()
    second = _seq([pp.make_label("PAR", "SET", 2)]).to_mr0()
    assert first.get_adc_labels("lin").tolist() == [5] * 4 + [6] * 4
    assert second.get_adc_labels("lin").tolist() == [0] * 4 + [1] * 4
    assert second.get_adc_labels("par").tolist() == [2] * 8
