"""Behaviour of the .seq exporter where it deliberately differs from pypulseq,
or that the sequences of test_export_fidelity.py do not cover."""

import pulseqzero as pp
from pulseqzero.seq_write.seq_file import SeqFile


def section(text: str, header: str) -> list[str]:
    """The lines after `header` up to the next empty line."""
    lines = text.splitlines()
    start = lines.index(header) + 1
    end = lines.index("", start)
    return lines[start:end]


def test_soft_delay_factor_is_not_rounded():
    # pypulseq writes the factor with {:.0f}, which turns 0.5 into 0
    seq = pp.Sequence()
    seq.add_block(pp.make_soft_delay("TE", factor=0.5, default_duration=1e-3))
    text = SeqFile(seq).render()
    assert section(text, "extension DELAYS 1") == ["1 0 0 0.5 TE"]


def test_trigger_extends_its_block():
    system = pp.Opts()
    output = pp.make_digital_output_pulse("osc0", delay=1e-3, duration=2e-3, system=system)
    assert float(pp.calc_duration(output)) == 3e-3

    seq = pp.Sequence(system=system)
    seq.add_block(pp.make_delay(1e-3), output)
    blocks = section(SeqFile(seq).render(), "[BLOCKS]")
    duration = int(blocks[0].split()[1]) * system.block_duration_raster
    assert abs(duration - 3e-3) < 1e-12
