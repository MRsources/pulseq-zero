"""
A Label becomes one row of the LABELSET or LABELINC extension: SeqFileLabel.

Follows pypulseq 1.5.0 (post2): ``register_label_event`` and the row layout
of ``write_seq``.
"""

from __future__ import annotations
from dataclasses import dataclass
from ..events import Label


@dataclass(frozen=True)
class SeqFileLabel:
    """One row of the LABELSET or LABELINC extension."""

    inc: bool  # LABELINC if True, LABELSET otherwise
    value: int
    label: str  # name of the label, like "LIN"

    @property
    def extension(self) -> str:
        return "LABELINC" if self.inc else "LABELSET"

    @classmethod
    def from_event(cls, label: Label) -> SeqFileLabel:
        return cls(inc=label.inc, value=int(label.value), label=label.label)

    def render(self) -> str:
        return f"{self.value:.0f} {self.label}"
