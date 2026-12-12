"""
A Trigger becomes one row of the TRIGGERS extension: SeqFileTrigger.

Follows pypulseq 1.5.0 (post2): ``register_control_event`` and the row layout
of ``write_seq``.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from ..wrapper import _n
from ..events import Trigger

# The codes of the event types and their channels, starting at 1
_TYPES = ["output", "trigger"]
_CHANNELS = {
    "output": ["osc0", "osc1", "ext1"],  # supported by the Siemens interpreter
    "trigger": ["physio1", "physio2"],
}


@dataclass(frozen=True)
class SeqFileTrigger:
    """One row of the TRIGGERS extension.

    Times are stored in seconds. `render()` converts to the .seq format.
    """

    type: int  # 1: digital output, 2: trigger input
    channel: int
    delay: float  # s
    shape_dur: float  # s, the length of the trigger
    # Contribution to the block duration [s], not part of the row
    duration: float = field(compare=False, repr=False)

    @classmethod
    def from_event(cls, trigger: Trigger) -> SeqFileTrigger:
        delay = float(_n(trigger.delay))
        return cls(
            type=_TYPES.index(trigger.type) + 1,
            channel=_CHANNELS[trigger.type].index(trigger.channel) + 1,
            delay=delay,
            shape_dur=trigger.shape_dur,
            duration=delay + trigger.shape_dur,
        )

    def render(self) -> str:
        return (
            f"{self.type:.0f} "
            f"{self.channel:.0f} "
            f"{round(self.delay * 1e6):.0f} "
            f"{round(self.shape_dur * 1e6):.0f}"
        )
