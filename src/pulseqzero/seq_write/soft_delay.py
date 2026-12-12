"""
A SoftDelay becomes one row of the DELAYS extension: SeqFileSoftDelay.

Follows pypulseq 1.5.0 (post2): the numID assignment of
``register_soft_delay_event`` and the row layout of ``write_seq``.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from ..wrapper import _n
from ..events import SoftDelay


@dataclass(frozen=True)
class SeqFileSoftDelay:
    """One row of the DELAYS extension.

    The block duration is (user_input / factor) + offset, set by the scanner
    interface. `duration` is the default used if the user changes nothing.
    """

    num_id: int
    offset: float  # s
    factor: float
    hint: str
    # Contribution to the block duration [s], not part of the row
    duration: float = field(compare=False, repr=False)

    @classmethod
    def from_event(
        cls, delay: SoftDelay, hint_ids: dict[str, int]
    ) -> SeqFileSoftDelay:
        """`hint_ids` maps each hint to its numID, shared by the whole file."""
        num_id = _assign_num_id(delay.hint, delay.numID, hint_ids)

        return cls(
            num_id=num_id,
            offset=float(_n(delay.offset)),
            factor=float(_n(delay.factor)),
            hint=delay.hint,
            duration=float(_n(delay.default_duration)),
        )

    def render(self) -> str:
        # pypulseq formats the factor with {:.0f}, which truncates non-integer
        # factors; we write the actual value instead
        return f"{self.num_id:.0f} {round(self.offset * 1e6):.0f} {self.factor:g} {self.hint}"


def _assign_num_id(hint: str, num_id: int | None, hint_ids: dict[str, int]) -> int:
    """Each hint gets one numID: the given one or the next free one."""
    if hint in hint_ids:
        assigned = hint_ids[hint]
        if num_id is not None and num_id != assigned:
            raise ValueError(
                f"Soft delay hint '{hint}' is already assigned to numID {assigned}. "
                f"Cannot use numID {num_id}."
            )
        return assigned

    if num_id is None:
        num_id = max([-1, *hint_ids.values()]) + 1
    elif num_id in hint_ids.values():
        existing = next(h for h, i in hint_ids.items() if i == num_id)
        raise ValueError(
            f"numID {num_id} is already used by soft delay '{existing}'."
        )

    hint_ids[hint] = num_id
    return num_id
