"""functions that are independent of the pypulseq version"""

from __future__ import annotations
from typing import TYPE_CHECKING, Generic, Hashable, Iterator, TypeVar
import math
import numpy as np
from ..wrapper import _n

if TYPE_CHECKING:
    from ..wrapper.sequence import Sequence


def get_definitions(seq: Sequence) -> dict:
    opts = seq.system
    defs = {
        "AdcRasterTime": opts.adc_raster_time,
        "BlockDurationRaster": opts.block_duration_raster,
        "GradientRasterTime": opts.grad_raster_time,
        "RadiofrequencyRasterTime": opts.rf_raster_time,
    }

    for key, value in seq.definitions.items():
        defs[key] = value if isinstance(value, str) else _n(value)

    defs["TotalDuration"] = seq.duration()[0]

    return defs


def format_definition(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    elif isinstance(value, (int, float)):
        return [f"{value:0.9g}"]
    elif isinstance(value, (list, tuple, np.ndarray)):
        return [f"{v:0.9g} " if isinstance(v, (int, float)) else f"{v} " for v in value]
    else:
        raise TypeError("Unsupported definition value")


def round_sig(x: float, digits: int) -> float:
    """Round to significant digits, like pypulseq's ``remove_duplicates``."""
    x = float(x)
    return round(x, digits - math.ceil(math.log10(abs(x) + 1e-12)))


def round_sig_array(x: np.ndarray, digits: int) -> np.ndarray:
    """`round_sig` for every element of an array (returns a new array)."""
    x = np.asarray(x, dtype=np.float64)
    scale = 10.0 ** (digits - np.ceil(np.log10(np.abs(x) + 1e-12)))
    return np.round(x * scale) / scale


T = TypeVar("T", bound=Hashable)


class Library(Generic[T]):
    """Deduplicate elements and convert them to indices.

    The first time an element is inserted, it is stored in a dict that lets us
    deduplicate and get its index. Ids start at 1 (0 means "no event" in a
    pulseq block) and follow the insertion order, which dicts preserve.
    """

    def __init__(self):
        self._ids: dict[T, int] = {}

    def insert(self, element: T) -> int:
        idx = self._ids.get(element)

        if idx is None:
            idx = self._ids[element] = len(self._ids) + 1

        return idx

    def __len__(self) -> int:
        return len(self._ids)

    def items(self) -> Iterator[tuple[int, T]]:
        return ((idx, element) for element, idx in self._ids.items())


class Cache(Generic[T]):
    """Deduplicate elements and canonicalize.

    On first insertion, the same element is returned. If afterwards an identical
    element is canonicalize, this returns the first element again. Can be used
    to avoid duplicate effort that was done earlier already.
    """

    def __init__(self):
        self._cache: dict[T, T] = {}

    def canonicalize(self, element: T) -> T:
        # This function sees if the element is in the dictionary; if it is the
        # value is returned, otherwise dict[element] = element is inserted.
        # It looks up by equality and returns the value (canonical object).
        return self._cache.setdefault(element, element)
