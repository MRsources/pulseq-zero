"""functions that are independent of the pypulseq version"""

from __future__ import annotations
from typing import TYPE_CHECKING, Callable, Generic, Hashable, Iterator, TypeVar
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

    # TotalDuration is added by SeqFile, as the sum of the block durations
    return defs


def format_definition(value) -> list[str]:
    # Like pypulseq, every value is followed by a space
    if isinstance(value, str):
        return [f"{value} "]
    elif isinstance(value, (int, float)):
        return [f"{value:0.9g} "]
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


def compress_shape(samples: np.ndarray) -> np.ndarray:
    """Run-length compression of the derivative, like pypulseq 1.5's
    ``compress_shape``. Returns the data to write after ``num_samples``: the
    samples themselves if compression would not make them shorter.

    The derivative is quantized to 1e-7, with the quantization error fed back
    so it does not accumulate. Runs of equal values ``v`` of length ``n > 1``
    are written as ``v v n-2``.
    """
    samples = np.asarray(samples, dtype=np.float64)
    if not np.all(np.isfinite(samples)):
        raise ValueError("Cannot compress a shape with non-finite samples")
    if len(samples) <= 4:  # short shapes are never compressed
        return samples

    quant_factor = 1e-7
    scaled = samples / quant_factor
    datq = np.round(np.concatenate((scaled[:1], np.diff(scaled))))
    qerr = scaled - np.cumsum(datq)
    datd = datq + np.concatenate(([0], np.diff(np.round(qerr))))

    starts = np.concatenate(([0], np.flatnonzero(datd[1:] != datd[:-1]) + 1))
    lengths = np.diff(np.concatenate((starts, [len(datd)])))
    is_run = lengths > 1
    repeats = 1 + 2 * is_run
    compressed = np.repeat(datd[starts] * quant_factor, repeats)
    compressed[(np.cumsum(repeats) - 1)[is_run]] = lengths[is_run] - 2

    return compressed if len(compressed) < len(samples) else samples


T = TypeVar("T", bound=Hashable)
K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class Library(Generic[T]):
    """Deduplicate elements and convert them to indices.

    The first time an element is inserted, it is stored in a dict that lets us
    deduplicate and get its index. Ids start at 1 (0 means "no event" in a
    pulseq block) and follow the insertion order, which dicts preserve.
    """

    def __init__(self):
        self._ids: dict[T, int] = {}
        # The same ids by object identity, for the elements stored as keys.
        # Memoized rows are inserted as the same object again and again; this
        # skips hashing them. Stored elements stay alive, so their id() cannot
        # be taken by another object.
        self._ids_by_identity: dict[int, int] = {}

    def insert(self, element: T) -> int:
        idx = self._ids_by_identity.get(id(element))
        if idx is not None:
            return idx

        idx = self._ids.get(element)
        if idx is None:
            idx = self._ids[element] = len(self._ids) + 1
            self._ids_by_identity[id(element)] = idx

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


class Memo(Generic[K, V]):
    """Compute a value only once per key.

    Unlike Cache, which needs the finished element to find its equal, the key
    is built cheaply from the inputs of a computation, so repetitions skip the
    computation itself. The key must contain every input the value depends on.
    """

    def __init__(self):
        self._values: dict[K, V] = {}

    def get(self, key: K, compute: Callable[..., V], *args) -> V:
        """The value for `key`, computed as ``compute(*args)`` on a miss.
        (Arguments instead of a closure: no function object per lookup.)"""
        value = self._values.get(key, _MISSING)
        if value is _MISSING:
            value = self._values[key] = compute(*args)
        return value


_MISSING = object()


def scalar_key(x) -> float:
    """A float or one-element tensor / array as hashable memo key."""
    # numpy's float64 is a float subclass and hashes like the plain float
    return x if isinstance(x, float) else _n(x)


def array_key(x) -> bytes:
    """An array or tensor as hashable memo key."""
    return np.asarray(_n(x), dtype=np.float64).tobytes()


class ArrayKeys:
    """`array_key`, computed once per array object.

    Sequence.add_block() copies events shallowly, so all repetitions of an
    event share its waveform array. Looking it up by identity skips converting
    (and copying) the same samples for every block. The array is kept with its
    key, so its id cannot be reused by another object while the cache lives.
    """

    def __init__(self):
        self._keys: dict[int, tuple[object, bytes]] = {}

    def get(self, x) -> bytes:
        hit = self._keys.get(id(x))
        if hit is None or hit[0] is not x:
            hit = self._keys[id(x)] = (x, array_key(x))
        return hit[1]
