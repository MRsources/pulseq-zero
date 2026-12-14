from __future__ import annotations
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING
from . import common
from .. import get_supported_rf_uses
from .rf_pulse import SeqFileRfPulse
from .gradient import SeqFileTrap, SeqFileArbGrad
from .adc import SeqFileAdc
from .soft_delay import SeqFileSoftDelay
from .label import SeqFileLabel
from .trigger import SeqFileTrigger
from ..wrapper import _n
from ..events import (
    RfPulse,
    TrapGrad,
    ArbitraryGrad,
    ExtTrapGrad,
    Adc,
    Delay,
    Trigger,
    SoftDelay,
    Label,
)

if TYPE_CHECKING:
    from ..wrapper.sequence import Sequence

VERSION_MAJOR = 1
VERSION_MINOR = 5
VERSION_REVISION = 0


@dataclass(slots=True)
class SeqFileBlock:
    """The rows of one block, kept for the timing check (check_timing.py)."""

    index: int  # 1-based, as in [BLOCKS]
    duration: float = 0.0  # s, on the block raster as written
    events_duration: float = 0.0  # s, end of the longest event (not rounded)
    rf: SeqFileRfPulse | None = None
    grads: list = field(default_factory=lambda: [None, None, None])  # x, y, z
    adc: SeqFileAdc | None = None
    soft_delay: SeqFileSoftDelay | None = None
    triggers: list[SeqFileTrigger] = field(default_factory=list)


class SeqFile:
    """The content of a .seq file, built from a pulseq-zero sequence.
    
    Use render() to serialize into the .seq format.

    Problems that make the block invalid (two RF pulses in one block, a
    duration off the block raster, ...) raise a ValueError. With
    ``strict=False`` they are collected in `errors` instead, in the format of
    check_timing.py, and `contents` keeps the rows of every block for the
    timing check.
    """

    def __init__(self, seq: Sequence, strict: bool = True):
        blocks = seq.blocks
        system = seq.system

        self.definitions = common.get_definitions(seq)
        self.blocks = []
        self.strict = strict
        self.errors: list[SimpleNamespace] = []
        self.contents: list[SeqFileBlock] = []
        self.rf_lib = common.Library()
        self.grad_lib = common.Library()
        self.adc_lib = common.Library()
        self.shape_lib = common.Library()
        self.soft_delay_lib = common.Library()
        self.trigger_lib = common.Library()
        self.label_set_lib = common.Library()
        self.label_inc_lib = common.Library()
        # Rows (type_id, ref, next_id) of [EXTENSIONS], see _insert_extensions
        self.extension_lib = common.Library()
        # Extension type ids, numbered in order of first use
        self.extension_types: dict[str, int] = {}
        # Each soft delay hint gets one numID
        soft_delay_hints: dict[str, int] = {}

        # Computed signal waveforms are cached properties on the objects.
        # To re-use the computations we canonicalize rf signals with this cache.
        rf_signal_cache = common.Cache()
        # Repeated events are converted once: memo_key() -> SeqFile* row
        rf_memo = common.Memo()
        trap_memo = common.Memo()
        arb_grad_memo = common.Memo()
        adc_memo = common.Memo()
        array_keys = common.ArrayKeys()

        total_duration = 0.0

        for block_idx, block in enumerate(blocks, start=1):
            content = SeqFileBlock(block_idx)
            self.contents.append(content)
            rf_id = 0
            g_id = [0, 0, 0]
            adc_id = 0
            # (type_id, ref) of all extensions in this block
            extensions = []
            soft_delays = 0
            # The block lasts as long as its longest event
            duration = 0.0

            for event in block:
                # Comparing the exact type is faster than an isinstance chain
                t = type(event)
                if t is RfPulse:
                    rf = rf_memo.get(
                        SeqFileRfPulse.memo_key(event),
                        SeqFileRfPulse.from_event,
                        event, system, rf_signal_cache, self.shape_lib,
                    )
                    if rf_id:
                        self._error(block_idx, "rf", "MULTIPLE_EVENTS", "more than one RF pulse")
                        continue
                    rf_id = self.rf_lib.insert(rf)
                    content.rf = rf
                    duration = max(duration, rf.duration)
                elif t is TrapGrad:
                    trap = trap_memo.get(
                        SeqFileTrap.memo_key(event),
                        SeqFileTrap.from_event, event, system,
                    )
                    if not self._set_grad(content, g_id, event.channel, trap):
                        continue
                    duration = max(duration, trap.duration)
                elif t is ArbitraryGrad or t is ExtTrapGrad:
                    grad = arb_grad_memo.get(
                        SeqFileArbGrad.memo_key(event, array_keys),
                        SeqFileArbGrad.from_event, event, system, self.shape_lib,
                    )
                    if not self._set_grad(content, g_id, event.channel, grad):
                        continue
                    duration = max(duration, grad.duration)
                elif t is Adc:
                    adc = adc_memo.get(
                        SeqFileAdc.memo_key(event),
                        SeqFileAdc.from_event, event, system,
                    )
                    if adc_id:
                        self._error(block_idx, "adc", "MULTIPLE_EVENTS", "more than one ADC")
                        continue
                    adc_id = self.adc_lib.insert(adc)
                    content.adc = adc
                    duration = max(duration, adc.duration)
                elif t is Delay:
                    duration = max(duration, float(_n(event.delay)))
                elif t is Trigger:
                    trigger = SeqFileTrigger.from_event(event)
                    content.triggers.append(trigger)
                    ref = self.trigger_lib.insert(trigger)
                    extensions.append((self._extension_type("TRIGGERS"), ref))
                    duration = max(duration, trigger.duration)
                elif t is SoftDelay:
                    try:
                        delay = SeqFileSoftDelay.from_event(event, soft_delay_hints)
                    except ValueError as e:
                        # The hint and numID of soft delays do not match
                        if self.strict:
                            raise
                        self._error(block_idx, "soft_delay", "SOFT_DELAY_HINT_INCONSISTENCY", str(e))
                        continue
                    if content.soft_delay is None:
                        content.soft_delay = delay
                    ref = self.soft_delay_lib.insert(delay)
                    extensions.append((self._extension_type("DELAYS"), ref))
                    soft_delays += 1
                    duration = max(duration, delay.duration)
                elif t is Label:
                    label = SeqFileLabel.from_event(event)
                    lib = self.label_inc_lib if label.inc else self.label_set_lib
                    ref = lib.insert(label)
                    extensions.append((self._extension_type(label.extension), ref))
                else:
                    raise ValueError(f"Unknown event type {t.__name__}")

            if soft_delays > 0:
                if soft_delays > 1:
                    self._error(
                        block_idx, "soft_delay", "MULTIPLE_EVENTS",
                        "only one soft delay is allowed per block",
                    )
                if rf_id or any(g_id) or adc_id:
                    self._error(
                        block_idx, "soft_delay", "SOFT_DELAY_WITH_EVENTS",
                        "soft delays can only be used in blocks without RF, "
                        "gradient or ADC events",
                    )
                if duration <= 0:
                    self._error(
                        block_idx, "soft_delay", "SOFT_DELAY_ZERO_DURATION",
                        "soft delays need a non-zero block duration",
                    )

            ext = self._insert_extensions(extensions)

            # The duration is written in units of the block raster
            raster = system.block_duration_raster
            duration_units = round(duration / raster)
            if self.strict and abs(duration_units - duration / raster) > 1e-6:
                # Without strict, check_timing reports it as RASTER error
                raise ValueError(
                    f"Block {block_idx}: duration {duration * 1e6:g} us is not "
                    f"on the block duration raster of {raster * 1e6:g} us"
                )
            content.duration = duration_units * raster
            content.events_duration = duration
            total_duration += duration

            self.blocks.append(
                (duration_units, rf_id, g_id[0], g_id[1], g_id[2], adc_id, ext)
            )

        self.definitions["TotalDuration"] = total_duration

    def _error(self, block: int, event: str, error_type: str, message: str) -> None:
        """A block that cannot be written as given: raise or collect."""
        if self.strict:
            raise ValueError(f"Block {block}: {message}")
        self.errors.append(SimpleNamespace(
            block=block, event=event, field="", error_type=error_type, message=message,
        ))

    def _set_grad(self, content: SeqFileBlock, g_id: list[int], channel: str, grad) -> bool:
        """Insert the gradient of an axis, False if the axis already has one."""
        axis = "xyz".index(channel)
        if g_id[axis]:
            self._error(
                content.index, "g" + channel, "MULTIPLE_EVENTS",
                f"more than one gradient on axis {channel}",
            )
            return False
        g_id[axis] = self.grad_lib.insert(grad)
        content.grads[axis] = grad
        return True

    def _extension_type(self, name: str) -> int:
        return self.extension_types.setdefault(name, len(self.extension_types) + 1)

    def _insert_extensions(self, extensions: list[tuple[int, int]]) -> int:
        """Insert the extensions of a block as linked list, return its head id.

        Like pypulseq, the list is sorted by ref and built back to front: the
        entry with the smallest ref ends the list (next_id = 0) and the one with
        the largest ref is the head that the block points to. Lists that share
        their tail share its rows.
        """
        if not extensions:  # most blocks
            return 0
        ext_id = 0
        for type_id, ref in sorted(extensions, key=lambda e: e[1]):
            ext_id = self.extension_lib.insert((type_id, ref, ext_id))
        return ext_id

    def render(self) -> str:
        out = []

        # write header
        out += [
            "# Pulseq sequence file\n"
            "# Created by PyPulseq\n"
            "\n"
            "[VERSION]\n"
            f"major {VERSION_MAJOR}\n"
            f"minor {VERSION_MINOR}\n"
            f"revision {VERSION_REVISION}\n"
            "\n"
        ]

        # write definitions
        out += ["[DEFINITIONS]\n"]
        for key in sorted(self.definitions):
            out += (
                [f"{key} "] + common.format_definition(self.definitions[key]) + ["\n"]
            )
        out += ["\n"]

        # write blocks
        out += ["# Format of blocks:\n# NUM DUR RF  GX  GY  GZ  ADC  EXT\n[BLOCKS]\n"]
        # formatting of a single line = single block
        fmt = f"%{len(str(len(self.blocks)))}d %3d %3d %3d %3d %3d %2d %2d\n"
        for idx, row in enumerate(self.blocks, start=1):
            out += [fmt % (idx, *row)]
        out += ["\n"]

        if len(self.rf_lib) > 0:
            out += [
                "# Format of RF events:\n"
                # "freqPPm" is a typo of pypulseq, kept for byte-identical files
                "# id ampl. mag_id phase_id time_shape_id center delay freqPPm phasePPM freq phase use\n"
                "# ..   Hz      ..       ..            ..     us    us     ppm  rad/MHz   Hz   rad  ..\n"
                f'# Field "use" is the initial of: {" ".join(get_supported_rf_uses()).strip()}\n'
                "[RF]\n"
            ]
            for idx, rf in self.rf_lib.items():
                out += [f"{idx:.0f} {rf.render()}\n"]
            out += ["\n"]

        # [TRAP] and [GRADIENTS] share the ids of the grad library
        arb_grads = [(i, g) for i, g in self.grad_lib.items() if isinstance(g, SeqFileArbGrad)]
        traps = [(i, g) for i, g in self.grad_lib.items() if isinstance(g, SeqFileTrap)]

        if len(arb_grads) > 0:
            out += [
                "# Format of arbitrary gradients:\n"
                "#   time_shape_id of 0 means default timing (stepping with grad_raster starting at 1/2 of grad_raster)\n"
                "# id amplitude first last amp_shape_id time_shape_id delay\n"
                "# ..      Hz/m  Hz/m Hz/m        ..         ..          us\n"
                "[GRADIENTS]\n"
            ]
            for idx, grad in arb_grads:
                out += [f"{idx:.0f} {grad.render()}\n"]
            out += ["\n"]

        if len(traps) > 0:
            out += [
                "# Format of trapezoid gradients:\n"
                "# id amplitude rise flat fall delay\n"
                "# ..      Hz/m   us   us   us    us\n"
                "[TRAP]\n"
            ]
            for idx, trap in traps:
                out += [f"{idx:2.0f} {trap.render()}\n"]
            out += ["\n"]

        if len(self.adc_lib) > 0:
            out += [
                "# Format of ADC events:\n"
                "# id num dwell delay freqPPM phasePPM freq phase phase_id\n"
                "# ..  ..    ns    us     ppm  rad/MHz   Hz   rad       ..\n"
                "[ADC]\n"
            ]
            for idx, adc in self.adc_lib.items():
                out += [f"{idx:.0f} {adc.render()}\n"]
            out += ["\n"]

        if len(self.extension_lib) > 0:
            out += [
                "# Format of extension lists:\n"
                "# id type ref next_id\n"
                "# next_id of 0 terminates the list\n"
                "# Extension list is followed by extension specifications\n"
                "[EXTENSIONS]\n"
            ]
            for idx, (type_id, ref, next_id) in self.extension_lib.items():
                out += [f"{idx:.0f} {type_id:.0f} {ref:.0f} {next_id:.0f}\n"]
            out += ["\n"]

        if len(self.trigger_lib) > 0:
            out += [
                "# Extension specification for digital output and input triggers:\n"
                "# id type channel delay (us) duration (us)\n"
                f"extension TRIGGERS {self.extension_types['TRIGGERS']}\n"
            ]
            for idx, trigger in self.trigger_lib.items():
                out += [f"{idx:.0f} {trigger.render()}\n"]
            out += ["\n"]

        # pypulseq uses the LABELSET header for both label extensions
        for name, lib in [("LABELSET", self.label_set_lib), ("LABELINC", self.label_inc_lib)]:
            if len(lib) > 0:
                out += [
                    "# Extension specification for setting labels:\n"
                    "# id set labelstring\n"
                    f"extension {name} {self.extension_types[name]}\n"
                ]
                for idx, label in lib.items():
                    out += [f"{idx:.0f} {label.render()}\n"]
                out += ["\n"]

        if len(self.soft_delay_lib) > 0:
            out += [
                "# Extension specification for soft delays:\n"
                "# id num offset factor hint\n"
                "# ..  ..     us     ..   ..\n"
                f"extension DELAYS {self.extension_types['DELAYS']}\n"
            ]
            for idx, delay in self.soft_delay_lib.items():
                out += [f"{idx:.0f} {delay.render()}\n"]
            out += ["\n"]

        if len(self.shape_lib) > 0:
            out += ["# Sequence Shapes\n[SHAPES]\n\n"]
            for idx, shape in self.shape_lib.items():
                samples = shape.samples
                out += [f"shape_id {idx:.0f}\nnum_samples {len(samples):.0f}\n"]
                out += [f"{v:.9g}\n" for v in common.compress_shape(samples).tolist()]
                out += ["\n"]

        return "".join(out)
