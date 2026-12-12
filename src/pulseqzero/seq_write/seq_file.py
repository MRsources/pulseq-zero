from __future__ import annotations
from typing import TYPE_CHECKING
from . import common
from .. import get_supported_rf_uses
from .rf_pulse import SeqFileRfPulse
from .gradient import SeqFileTrap, SeqFileArbGrad
from .adc import SeqFileAdc
from ..events import (
    RfPulse,
    TrapGrad,
    ArbitraryGrad,
    ExtTrapGrad,
    Adc,
    Delay,
    SoftDelay,
    Label,
)

if TYPE_CHECKING:
    from ..wrapper.sequence import Sequence

VERSION_MAJOR = 1
VERSION_MINOR = 5
VERSION_REVISION = 0


class SeqFile:
    """The content of a .seq file, built from a pulseq-zero sequence.
    
    Use render() to serialize into the .seq format."""

    def __init__(self, seq: Sequence):
        blocks = seq.blocks
        system = seq.system

        self.definitions = common.get_definitions(seq)
        self.blocks = []
        self.rf_lib = common.Library()
        self.grad_lib = common.Library()
        self.adc_lib = common.Library()
        self.shape_lib = common.Library()

        # Computed signal waveforms are cached properties on the objects.
        # To re-use the computations we canonicalize rf signals with this cache.
        rf_signal_cache = common.Cache()

        CHANNEL = {"x": 0, "y": 1, "z": 2}

        for block in blocks:
            rf_id = 0
            g_id = [0, 0, 0]
            adc_id = 0
            ext = 0

            for event in block:
                if isinstance(event, RfPulse):
                    rf = SeqFileRfPulse.from_event(
                        event, system, rf_signal_cache, self.shape_lib
                    )
                    rf_id = self.rf_lib.insert(rf)
                elif isinstance(event, TrapGrad):
                    trap = SeqFileTrap.from_event(event, system)
                    g_id[CHANNEL[event.channel]] = self.grad_lib.insert(trap)
                elif isinstance(event, (ArbitraryGrad | ExtTrapGrad)):
                    grad = SeqFileArbGrad.from_event(event, system, self.shape_lib)
                    g_id[CHANNEL[event.channel]] = self.grad_lib.insert(grad)
                elif isinstance(event, Adc):
                    adc = SeqFileAdc.from_event(event, system)
                    adc_id = self.adc_lib.insert(adc)
                elif isinstance(event, Delay):
                    raise RuntimeError("I do not know yet how to implement this")
                elif isinstance(event, SoftDelay):
                    raise RuntimeError("Todo: Implement")
                elif isinstance(event, Label):
                    raise RuntimeError(
                        "pulseq-zero currently has no full Label support"
                    )
                else:
                    raise ValueError(f"Unknown event type {type(event).__name__}")

            self.blocks.append((rf_id, g_id[0], g_id[1], g_id[2], adc_id, ext))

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
        # TODO: implement block writing

        if len(self.rf_lib) > 0:
            out += [
                "# Format of RF events:\n"
                "# id ampl. mag_id phase_id time_shape_id center delay freqPPM phasePPM freq phase use\n"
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

        return "".join(out)
