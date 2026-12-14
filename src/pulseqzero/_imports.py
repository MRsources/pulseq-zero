"""Import the optional dependencies pypulseq and MRzeroCore on first use.

Scripts may replace pypulseq with pulseq-zero (``sys.modules["pypulseq"] =
pulseqzero``, see README) before pulseq-zero imports the real pypulseq. A
plain ``import pypulseq`` would then return pulseq-zero itself, and MRzeroCore,
which imports pypulseq, would get it as well. Both are therefore imported with
the real pypulseq temporarily put back into ``sys.modules``.
"""

import importlib
import inspect
import os
import sys
from contextlib import contextmanager
from functools import cache
from types import SimpleNamespace

_pypulseq = None


def _is_real(module) -> bool:
    path = getattr(module, "__file__", None)
    return path is not None and os.path.basename(os.path.dirname(path)) == "pypulseq"


def _is_pypulseq_name(name: str) -> bool:
    return name == "pypulseq" or name.startswith("pypulseq.")


@contextmanager
def _real_pypulseq_modules():
    """Undo a redirect of pypulseq in sys.modules for the duration of the block."""
    current = sys.modules.get("pypulseq")
    if current is None or _is_real(current):
        yield
        return

    redirected = {n: m for n, m in sys.modules.items() if _is_pypulseq_name(n)}
    for name in redirected:
        del sys.modules[name]
    if _pypulseq is not None:
        sys.modules["pypulseq"] = _pypulseq
    try:
        yield
    finally:
        for name in [n for n in sys.modules if _is_pypulseq_name(n)]:
            del sys.modules[name]
        sys.modules.update(redirected)


def pypulseq():
    """The real pypulseq module, imported on first use."""
    global _pypulseq
    if _pypulseq is None:
        try:
            with _real_pypulseq_modules():
                module = importlib.import_module("pypulseq")
        except ImportError as e:
            raise ImportError(
                "This function needs pypulseq: pip install pulseqzero[pypulseq]"
            ) from e
        if not _is_real(module):
            raise ImportError("pulseq-zero could not import the real pypulseq")
        _pypulseq = module
    return _pypulseq


@cache
def pypulseq_features() -> SimpleNamespace:
    """Which optional arguments the installed pypulseq supports.

    The conversion to pypulseq (``to_pulseq``) passes these arguments only if
    the installed version has them.
    """
    pp = pypulseq()
    arb_rf_params = inspect.signature(pp.make_arbitrary_rf).parameters
    return SimpleNamespace(
        # pypulseq 1.5+ added freq_ppm / phase_ppm to all pulse factories
        pulse_has_ppm="freq_ppm" in inspect.signature(pp.make_block_pulse).parameters,
        # pypulseq 1.5+ added center and no_signal_scaling to make_arbitrary_rf
        arb_rf_has_center="center" in arb_rf_params,
        arb_rf_has_no_signal_scaling="no_signal_scaling" in arb_rf_params,
        # Martin's pTx pypulseq takes a shim array
        ptx=hasattr(pp, "set_tx_mode"),
        # pypulseq 1.5+ added first/last/oversampling to make_arbitrary_grad
        arb_grad_has_extras="first" in inspect.signature(pp.make_arbitrary_grad).parameters,
        # pypulseq 1.5+ added freq_ppm / phase_ppm to make_adc
        adc_has_ppm="freq_ppm" in inspect.signature(pp.make_adc).parameters,
    )


def import_mr0_modules():
    """MRzeroCore (and torch) for to_mr0, and pulseq-zero's converters."""
    if "MRzeroCore" not in sys.modules:
        try:
            pypulseq()  # MRzeroCore imports pypulseq
        except ImportError:
            pass
        with _real_pypulseq_modules():
            try:
                importlib.import_module("MRzeroCore")
            except ImportError as e:
                raise ImportError(
                    "to_mr0() needs MRzeroCore and torch: pip install pulseqzero[mr0]"
                ) from e
    from . import seq_convert, seq_convert_cached

    return seq_convert, seq_convert_cached
