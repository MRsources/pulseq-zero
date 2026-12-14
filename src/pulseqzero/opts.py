"""System limits and constants of pypulseq, without importing pypulseq.

`Opts` mirrors `pypulseq.Opts` (v1.5): same arguments, unit conversion,
defaults and `set_as_default()`. pypulseq itself is only needed to export to a
pypulseq sequence; `Opts.to_pulseq()` converts the limits for that.

Deliberate difference: pypulseq converts `max_slew` with `to_unit="Hz/m"`, a
gradient unit; here it is `"Hz/m/s"`. The value is the same (both are the
standard units), only the unit is the right one.
"""

import math

import numpy as np

# Same value as pypulseq.eps: 1e-9 for float64
eps = 10 ** np.floor(np.log10(np.spacing(1e6) * 10))

_GRAD_UNITS = ["Hz/m", "mT/m", "rad/ms/mm"]
_SLEW_UNITS = ["Hz/m/s", "mT/m/ms", "T/m/s", "rad/ms/mm/ms"]


def convert(from_value, from_unit: str, gamma: float = 42.576e6, to_unit: str = ""):
    """Convert a gradient amplitude or slew rate, like `pypulseq.convert`."""
    if from_unit not in _GRAD_UNITS + _SLEW_UNITS:
        raise ValueError(
            "Invalid from_unit. Must be one of 'Hz/m', 'mT/m', or 'rad/ms/mm' for gradients;"
            "or must be one of 'Hz/m/s', 'mT/m/ms', 'T/m/s', 'rad/ms/mm/ms' for slew rate."
        )
    if to_unit != "" and to_unit not in _GRAD_UNITS + _SLEW_UNITS:
        raise ValueError(
            "Invalid to_unit. Must be one of 'Hz/m/s', 'mT/m/ms', 'T/m/s', 'rad/ms/mm/ms' for gradients;"
            "or must be one of 'Hz/m/s', 'mT/m/ms', 'T/m/s', 'rad/ms/mm/ms' for slew rate.."
        )
    if to_unit == "":
        to_unit = _GRAD_UNITS[0] if from_unit in _GRAD_UNITS else _SLEW_UNITS[0]

    # to standard units (Hz/m, Hz/m/s)
    if from_unit in ("Hz/m", "Hz/m/s"):
        standard = from_value
    elif from_unit == "mT/m":
        standard = from_value * 1e-3 * gamma
    elif from_unit == "rad/ms/mm":
        standard = from_value * 1e6 / (2 * np.pi)
    elif from_unit in ("mT/m/ms", "T/m/s"):
        standard = from_value * gamma
    else:  # rad/ms/mm/ms
        standard = from_value * 1e9 / (2 * np.pi)

    if to_unit in ("Hz/m", "Hz/m/s"):
        return standard
    if to_unit == "mT/m":
        return 1e3 * standard / gamma
    if to_unit == "rad/ms/mm":
        return standard * 2 * np.pi * 1e-6
    if to_unit in ("mT/m/ms", "T/m/s"):
        return standard / gamma
    return standard * 2 * np.pi * 1e-9  # rad/ms/mm/ms


class Opts:
    """System limits of an MR scanner, a copy of `pypulseq.Opts`.

    Amplitudes are stored in Hz/m and slew rates in Hz/m/s. Unset arguments
    are taken from `Opts.default`, which `set_as_default()` replaces.
    """

    default: "Opts"

    def __init__(
        self,
        adc_dead_time: float | None = None,
        adc_raster_time: float | None = None,
        block_duration_raster: float | None = None,
        gamma: float | None = None,
        grad_raster_time: float | None = None,
        grad_unit: str = "Hz/m",
        max_grad: float | None = None,
        max_slew: float | None = None,
        rf_dead_time: float | None = None,
        rf_raster_time: float | None = None,
        rf_ringdown_time: float | None = None,
        adc_samples_limit: int | None = None,
        adc_samples_divisor: int | None = None,
        rise_time: float | None = None,
        slew_unit: str = "Hz/m/s",
        B0: float | None = None,  # noqa: N803
    ):
        if grad_unit not in _GRAD_UNITS:
            raise ValueError(
                f"Invalid gradient unit. Must be one of 'Hz/m', 'mT/m' or 'rad/ms/mm'. Passed: {grad_unit}"
            )
        if slew_unit not in _SLEW_UNITS:
            raise ValueError(
                f"Invalid slew rate unit. Must be one of 'Hz/m/s', 'mT/m/ms', 'T/m/s' or 'rad/ms/mm/ms'. "
                f"Passed: {slew_unit}"
            )

        default = Opts.__dict__.get("default")

        def get(value, name):
            return getattr(default, name) if value is None else value

        if gamma is None:
            gamma = default.gamma

        if max_grad is not None:
            max_grad = convert(max_grad, grad_unit, gamma=abs(gamma), to_unit="Hz/m")
        else:
            max_grad = default.max_grad

        if max_slew is not None:
            max_slew = convert(max_slew, slew_unit, gamma=abs(gamma), to_unit="Hz/m/s")
        else:
            max_slew = default.max_slew

        if rise_time is not None:
            max_slew = max_grad / rise_time

        self.max_grad = max_grad
        self.max_slew = max_slew
        self.rise_time = rise_time
        self.rf_dead_time = get(rf_dead_time, "rf_dead_time")
        self.rf_ringdown_time = get(rf_ringdown_time, "rf_ringdown_time")
        self.adc_dead_time = get(adc_dead_time, "adc_dead_time")
        self.adc_raster_time = get(adc_raster_time, "adc_raster_time")
        self.rf_raster_time = get(rf_raster_time, "rf_raster_time")
        self.grad_raster_time = get(grad_raster_time, "grad_raster_time")
        self.block_duration_raster = get(block_duration_raster, "block_duration_raster")
        self.adc_samples_limit = get(adc_samples_limit, "adc_samples_limit")
        self.adc_samples_divisor = get(adc_samples_divisor, "adc_samples_divisor")
        self.gamma = gamma
        self.B0 = get(B0, "B0")

    def set_as_default(self):
        Opts.default = self

    @classmethod
    def reset_default(cls):
        cls.default = cls.__new__(cls)
        cls.default.__dict__.update(
            max_grad=convert(40, "mT/m"),
            max_slew=convert(170, "T/m/s"),
            rise_time=None,
            rf_dead_time=0,
            rf_ringdown_time=0,
            adc_dead_time=0,
            adc_raster_time=100e-9,
            rf_raster_time=1e-6,
            grad_raster_time=10e-6,
            block_duration_raster=10e-6,
            adc_samples_limit=0,
            adc_samples_divisor=4,
            gamma=42576000,
            B0=1.5,
        )

    def __str__(self) -> str:
        s = [f"{key}: {value}" for key, value in vars(self).items()]
        return "System limits:\n" + "\n".join(s)

    def to_pulseq(self):
        """The same system limits as a `pypulseq.Opts`, for pypulseq functions.

        The attributes are copied as they are: they are already converted, so
        `pypulseq.Opts.__init__` is not called again.
        """
        from ._imports import pypulseq

        pp_opts = pypulseq().Opts.__new__(pypulseq().Opts)
        pp_opts.__dict__.update(vars(self))
        return pp_opts


Opts.reset_default()


# =============================================================================
# Labels and RF uses, as in pypulseq.supported_labels_rf_use (v1.5)
# =============================================================================

# Order is significant: labels are written with their 1-based index as id
_SUPPORTED_LABELS = (
    "SLC", "SEG", "REP", "AVG", "SET", "ECO", "PHS", "LIN", "PAR", "ACQ",
    "NAV", "REV", "SMS", "REF", "IMA", "NOISE", "PMC", "NOROT", "NOPOS",
    "NOSCL", "ONCE", "TRID",
)


def get_supported_labels() -> tuple[str, ...]:
    return _SUPPORTED_LABELS


def get_supported_rf_uses() -> tuple[str, str, str, str, str, str, str]:
    return (
        "excitation", "refocusing", "inversion", "saturation",
        "preparation", "other", "undefined",
    )


def _check_delay(d: float) -> None:
    """The check of `pypulseq.make_delay`."""
    if not math.isfinite(d) or d < 0:
        raise ValueError(f"Delay {d * 1e3:.2f} ms is invalid")
