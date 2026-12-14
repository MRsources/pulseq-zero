from copy import copy
from warnings import warn
from typing import Optional, TypeVar, cast, TypeGuard, overload
from ..opts import Opts
from ..events import TrapGrad, ExtTrapGrad, ArbitraryGrad, Event, Array, Scalar
from ..math import interp
from .._backend import detach_float, is_tensor, ops
import numpy as np

GradType = TypeVar("GradType", bound=TrapGrad | ExtTrapGrad | ArbitraryGrad)


def scale_grad(
    grad: GradType, scale: Scalar, system: Optional[Opts] = None
) -> GradType:
    grad = copy(grad)

    if isinstance(grad, TrapGrad):
        grad.amplitude = scale * grad.amplitude
    elif isinstance(grad, ExtTrapGrad):
        grad.waveform = scale * grad.waveform
    else:
        arb = cast(ArbitraryGrad, grad)
        arb.waveform = scale * arb.waveform
        arb.first = scale * arb.first
        arb.last = scale * arb.last

    return grad


def points_to_waveform(
    amplitudes: Array, grad_raster_time: float, times: np.ndarray
) -> Array:
    """Only differentiable in amplitude; the time regridding is not."""
    if amplitudes.size == 0:
        return np.zeros(1)

    grid = np.arange(
        round(np.min(times) / grad_raster_time),
        round(np.max(times) / grad_raster_time),
    )
    time_grid = grid * grad_raster_time + grad_raster_time / 2

    if is_tensor(amplitudes):
        return interp(x=time_grid, xp=times, fp=amplitudes)
    else:
        return np.interp(x=time_grid, xp=times, fp=amplitudes)


def split_gradient(
    grad: TrapGrad, system: Optional[Opts] = None
) -> tuple[ExtTrapGrad, ExtTrapGrad, ExtTrapGrad]:
    from .make_grad import make_extended_trapezoid

    if not isinstance(grad, TrapGrad):
        raise ValueError(
            "split_gradient is only implemented for trapezoidal gradients, "
            f"{type(grad)} is not supported."
        )

    xs = ops(grad.delay, grad.rise_time, grad.flat_time, grad.fall_time, grad.amplitude)

    def as_tensor(values: list[Scalar]) -> Array:
        return xs.stack(values)

    if system is None:
        system = Opts.default
    times = as_tensor(
        _cumsum(grad.delay, grad.rise_time, grad.flat_time, grad.fall_time)
    )

    ramp_up = make_extended_trapezoid(
        channel=grad.channel,
        system=system,
        times=times[0:2],
        amplitudes=as_tensor([0, grad.amplitude]),
        skip_check=True,
    )

    flat_top = make_extended_trapezoid(
        channel=grad.channel,
        system=system,
        times=times[1:3],
        amplitudes=as_tensor([grad.amplitude, grad.amplitude]),
        skip_check=True,
    )

    ramp_down = make_extended_trapezoid(
        channel=grad.channel,
        system=system,
        times=times[2:4],
        amplitudes=as_tensor([grad.amplitude, 0]),
        skip_check=True,
    )

    return ramp_up, flat_top, ramp_down


@overload
def split_gradient_at(
    grad: ArbitraryGrad,
    time_point: float,
    system: Optional[Opts] = ...,
) -> ArbitraryGrad | tuple[ArbitraryGrad, ArbitraryGrad]: ...
@overload
def split_gradient_at(
    grad: TrapGrad | ExtTrapGrad,
    time_point: float,
    system: Optional[Opts] = ...,
) -> tuple[ExtTrapGrad, ExtTrapGrad]: ...
def split_gradient_at(
    grad: TrapGrad | ExtTrapGrad | ArbitraryGrad,
    time_point: float,
    system: Optional[Opts] = None,
) -> (
    ArbitraryGrad
    | tuple[ExtTrapGrad, ExtTrapGrad]
    | tuple[ArbitraryGrad, ArbitraryGrad]
):
    from .make_grad import make_extended_trapezoid, make_arbitrary_grad

    if system is None:
        system = Opts.default

    grad_raster_time = system.grad_raster_time

    # Snap the split line to the raster grid to avoid round-trip rounding errors
    time_point = round(round(time_point / grad_raster_time) * grad_raster_time, 6)

    if isinstance(grad, ArbitraryGrad):
        if grad.oversampling:
            raise NotImplementedError(
                "split_gradient_at() does not support oversampled gradients."
            )
        # map time_point to index in gradient waveform
        cut = round((time_point - float(grad.delay)) / grad_raster_time)
        if cut <= 0 or cut >= len(grad.waveform):
            return grad

        # We place the split line in between samples - amplitude is average
        amp_cut = 0.5 * (grad.waveform[cut - 1] + grad.waveform[cut])
        grad1 = make_arbitrary_grad(
            channel=grad.channel,
            waveform=grad.waveform[:cut],
            delay=grad.delay,
            first=grad.first,
            last=amp_cut,
            system=system,
        )
        grad2 = make_arbitrary_grad(
            channel=grad.channel,
            waveform=grad.waveform[cut:],
            delay=time_point,
            first=amp_cut,
            last=grad.last,
            system=system,
        )
        return grad1, grad2

    # TrapGrad / ExtTrapGrad: split the piecewise-linear shape at the cut line,
    # inserting the interpolated value there. Differentiable in amplitudes and timing.
    t_abs, amp = _control_points(grad)
    if time_point >= detach_float(t_abs[-1]):
        raise ValueError(
            "Splitting of gradient at time point after the end of gradient."
        )
    if time_point <= detach_float(t_abs[0]):
        raise ValueError(
            "Splitting of gradient at time point before the start of gradient."
        )

    xs = ops(t_abs, amp)
    tp = xs.asarray([time_point], dtype=t_abs.dtype)
    amp_tp = interp(tp, t_abs, amp)
    left = t_abs < time_point - 1e-9
    right = t_abs > time_point + 1e-9

    grad1 = make_extended_trapezoid(
        channel=grad.channel,
        system=system,
        times=xs.cat([t_abs[left], tp]),
        amplitudes=xs.cat([amp[left], amp_tp]),
        skip_check=True,
    )
    grad2 = make_extended_trapezoid(
        channel=grad.channel,
        system=system,
        times=xs.cat([tp, t_abs[right]]),
        amplitudes=xs.cat([amp_tp, amp[right]]),
        skip_check=True,
    )
    return grad1, grad2


def add_gradients(
    grads: list[TrapGrad | ExtTrapGrad | ArbitraryGrad],
    max_grad: Scalar = 0,
    max_slew: Scalar = 0,
    system: Optional[Opts] = None,
) -> TrapGrad | ExtTrapGrad | ArbitraryGrad:
    from .make_grad import make_trapezoid, make_arbitrary_grad, make_extended_trapezoid

    warn(
        "add_gradients() was written with the help of LLMs; the pypulseq code "
        "is a port of MATLAB code and broken in some circumstances. This code "
        "aims to be a sensible implementation, not a 1:1 replica of pypulseq."
    )

    if len(grads) == 0:
        raise ValueError("No gradients specified")
    if len(grads) == 1:
        # Shallow copy: deepcopy would raise on non-leaf tensor fields (e.g. an
        # amplitude derived from an optimized parameter).
        return copy(grads[0])

    # all gradients must have the same channel
    channel = grads[0].channel
    if channel not in ["x", "y", "z"]:
        raise ValueError(
            f"Invalid channel. Must be one of `x`, `y` or `z`. Passed: {channel}"
        )
    if not all(g.channel == channel for g in grads):
        raise ValueError("Cannot add gradients on different channels.")

    # The upstream PyPulseq routine for oversampled grads is broken.
    if any(isinstance(g, ArbitraryGrad) and g.oversampling for g in grads):
        raise NotImplementedError(
            "add_gradients() does not support oversampled gradients."
        )

    # set defaults
    if system is None:
        system = Opts.default
    if max_grad <= 0:
        max_grad = cast(float, system.max_grad)
    if max_slew <= 0:
        max_slew = cast(float, system.max_slew)

    # =========================================================================
    # Check if we have a set of traps with the same timing
    # =========================================================================
    if (
        _all_traps(grads)
        and all(g.rise_time == grads[0].rise_time for g in grads)
        and all(g.flat_time == grads[0].flat_time for g in grads)
        and all(g.fall_time == grads[0].fall_time for g in grads)
        and all(g.delay == grads[0].delay for g in grads)
    ):
        grad = make_trapezoid(
            grads[0].channel,
            amplitude=sum(g.amplitude for g in grads),
            rise_time=grads[0].rise_time,
            flat_time=grads[0].flat_time,
            fall_time=grads[0].fall_time,
            delay=grads[0].delay,
            system=system,
        )
        return grad

    # =========================================================================
    # Only trapezoids and extended trapezoids (no arbitrary grads): join their
    # piecewise-linear shapes on the union of all control-point times.
    # =========================================================================
    if not any(isinstance(g, ArbitraryGrad) for g in grads):
        shapes = [_control_points(g) for g in grads]
        xs = ops(*(a for shape in shapes for a in shape))
        shapes = [(xs.asarray(tt), xs.asarray(wf)) for tt, wf in shapes]

        # A shape with a non-zero leading edge (e.g. a piece from
        # split_gradient_at) must turn on *just after* its start, otherwise it
        # double-counts with the neighbouring piece it abuts. Nudge its first
        # time past the shared boundary by a few ULPs: small enough that the merge
        # below collapses the extra point (so the seam stays exact), large enough
        # to register and push the boundary strictly outside the support.
        start = min(detach_float(tt[0]) for tt, _ in shapes)

        def _nudge(tt, wf):
            if detach_float(wf[0]) == 0.0 or detach_float(tt[0]) <= start:
                return tt, wf
            eps = 8 * xs.eps(tt) * abs(tt[:1])
            return xs.cat([tt[:1] + eps, tt[1:]]), wf

        shapes = [_nudge(tt, wf) for tt, wf in shapes]

        # Union time axis: sorted, with near-coincident points merged away.
        # (Timing gradients are exact except when two breakpoints exactly
        # coincide, where the merge makes the area non-smooth.)
        times = xs.sort(xs.cat([tt for tt, _ in shapes]))
        keep = xs.cat([xs.asarray([True]), xs.diff(times) > 1e-9])
        times = times[keep]

        # Each shape contributes 0 outside its own support; superimpose them.
        # tol=0: the axis is built from these exact times, so a strict boundary
        # makes abutting pieces concatenate instead of summing at the seam.
        amplitudes = xs.stack(
            [interp(times, tt, wf, left=0, right=0, tol=0.0) for tt, wf in shapes]
        ).sum(0)

        return make_extended_trapezoid(
            channel=channel, amplitudes=amplitudes, times=times, system=system
        )

    # =========================================================================
    # At least one arbitrary gradient: rasterize all shapes and superimpose.
    # =========================================================================
    common_delay = min(g.delay for g in grads)
    total_duration = max(g.duration for g in grads)
    n = round((float(total_duration) - float(common_delay)) / system.grad_raster_time)
    shapes = [_control_points(g) for g in grads]
    xs = ops(*(a for shape in shapes for a in shape))
    grid = (xs.arange(n) + 0.5) * system.grad_raster_time
    waveform = xs.stack(
        [interp(grid, tt - common_delay, wf, left=0, right=0) for tt, wf in shapes]
    ).sum(0)

    # first/last are the summed edge values of the shapes that actually start at
    # common_delay / end at total_duration.
    first = sum(g.first for g in grads if float(g.delay) == float(common_delay))
    last = sum(g.last for g in grads if float(g.duration) == float(total_duration))

    return make_arbitrary_grad(
        channel=channel,
        waveform=waveform,
        system=system,
        max_slew=max_slew,
        max_grad=max_grad,
        delay=common_delay,
        first=first,
        last=last,
    )


def rotate(
    *args: Event,
    angle: Scalar,
    axis: str,
    system: Optional[Opts] = None,
) -> list[Event]:
    """Rotate gradient(s) about `axis` by `angle` (radians).

    This port was written by Claude Code and might not be up to the same quality standards as the rest of pulseq-zero.

    Gradients parallel to the rotation axis and non-gradient events pass through
    unchanged. `angle` may be a torch tensor so the rotation is differentiable.
    """
    if axis not in ["x", "y", "z"]:
        raise ValueError(f"axis must be 'x', 'y', or 'z'. Got: {axis}")
    if system is None:
        system = Opts.default

    remaining = ["x", "y", "z"]
    remaining.remove(axis)
    ax1, ax2 = remaining

    xs = ops(angle)
    cos_a = xs.cos(xs.asarray(angle, dtype=float))
    sin_a = xs.sin(xs.asarray(angle, dtype=float))

    bypass: list[Event] = []
    on_ax1: list[TrapGrad | ExtTrapGrad | ArbitraryGrad] = []
    on_ax2: list[TrapGrad | ExtTrapGrad | ArbitraryGrad] = []

    for event in args:
        if (
            not isinstance(event, (TrapGrad, ExtTrapGrad, ArbitraryGrad))
            or event.channel == axis
        ):
            bypass.append(event)
        elif event.channel == ax1:
            on_ax1.append(event)
        else:
            on_ax2.append(event)

    # ax1 -> cos(a)*ax1 + sin(a)*ax2
    # ax2 -> -sin(a)*ax1 + cos(a)*ax2
    new_ax1: list[TrapGrad | ExtTrapGrad | ArbitraryGrad] = []
    new_ax2: list[TrapGrad | ExtTrapGrad | ArbitraryGrad] = []
    max_mag = 0.0

    for g in on_ax1:
        max_mag = max(max_mag, _get_abs_mag(g))
        new_ax1.append(scale_grad(g, cos_a))
        g2 = scale_grad(g, sin_a)
        g2.channel = ax2
        new_ax2.append(g2)

    for g in on_ax2:
        max_mag = max(max_mag, _get_abs_mag(g))
        new_ax2.append(scale_grad(g, cos_a))
        g1 = scale_grad(g, -sin_a)
        g1.channel = ax1
        new_ax1.append(g1)

    threshold = 1e-6 * max_mag

    new_ax1 = [g for g in new_ax1 if _get_abs_mag(g) >= threshold]
    new_ax2 = [g for g in new_ax2 if _get_abs_mag(g) >= threshold]

    result: list[TrapGrad | ExtTrapGrad | ArbitraryGrad] = []
    if new_ax1:
        result.append(add_gradients(new_ax1, system=system))
    if new_ax2:
        result.append(add_gradients(new_ax2, system=system))

    result = [g for g in result if _get_abs_mag(g) >= threshold]

    return [*bypass, *result]


# =============================================================================
# Helper functions, not exported directly
# =============================================================================


def _get_abs_mag(grad: TrapGrad | ExtTrapGrad | ArbitraryGrad) -> float:
    if isinstance(grad, TrapGrad):
        return abs(detach_float(grad.amplitude))
    waveform = grad.waveform.detach() if is_tensor(grad.waveform) else np.asarray(grad.waveform)
    return float(abs(waveform).max())


def _all_traps(grads) -> TypeGuard[list[TrapGrad]]:
    return all(isinstance(g, TrapGrad) for g in grads)


def _cumsum(*args: Scalar) -> list[Scalar]:
    result = [args[0]]
    for arg in args[1:]:
        result.append(result[-1] + arg)
    return result


def _control_points(
    g: TrapGrad | ExtTrapGrad | ArbitraryGrad,
) -> tuple[Array, Array]:
    """A gradient as piecewise-linear control points (absolute times, amplitudes);
    tensors if any field is one, keeping autograd (stack promotes dtypes),
    numpy arrays otherwise."""
    if isinstance(g, TrapGrad):
        if g.flat_time > 0:  # trapezoid
            tt = _cumsum(g.delay, g.rise_time, g.flat_time, g.fall_time)
            wf = [0.0, g.amplitude, g.amplitude, 0.0]
        else:  # triangle
            tt = _cumsum(g.delay, g.rise_time, g.fall_time)
            wf = [0.0, g.amplitude, 0.0]
        xs = ops(*tt, *wf)
        return xs.stack(tt), xs.stack(wf)
    if isinstance(g, ExtTrapGrad):
        # absolute times and per-point amplitudes stored verbatim
        xs = ops(g._times, g.waveform)
        return xs.asarray(g._times), xs.asarray(g.waveform)
    # ArbitraryGrad: its samples define a piecewise-linear shape at absolute times.
    xs = ops(g.delay, g.waveform)
    return xs.asarray(g.delay) + xs.asarray(g.tt), xs.asarray(g.waveform)
