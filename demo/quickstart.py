"""Pulseq-zero quickstart: define, export, simulate and optimize one sequence.

This is the complete version of the examples in the README, §2 Usage.

1. A spoiled gradient echo (GRE) is defined as a function of TR and TE.
2. It is exported to a ``.seq`` file and simulated with MR-zero.
3. A target image is simulated at TE = 10 ms. Starting from TE = 4 ms,
   TE is optimized with gradient descent until the image matches the target.
   Any other sequence parameter can be made a tensor in the same way.
4. The optimized sequence is exported with the same function.

Run from the repository root:

    uv run --group dev python demo/quickstart.py

Expected output: the timing check passes, ``gre.seq`` and ``gre_optim.seq``
are written to the current directory, the loss falls by several orders of
magnitude, TE converges to about 10 ms, and a figure shows the target, the
initial and the optimized image (saved as ``quickstart.png``).
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import MRzeroCore as mr0
import numpy as np
import torch

import pulseqzero as pp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phantom import load_brain  # noqa: E402

N = 64        # matrix size
FOV = 200e-3  # field of view [m]


# --- 1. Define the sequence as a function ------------------------------------
# The body is plain PyPulseq. With `import pypulseq as pp` instead of
# `import pulseqzero as pp`, the same function builds a PyPulseq sequence.
def my_gre_seq(TR, TE, flip_deg=15.0):
    system = pp.Opts(
        max_grad=28, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s",
        rf_ringdown_time=20e-6, rf_dead_time=100e-6, adc_dead_time=20e-6,
    )
    seq = pp.Sequence(system)

    rf = pp.make_block_pulse(
        flip_angle=flip_deg * np.pi / 180, duration=1e-3, system=system,
        use="excitation",
    )
    gx = pp.make_trapezoid(channel="x", flat_area=N / FOV, flat_time=2e-3, system=system)
    adc = pp.make_adc(num_samples=N, duration=gx.flat_time, delay=gx.rise_time, system=system)
    gx_pre = pp.make_trapezoid(channel="x", area=-gx.area / 2, duration=1e-3, system=system)
    gx_spoil = pp.make_trapezoid(channel="x", area=2 * N / FOV, duration=1e-3, system=system)

    # Fill delays so that TE is measured from the RF center to the k-space
    # center and TR from one excitation to the next.
    rf_center = rf.delay + pp.calc_rf_center(rf)[0]
    delay_TE = TE - (pp.calc_duration(rf) - rf_center) - pp.calc_duration(gx_pre) - gx.rise_time - gx.flat_time / 2
    # Block durations must lie on the block raster. pp.round rounds like
    # torch.round but passes the derivative through (straight-through).
    raster = system.block_duration_raster
    delay_TE = raster * pp.round(delay_TE / raster)
    delay_TR = TR - pp.calc_duration(rf) - pp.calc_duration(gx_pre) - delay_TE - pp.calc_duration(gx) - pp.calc_duration(gx_spoil)

    for i in range(N):
        gy = pp.make_trapezoid(channel="y", area=(i - N / 2) / FOV, duration=1e-3, system=system)
        gy_re = pp.make_trapezoid(channel="y", area=-(i - N / 2) / FOV, duration=1e-3, system=system)
        seq.add_block(rf)
        seq.add_block(gx_pre, gy)
        seq.add_block(pp.make_delay(delay_TE))
        seq.add_block(gx, adc)
        seq.add_block(gx_spoil, gy_re)
        seq.add_block(pp.make_delay(delay_TR))

    seq.set_definition("FOV", [FOV, FOV, 8e-3])
    return seq


# --- 2. Simulate with MR-zero -------------------------------------------------
def simulate(seq, sim_data):
    mr0_seq = seq.to_mr0()
    graph = mr0.compute_graph(mr0_seq, sim_data)
    signal = mr0.execute_graph(graph, mr0_seq, sim_data, print_progress=False)
    return mr0.reco_adjoint(signal, mr0_seq.get_kspace(), (N, N, 1), (FOV, FOV, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--TR", type=float, default=20e-3, help="TR [s] (default: 20e-3)")
    parser.add_argument("--TE", type=float, default=4e-3, help="initial TE [s] (default: 4e-3)")
    parser.add_argument("--target-TE", type=float, default=10e-3, help="TE of the target image [s] (default: 10e-3)")
    parser.add_argument("--iters", type=int, default=40, help="optimization iterations (default: 40)")
    parser.add_argument("--phantom", default=None, help="phantom file (.mat or .npz); default: MR-zero brain, downloaded once")
    parser.add_argument("--no-show", action="store_true", help="save the figure without opening a window")
    args = parser.parse_args()

    sim_data = load_brain(args.phantom, (N, N))

    # Export: goes through the installed PyPulseq.
    seq = my_gre_seq(args.TR, args.TE)
    ok, report = seq.check_timing()
    print("Timing check passed" if ok else "Timing check failed:\n" + "\n".join(map(str, report)))
    seq.write("gre.seq")
    print("Wrote gre.seq")

    with torch.no_grad():
        target = simulate(my_gre_seq(args.TR, args.target_TE), sim_data)
        initial = simulate(my_gre_seq(args.TR, args.TE), sim_data)

    # --- 3. Optimize sequence parameters with PyTorch -------------------------
    def my_loss(reco):
        return ((reco.abs() - target.abs()) ** 2).mean() / (target.abs() ** 2).mean()

    TR = args.TR
    TE = torch.tensor(args.TE, requires_grad=True)
    optimizer = torch.optim.Adam([TE], lr=1e-3, betas=(0.5, 0.9))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.93)

    for i in range(args.iters):
        optimizer.zero_grad()
        loss = my_loss(simulate(my_gre_seq(TR, TE), sim_data))
        loss.backward()
        optimizer.step()
        scheduler.step()
        print(f"{i + 1:3d}/{args.iters}: loss = {loss.item():.2e}, "
              f"TE = {TE.item() * 1e3:.2f} ms")

    # --- 4. Export the optimized sequence with the same function --------------
    my_gre_seq(TR, TE.item()).write("gre_optim.seq")
    print("Wrote gre_optim.seq")

    with torch.no_grad():
        optimized = simulate(my_gre_seq(TR, TE), sim_data)

    plt.figure(figsize=(10, 3.5))
    for k, (title, img) in enumerate([
        (f"target (TE = {args.target_TE * 1e3:.1f} ms)", target),
        (f"initial (TE = {args.TE * 1e3:.1f} ms)", initial),
        (f"optimized (TE = {TE.item() * 1e3:.1f} ms)", optimized),
    ]):
        plt.subplot(1, 3, k + 1)
        plt.title(title)
        mr0.util.imshow(img.abs(), vmin=0, vmax=target.abs().max(), cmap="gray")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("quickstart.png", dpi=120)
    print("Wrote quickstart.png")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
