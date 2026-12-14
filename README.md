# Pulseq-zero

Pulseq-zero allows to define MRI sequences with the Python[^1] port of Pulseq[^2]: PyPulseq[^3], and use them within MR-zero[^4].
This way they are deeply integrated in a differentiable digital twin, enabling not only the simulation of the defined sequence but also the efficient optimization of any sequence parameter and any loss function, using the power of PyTorch[^5] and gradient-descent with backpropagation.

Pulseq-zero uses PDG[^6], a fast, analytical and physically exact simulation model that calculates signals that are comparable to in-vivo measurements within seconds.
At the same time, the required changes to the sequence code are minimal: Pulseq-zero builds on PyPulseq and exports the optimized sequence through the installed PyPulseq, without modifying it.


## Table of contents

1. [General Information](#1-general-information)
2. [Usage](#2-usage)
3. [Development](#3-development)
4. [API](#4-api)
5. [References](#5-references)


## 1. General Information

Pulseq-zero is hosted on [PyPI](https://pypi.org/project/pulseqzero/). Install it with all optional dependencies:
```bash
pip install "pulseqzero[all]"
```

**Python version.** Use **Python 3.12 or 3.13**. Pulseq-zero itself runs on Python 3.10 – 3.15 (tested in CI on Linux), but `pydisseqt`, a compiled dependency of MRzeroCore, provides prebuilt packages for Windows, macOS and Linux only for Python 3.11 – 3.13 (3.10: no macOS; 3.14: Windows only; 3.15: none). On other combinations, pip builds `pydisseqt` from source, which needs a [Rust toolchain](https://rustup.rs/) and, on Windows, the Microsoft C++ Build Tools (the build otherwise fails with a missing `link.exe`).

**Dependencies.** Only `numpy>=1.22` is required: building a sequence and writing its `.seq` file needs nothing else. The other dependencies are optional extras, imported only where they are used, so `import pulseqzero` stays fast:

| Extra | Installs | Needed for |
|---|---|---|
| `torch` | `torch>=2.3` | Differentiable parameters (torch tensors). pulseq-zero does not import torch itself: a script that passes tensors has imported it, and the functions then compute with torch so that gradients flow. Without tensors, everything runs on numpy. |
| `mr0` | `MRzeroCore>=1.0` (`>=1.4` on Python 3.10 and 3.15), `torch>=2.3` | `seq.to_mr0()` |
| `pypulseq` | `pypulseq>=1.5` | `seq.to_pypulseq()` and everything built on it: `seq.plot()`, `test_report()`, `calculate_kspace()`, `waveforms()`, ..., `write(use_installed_pypulseq_export=True)`, `calc_rf_bandwidth()` |
| `all` | all of the above | |

`pip install "pulseqzero[mr0]"` etc. picks single extras. A missing extra raises an `ImportError` that names it. These lower bounds are tested, so pulseq-zero fits into existing environments without forcing upgrades. Nothing else has to be installed manually, with two optional exceptions:
- `matplotlib`, needed for `seq.plot()` and the demos.
- A specific PyTorch build (CUDA or CPU-only): install it from the [PyTorch index](https://pytorch.org/get-started/locally/) *before* pulseq-zero.

PyPulseq 1.4.x is not supported. Version-specific arguments of newer PyPulseq releases (`freq_ppm`, `no_signal_scaling`, `use_block_cache`, …) are detected when pypulseq is first used, so pulseq-zero adapts to them.

Upgrading from pulseq-zero 0.x? See [Migration from 0.x](#migration-from-0x) at the end of §2; new users can skip it.

Pulseq-zero was displayed at [ESMRMB 2024](https://www.esmrmb2024.org/)!
You can view the abstract here: [abstract/abstract.md](abstract/abstract.md).
This project is affiliated with MR-zero and PDG but none of the other technologies.
It relies on the following amazing projects:
- [Python](https://www.python.org/) is the programming language used for Pulseq-zero
- [Pulseq](https://pubmed.ncbi.nlm.nih.gov/27271292/) is a vendor-agnostic library and file format for sequence definition and transfer to real systems
- [PyPulseq](https://joss.theoj.org/papers/10.21105/joss.01725) is the port of Pulseq to Python
- [MR-zero](https://onlinelibrary.wiley.com/doi/full/10.1002/mrm.28727) is a digital twin of the full measurement and reconstruction pipeline for sequence optimization and discovery
- [PyTorch](https://arxiv.org/abs/1912.01703) is an ecosystem of tools for efficient tensor math with GPU accelleration, autograd through backpropagation and a wide variety of optimizers
- [PDG](https://onlinelibrary.wiley.com/doi/full/10.1002/mrm.30055) (short for Phase Distribution Graphs) is a state-of-the-art Bloch simulation that produces accurate MRI signals for any sequence, orders of magnitude faster than other approaches


## 2. Usage

Pulseq-zero builds on PyPulseq and provides the same functions. A PyPulseq script runs under pulseq-zero by changing one import, or without any change (see [Reuse an unmodified PyPulseq script](#reuse-an-unmodified-pypulseq-script)). The same script then writes `.seq` files *and* is simulated and optimized differentiably by MR-zero — no context managers, no mode flags.

The only difference is the import:

<table>
<tr><th>With PyPulseq</th><th>With Pulseq-zero</th></tr>
<tr><td>

```python
import pypulseq as pp

seq = pp.Sequence()
seq.add_block(pp.make_delay(10e-3))
print(seq.duration()[0])
```

</td><td>

```python
import pulseqzero as pp

seq = pp.Sequence()
seq.add_block(pp.make_delay(10e-3))
print(seq.duration()[0])
```

</td></tr>
</table>

Both print `0.01`: a sequence of one block, a 10 ms delay.

The examples below are taken from [demo/quickstart.py](demo/quickstart.py), which runs them end to end:

```bash
uv run --group dev python demo/quickstart.py     # or: python demo/quickstart.py
```

### Define the sequence as a function

Wrap the sequence code in a function so the same definition can drive both `.seq` export and MR-zero simulation / optimization. Every argument can later be a PyTorch tensor:

```python
def my_gre_seq(TR, TE):
    seq = pp.Sequence(system)
    # ... create RF pulse, gradients and ADC as in any PyPulseq script ...
    for i in range(64):
        # ...
        seq.add_block(pp.make_delay(delay_TE))  # delays computed from TE and TR
        # ...
    return seq
```

The full 64 × 64 spoiled gradient echo is `my_gre_seq` in [demo/quickstart.py](demo/quickstart.py).

### Reuse an unmodified PyPulseq script

You don't have to change the script at all. If a sequence script reads `import pypulseq as pp`, two lines in the calling script replace the `pypulseq` module with pulseq-zero, so that the sequence script uses pulseq-zero without knowing it. Use this to optimize existing scripts, such as the PyPulseq examples, without editing them:

```python
import sys
import pulseqzero
sys.modules["pypulseq"] = pulseqzero

from my_existing_pypulseq_script import main  # its `import pypulseq as pp` now resolves to pulseqzero
seq = main()
seq.to_mr0()   # differentiable — no edits to the sequence script
```

The [demo/](demo/) workspace uses exactly this pattern: [demo/write_tse.py](demo/write_tse.py) is a near-verbatim copy of the PyPulseq 1.5 upstream TSE example and still imports `pypulseq`; [demo/main.py](demo/main.py) replaces the module before importing it and gets a differentiable sequence.

**Caveats.** The replacement must run before the downstream script is first imported. `from pypulseq.submod import X` (submodule access, e.g. `pypulseq.convert`) will fail unless pulseq-zero mirrors `submod` — top-level `import pypulseq` and `from pypulseq import foo` both work. [tests/redirect.py](tests/redirect.py) has a ~40-line import finder that serves those too, if you need one (`write_haste.py` imports that way). Calls to entry points pulseq-zero deliberately doesn't wrap (adiabatic pulses, sigpy, SLR, etc.) still raise `NotImplementedError` with a named workaround (see §4).

### Application

- **Export a `.seq` file and plot** (`seq.write()` uses pulseq-zero's own writer; `seq.plot()` goes through PyPulseq, emits a one-off translation warning so you notice if it fires inside a hot loop, and needs `matplotlib`):
  ```python
  seq = my_gre_seq(20e-3, 4e-3)
  seq.plot()
  seq.write("gre.seq")
  ```
- **Simulate with MR-zero**. The simulation needs a phantom; [demo/phantom.py](demo/phantom.py) downloads the brain phantom of MR-zero (180 kB) on first use:
  ```python
  import MRzeroCore as mr0
  from phantom import load_brain  # demo/phantom.py

  sim_data = load_brain(size=(64, 64))

  def simulate(seq, sim_data):
      mr0_seq = seq.to_mr0()
      graph = mr0.compute_graph(mr0_seq, sim_data)
      signal = mr0.execute_graph(graph, mr0_seq, sim_data)
      return mr0.reco_adjoint(signal, mr0_seq.get_kspace(), (64, 64, 1), (0.2, 0.2, 1))

  target = simulate(my_gre_seq(20e-3, 10e-3), sim_data)  # image at TE = 10 ms
  ```
- **Optimize sequence parameters with PyTorch**. Any argument of the sequence function can be a tensor; here TE is optimized so that the image matches the target:
  ```python
  import torch

  def my_loss(reco):
      return ((reco.abs() - target.abs()) ** 2).mean() / (target.abs() ** 2).mean()

  TE = torch.tensor(4e-3, requires_grad=True)
  optimizer = torch.optim.Adam([TE], lr=1e-3, betas=(0.5, 0.9))
  scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.93)

  for _ in range(40):
      optimizer.zero_grad()
      loss = my_loss(simulate(my_gre_seq(20e-3, TE), sim_data))
      loss.backward()
      optimizer.step()
      scheduler.step()

  # After optimization: export using the same function.
  my_gre_seq(20e-3, TE.item()).write("gre_optim.seq")
  ```
  Expected: the loss falls from about 9e-2 to below 1e-6 and TE converges to 10.0 ms. [demo/quickstart.py](demo/quickstart.py) prints every iteration and saves the target, initial and optimized image to `quickstart.png`. Options: `--TR`, `--TE`, `--target-TE`, `--iters`, `--phantom` (see `--help`).

### Migration from 0.x

Only relevant if you used pulseq-zero 0.x; new users can skip this. The mode-switching facade has been removed:

| pulseq-zero 0.x | pulseq-zero 1.x |
| --- | --- |
| `import pulseqzero; pp = pulseqzero.pp_impl` | `import pulseqzero as pp` |
| `with pulseqzero.mr0_mode(): seq = build(); seq = seq.to_mr0()` | `seq = build(); seq = seq.to_mr0()` |

`seq.to_mr0()` and `seq.write()` both work unconditionally now.


## 3. Development

The recommended dev toolchain is [uv](https://docs.astral.sh/uv/). Install it once ([install instructions](https://docs.astral.sh/uv/getting-started/installation/)), then run the demos straight from the repo root:

```bash
uv run demo/quickstart.py  # the README examples: define, export, simulate, optimize a GRE
uv run demo/main.py        # end-to-end optimization demo: SAR of a TSE
uv run demo/write_tse.py   # build a TSE sequence, plot it, and emit tse_pypulseq.seq
```

Both optimization demos download the brain phantom of MR-zero (180 kB) to `demo/numerical_brain_cropped.mat` on first use; without internet access, download it from the URL in [demo/phantom.py](demo/phantom.py). They accept `--iters`, `--phantom` and `--no-show`; `--help` lists all options. Expected output of `demo/main.py`: 30 iterations of about 0.5 s on a CPU, a SAR proxy that falls in every iteration (from about 125 to 96), and a figure (`demo_tse.png`) with the target image, the best image, the loss curves and the flip angle trains.

`uv run` resolves the `demo` workspace member defined in [pyproject.toml](pyproject.toml), installs the pinned demo deps (PyPulseq 1.5.0.post1, torch, MRzeroCore, matplotlib) into `.venv/`, and picks up the editable `pulseqzero` checkout — no manual `pip install -e .` step.

Good to know:

- **Tests.** `uv run --group dev pytest` runs the suite in [tests/](tests/) — under a minute, nothing downloaded. It asks the three questions a user of the adapter has: the `.seq` file written through pulseq-zero is byte-identical to the one PyPulseq writes, `seq.to_mr0()` simulates the same signal as writing that file and importing it into MR-zero, and derivatives reach every parameter documented as differentiable and agree with a finite difference of the same loss. It runs over eleven sequences, six of them **unmodified** upstream PyPulseq examples (`write_gre`, `write_haste`, `write_radial_gre`, `write_ute`, `write_epi_se_rs`, `write_tse`) executed against either module through the `sys.modules` redirect. See [tests/README.md](tests/README.md). If running `pytest` directly is blocked (e.g. by Windows Application Control), run it as a module: `uv run --group dev python -m pytest`.
- **Adapter completeness probe.** [demo/test_pypulseq_sequence_all_funcs.py](demo/test_pypulseq_sequence_all_funcs.py) exercises every entry point in the coverage table below and prints a side-by-side support matrix. It answers "is it there", the test suite answers "is it right".
- **CI** ([.github/workflows/tests.yml](.github/workflows/tests.yml)) runs both on every push and pull request. No linter.
- **The demos are the remaining acceptance gate.** `demo/main.py` must complete 30 Adam iterations with non-NaN data loss and monotonically-decreasing SAR; `demo/quickstart.py` must converge to the target TE.
- **PyTorch CUDA pin.** [demo/pyproject.toml](demo/pyproject.toml) references the CUDA 12.6 wheel index (`download.pytorch.org/whl/cu126`). Swap that index URL (or remove it) if you're on CPU-only or a different CUDA version.
- **Headless plotting.** `seq.plot()` forwards to pypulseq's plot and expects an interactive matplotlib backend. Export `MPLBACKEND=Agg` to run headless (Agg will render but not show — useful for CI-style runs).
- **Falling back to plain pip.** If you'd rather skip uv, `pip install --editable ".[all]"` from the root still works and pulls in the runtime deps. Install `torch` from the [PyTorch index](https://pytorch.org/get-started/locally/) first if you need a specific CUDA/CPU build, and add `pytest` and `matplotlib` for the tests.
- **Warnings are single-fire.** `seq.to_pypulseq()` (and `seq.plot()` / other forwarders) emit a `UserWarning` the *first* time they run from a given call site, then stay quiet — Python's default warning filter dedupes by `(message, module, lineno)`. If the warning fires inside an optimization loop, move the call out of the loop.


## 4. API

Pulseq-zero provides the whole pypulseq 1.5 API, with some notable exceptions:
Some functions are not differentiable (like plotting) and just re-exports.
A few methods are not provided (like sigpy pulse optimization) as they are not
compatible with the approach taken by pulseq- zero.

The full API can be found in [TOC.md](TOC.md).

### Differentiable rounding

PyPulseq aligns many events to the block / gradient / ADC raster, which requires rounding — and rounding kills gradients. Pulseq-zero ships `pp.round` / `pp.ceil` / `pp.floor` that match PyTorch semantics but act like the identity function on the backward pass:

```python
my_param = torch.tensor(1.5, requires_grad=True)
some_calc = pp.round(torch.sin(my_param))
some_calc.backward()

assert some_calc == 1
assert my_param.grad == torch.cos(my_param)
```

Use these whenever you round a timing (or any sequence quantity) that flows from an optimization parameter. For plain numeric rounding outside optimization, `np.round` / `torch.round` are fine.

See [MATH.md](MATH.md) for the full set of differentiable math helpers, including `round_half_up` and the internal `interp` used for gradient waveform resampling.

### `seq.to_mr0()` and `seq.write()`

Every `pulseqzero.Sequence` supports both paths unconditionally:

- `mr0_seq = seq.to_mr0()` — build an `MRzeroCore.Sequence` for PDG simulation / optimization. Rebuild the sequence from the current parameters in every iteration and convert it: the conversion of the last call with the same block layout is reused, and only blocks that changed or hold tensors are converted again. `seq.to_mr0(cached=False)` converts from scratch. `seq.check_timing()` does not go through PyPulseq and is cheap enough to run in every iteration.
- `seq.write("out.seq")` — write a Pulseq 1.5 `.seq` file with pulseq-zero's own writer, byte-identical to what PyPulseq 1.5 writes and 10-20x faster than translating through PyPulseq. It skips the checks PyPulseq runs while building a sequence, like gradient continuity; use `seq.check_timing()` to check the timing (without PyPulseq, on the values as written; `check_timing(use_installed_pypulseq=True)` uses PyPulseq's check). `seq.write("out.seq", use_installed_pypulseq_export=True)` translates through the installed PyPulseq and uses its writer instead.

If you need a native PyPulseq `Sequence` for a one-off exotic call, `seq.to_pypulseq()` is the explicit escape hatch.

### System (`Opts`) is configured once, on the `Sequence`

Pulseq-zero applies **one** system to the whole sequence: the `system=` you pass to `pp.Sequence(system=...)` (or `Opts.default` when you pass none). That system is authoritative — it is the one used for every event at `to_mr0()`, `write()`, and `to_pypulseq()`.

A `system=` handed to an individual `make_*` call is honored only for that call's construction-time math (e.g. deriving a slew-limited `rise_time`); it is **not** stored on the event and **not** carried to conversion/export. Consequently, pulseq-zero does **not** support mutating the system between calls, nor using a different/derated `Opts` for individual events: at export the `Sequence`'s system wins, so an event built under different limits can silently disagree with it (or fail PyPulseq's re-validation). If you genuinely need per-event limits, do that one-off through `seq.to_pypulseq()`.

This matches the universal pulseq idiom — create one `Opts` at the top, pass it to the `Sequence` and (by convention) to each `make_*` call; since it is the same object, everything stays consistent. Every script in the PyPulseq example suite checked (`write_gre`, `write_epi`, `write_tse`, `write_haste`, `write_radial_gre`, `write_ute`, `write_epi_se_rs`) creates exactly one `Opts` and reuses it throughout.

### Differentiability

Gradients flow through the following quantities end-to-end (set `requires_grad=True` and they thread through to `seq.to_mr0()`). One parameter of each class below is checked against a finite difference of the same loss in [tests/test_differentiability.py](tests/test_differentiability.py), through sequence construction, conversion and PDG simulation:

- RF `flip_angle`, `phase_offset`, `freq_offset`, `delay`
- ADC `phase_offset`, `freq_offset`, `delay`, `dwell`
- Gradient `amplitude` (trapezoidal and arbitrary), `rise_time`, `flat_time`, `fall_time`, `delay`
- Block / repetition / TR / TE durations

**RF pulse shapes are not differentiable.** The envelope is generated eagerly by PyPulseq at construction time, so it arrives here as plain numbers; the flip angle is reattached to it as a scalar factor, computed as the grad-free ratio of the integral over the pulse to the integral over the whole shape. That is what splits the pulse in two: the flip angle carries a derivative, the shape it is applied to does not. Consequently these do not:

- Pulse shape parameters: `duration` when used to shape the envelope, `time_bw_product`, `apodization`, `center_pos`, `slice_thickness` (as it feeds shape generation), `dwell` for pulses
- Gradient *waveform samples* for arbitrary gradients (the scale is differentiable, the samples aren't)
- `Opts` fields (max_grad, rasters, dead times) — intentionally numeric

This matters only if you construct and optimize pulse shapes dynamically. Sinc, Gauss, block and custom envelopes are handled correctly as long as they stay static, and pulse-shape autograd can be added back per-factory via an opt-in flag if it ever becomes load-bearing.

### pTx `shim_array` (optional)

Every RF factory (`make_block_pulse`, `make_gauss_pulse`, `make_sinc_pulse`, `make_arbitrary_rf`) accepts an optional `shim_array` kwarg: a per-channel transmit shim, carried through unchanged to `to_mr0()` / `to_pypulseq()`. It is only meaningful together with Martin's pTx fork of pypulseq (which adds `set_tx_mode`); pulseq-zero re-exports `set_tx_mode` when that fork is installed, and is a no-op for everyone else. Regular single-channel sequences can ignore this parameter entirely.


## 5. References

[^1]: python programming language: https://www.python.org/
[^2]: Layton K et al: Pulseq: A rapid and hardware-independent pulse sequence prototyping framework. MRM 2017, [doi: 10.1002/mrm.26235](https://pubmed.ncbi.nlm.nih.gov/27271292/)
[^3]: Keerthi SR et al: PyPulseq: A Python Package for MRI Pulse Sequence Design. JOSS 2019, [doi: 10.21105/joss.01725](https://joss.theoj.org/papers/10.21105/joss.01725)
[^4]: Loktyushin A et al: MRzero - Automated discovery of MRI sequences using supervised learning. MRM 2021, [doi: 10.1002/mrm.28727](https://onlinelibrary.wiley.com/doi/full/10.1002/mrm.28727)
[^5]: Paszke A et al: PyTorch: An Imperative Style, High-Performance Deep Learning Library. arxiv 2019, [doi: 10.48550/arXiv.1912.01703](https://arxiv.org/abs/1912.01703)
[^6]: Endres J et al: Phase distribution graphs for fast, differentiable, and spatially encoded Bloch simulations of arbitrary MRI sequences. MRM 2024, [doi: 10.1002/mrm.30055](https://onlinelibrary.wiley.com/doi/full/10.1002/mrm.30055)
