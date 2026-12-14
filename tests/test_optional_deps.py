"""Only numpy is required: torch, pypulseq and MRzeroCore are optional.

Each check runs in a fresh interpreter in which importing the optional
packages fails, as if they were not installed.
"""

import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).parent

BLOCK = """
import sys
class _Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "pypulseq", "MRzeroCore"):
            raise ImportError(f"{name} is blocked by the test")
sys.meta_path.insert(0, _Block())
sys.path.insert(0, %r)
import warnings
warnings.filterwarnings("ignore")
""" % str(TESTS)


def run(code: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", BLOCK + code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_import_loads_no_optional_dependency():
    out = run(
        "import pulseqzero\n"
        "print(sorted(m for m in ('torch', 'pypulseq', 'MRzeroCore') if m in sys.modules))"
    )
    assert out.strip() == "[]"


def test_normal_import_loads_no_optional_dependency():
    """Without the blocker too: importing pulseq-zero imports none of them."""
    code = (
        "import sys, pulseqzero\n"
        "print(sorted(m for m in ('torch', 'pypulseq', 'MRzeroCore') if m in sys.modules))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "[]", result.stderr


@pytest.mark.parametrize("name", ["gre", "se", "epi", "sinc_gre", "extensions"])
def test_seq_file_without_optional_dependencies(name, tmp_path):
    """Building and writing needs numpy only, and writes the same file."""
    import pulseqzero
    from sequences import LOCAL

    expected = tmp_path / "expected.seq"
    LOCAL[name](pulseqzero).write(str(expected))

    written = tmp_path / "numpy_only.seq"
    run(
        "import pulseqzero\n"
        "from sequences import LOCAL\n"
        f"LOCAL[{name!r}](pulseqzero).write({str(written)!r})\n"
    )
    assert written.read_text() == expected.read_text()


def test_gradient_functions_without_torch():
    out = run(
        "import numpy as np, pulseqzero as pp\n"
        "g = pp.make_trapezoid('x', area=1000.0, duration=2e-3)\n"
        "h = pp.make_trapezoid('x', area=500.0)\n"
        "a = pp.make_arbitrary_grad('x', np.linspace(0, 1e5, 51))\n"
        "results = [\n"
        "    pp.split_gradient(g)[1].waveform,\n"
        "    pp.split_gradient_at(g, 1e-3)[0].waveform,\n"
        "    pp.add_gradients([g, h]).waveform,\n"
        "    pp.add_gradients([g, a]).waveform,\n"
        "    pp.rotate(g, angle=0.3, axis='z')[0].amplitude,\n"
        "    pp.make_extended_trapezoid_area(1000.0, 'x', 0.0, 1e4)[0].waveform,\n"
        "    pp.calc_ramp(np.zeros((3, 2)), np.array([[30., 31.], [10, 10], [0, 0]]))[0],\n"
        "    pp.ceil(np.array([1.2])),\n"
        "]\n"
        "print(sorted({type(r).__module__.split('.')[0] for r in results}))\n"
    )
    assert out.strip() == "['numpy']"


def test_missing_dependencies_raise_import_error():
    out = run(
        "import pulseqzero\n"
        "from sequences import LOCAL\n"
        "seq = LOCAL['gre'](pulseqzero)\n"
        "for f in ('to_mr0', 'plot', 'to_pypulseq'):\n"
        "    try:\n"
        "        getattr(seq, f)()\n"
        "    except ImportError as e:\n"
        "        print(f, 'pulseqzero[' in str(e))\n"
        "print('check_timing', seq.check_timing() == (True, []))\n"
    )
    assert out.split() == [
        "to_mr0", "True", "plot", "True", "to_pypulseq", "True", "check_timing", "True"
    ]


def test_pypulseq_functions_raise_import_error():
    """Free functions that need pypulseq: ImportError naming the extra, and
    for calc_rf_bandwidth before its warning."""
    out = run(
        "import warnings\n"
        "warnings.resetwarnings()\n"
        "import pulseqzero as pp\n"
        "print(pp.FREUDENSPRUNG_PTX)\n"
        "rf = pp.make_block_pulse(1.0, duration=1e-3)\n"
        "calls = {\n"
        "    'calc_rf_bandwidth': lambda: pp.calc_rf_bandwidth(rf),\n"
        "    'set_tx_mode': lambda: pp.set_tx_mode,\n"
        "    'calc_adc_segments': lambda: pp.calc_adc_segments,\n"
        "}\n"
        "for name, call in calls.items():\n"
        "    with warnings.catch_warnings(record=True) as caught:\n"
        "        warnings.simplefilter('always')\n"
        "        try:\n"
        "            call()\n"
        "        except ImportError as e:\n"
        "            print(name, 'pulseqzero[pypulseq]' in str(e), len(caught))\n"
    )
    assert out.split() == [
        "False",
        "calc_rf_bandwidth", "True", "0",
        "set_tx_mode", "True", "0",
        "calc_adc_segments", "True", "0",
    ]


def test_tensors_switch_to_torch():
    """A script that passes tensors gets tensors back, with gradients."""
    torch = pytest.importorskip("torch")
    import pulseqzero as pp

    area = torch.tensor(1000.0, dtype=torch.float64, requires_grad=True)
    g = pp.make_trapezoid("x", area=area, duration=2e-3)
    for out in [
        pp.split_gradient(g)[1].waveform,
        pp.add_gradients([g, pp.make_trapezoid("x", area=500.0)]).waveform,
        pp.make_extended_trapezoid_area(area, "x", 0.0, 1e4)[0].waveform,
    ]:
        assert isinstance(out, torch.Tensor) and out.requires_grad
