"""Load the brain phantom used by the demos.

By default, the 2D numerical brain phantom of MR-zero is used. It is
downloaded once (about 180 kB) from the MRzero-Core repository and stored next
to this file as ``numerical_brain_cropped.mat``. Without internet access,
download it manually from ``PHANTOM_URL`` and place it at ``PHANTOM_PATH``.

A different phantom can be passed as a path: ``.mat`` files are read with
``VoxelGridPhantom.load_mat``, ``.npz`` files (MR-zero BrainWeb phantoms) with
``VoxelGridPhantom.load``; for 3D phantoms, the central slice is used.
"""

import os
from urllib.request import urlretrieve

import MRzeroCore as mr0

PHANTOM_URL = (
    "https://github.com/MRsources/MRzero-Core/raw/main/"
    "documentation/playground_mr0/numerical_brain_cropped.mat"
)
PHANTOM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "numerical_brain_cropped.mat")


def load_brain(path=None, size=(64, 64)):
    """Return simulation data (``mr0.SimData``) of a 2D brain slice.

    Parameters
    ----------
    path : str | None
        Phantom file. ``None`` uses the default phantom and downloads it if
        it is missing.
    size : (int, int)
        In-plane matrix the phantom is interpolated to.
    """
    if path is None:
        path = PHANTOM_PATH
        if not os.path.exists(path):
            print(f"Downloading phantom to {path}")
            urlretrieve(PHANTOM_URL, path)

    if path.endswith(".mat"):
        phantom = mr0.VoxelGridPhantom.load_mat(path)
    elif path.endswith(".npz"):
        phantom = mr0.VoxelGridPhantom.load(path)
    else:
        raise ValueError(f"Unknown phantom format: {path} (expected .mat or .npz)")

    n_slices = phantom.PD.shape[2]
    if n_slices > 1:
        phantom = phantom.slices([n_slices // 2])

    return phantom.interpolate(size[0], size[1], 1).build()
