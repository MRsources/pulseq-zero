from __future__ import annotations
from typing import TYPE_CHECKING
from pathlib import Path
import hashlib

from . import seq_file

if TYPE_CHECKING:
    from ..wrapper.sequence import Sequence


def write(seq: Sequence, file_name: str | Path, create_signature: bool = True) -> str | None:
    """Write the sequence data to `file_name` using the pulseq 1.5 format.

    Pypulseq is slow by design, mainly because it constructs all shapes during
    sequence building only to immediately deduplicate it. Pulseq-zero avoids
    this by only tracking the parameter of the events in Python event classes.
    This is done to allow conversion to both MR-zero and Pypulseq.

    Currently, when writing a pulseq-zero sequence to a .seq file, the internal
    format is converted to Pypulseq and using its write function. This is even
    slower: many computations are done twice like minimum-area calculations of
    trapezoidal gradients and then the slow Pypulseq exporter is used anyways.

    We can do better: pulseq-zero already has the leaner architecture that
    tracks event objects and only constructs shapes on demand. This is why we
    now provide our own Pulseq 1.5 export code: swapping Pypulseq with
    pulseq-zero now not only makes your sequence differentiable but also makes
    the .seq writing roughly 10x faster!
    """
    file_name = Path(file_name)
    if file_name.suffix != '.seq':
        file_name = file_name.with_suffix(file_name.suffix + '.seq')

    # Here is where the magic happens: using our own exporter
    text = seq_file.SeqFile(seq).render()

    md5 = None
    if create_signature:
        md5 = hashlib.md5(text.encode("utf-8")).hexdigest()
        text += (
            "\n[SIGNATURE]\n"
            "# This is the hash of the Pulseq file, calculated right before the [SIGNATURE] section was added\n"
            "# It can be reproduced/verified with md5sum if the file trimmed to the position right above [SIGNATURE]\n"
            "# The new line character preceding [SIGNATURE] BELONGS to the signature (and needs to be stripped away for "
            "recalculating/verification)\n"
            "Type md5\n"
            f"Hash {md5}\n"
        )
    with open(file_name, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return md5