"""Reference copy of the immutable A3 image notebook, read from Git.

In a clean checkout ``notebooks/03_Image_Classification.ipynb`` is the unexecuted source
notebook.  Once the owner-local handoff has been installed, the same path holds the
executed copy produced during training.  Both states are legitimate, so tests that need
"the notebook as accepted in A3" must not read the working tree; they read the notebook
exactly as committed in the immutable A3 commit instead.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

A3_COMMIT = "54120e2a73c10b9a1747a8c0034c696daaf2cffc"
NOTEBOOK_PATH = "notebooks/03_Image_Classification.ipynb"


def immutable_notebook_bytes() -> bytes:
    """Return the notebook bytes exactly as committed in A3 (never the working tree)."""
    try:
        result = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{A3_COMMIT}:{NOTEBOOK_PATH}"],
            capture_output=True,
            check=False,
        )
    except OSError as exc:  # pragma: no cover - git missing is an environment problem
        pytest.skip(f"git is unavailable, cannot read the immutable A3 notebook: {exc}")
    if result.returncode != 0:
        pytest.skip(
            "The immutable A3 commit is not available in this clone "
            f"({A3_COMMIT}); cannot compare against the accepted source notebook."
        )
    return result.stdout


def immutable_notebook() -> dict:
    """Return the A3 source notebook parsed as a dictionary."""
    return json.loads(immutable_notebook_bytes())
