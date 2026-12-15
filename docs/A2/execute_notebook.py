"""Execute and save the A2 notebook with the current Python environment.

Run from the repository root: python docs/A2/execute_notebook.py
"""

import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "02_Classification.ipynb"


def main():
    # The ipykernel spec uses `python`; prefer the same environment as this script.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    client = NotebookClient(
        notebook,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK.parent)}},
        record_timing=False,
    )
    client.execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, NOTEBOOK)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    print(f"Executed {len(code)} code cells without errors: {NOTEBOOK.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
