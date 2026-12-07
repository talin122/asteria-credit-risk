"""Combine the four project notebooks into one: notebooks/asteria_full_pipeline.ipynb.

The parts are copied verbatim (same code, same text) in run order. A `%reset -f` cell between
parts clears the variables, so every part runs exactly as its standalone notebook does; the
parts only share data through files (feature cache, saved model), as in the separate notebooks.

Usage (from the project root):
    python scripts/build_full_notebook.py
    cd notebooks && jupyter nbconvert --to notebook --execute --inplace asteria_full_pipeline.ipynb
"""
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
OUT = NB_DIR / "asteria_full_pipeline.ipynb"
PARTS = [
    ("01_eda.ipynb", "Exploratory data analysis and data-quality audit"),
    ("02_feature_engineering.ipynb", "Data cleaning and feature engineering"),
    ("03_modelling.ipynb", "Feature selection, modelling, tuning, evaluation and final predictions"),
    ("04_bias_and_improvements.ipynb", "Bias review and improvement experiments"),
]
RESET_TAG = "part-separator"

INTRO = """# Asteria Finance: credit-default prediction (full pipeline in one notebook)

This notebook runs the whole project end to end, from the raw data to `outputs/predictions.csv`.

| Part | Content | Main outputs |
|---|---|---|
| **1** | Exploratory data analysis and data-quality audit | data-quality register, figures |
| **2** | Data cleaning and feature engineering (logic in `src/features.py`) | `data/processed/dev_features.parquet`, `eval_features.parquet` |
| **3** | Feature selection, five tuned models, blend, calibration, hold-out evaluation, fairness checks, final refit and scoring | `outputs/predictions.csv` (TARGET = predicted class 1/0), `outputs/final_model.joblib` |
| **4** | Bias audit and improvement experiments (training-split CV only; reported, not fed back into Part 3) | `outputs/experiment_decisions.csv` |

**How it is organised.** The four parts are the project's four notebooks (`notebooks/01_eda.ipynb` to `04_bias_and_improvements.ipynb`), combined in run order with identical code and text. In the text, "notebook 01" to "notebook 04" refer to Parts 1 to 4. Each part starts with its own imports and setup, and a `%reset -f` cell between parts clears the variables, so every part runs exactly as its standalone notebook does. Parts pass data to each other only through files (the feature cache and the saved model).

**Requirements.** Place the provided `asteria_student_data` folder in `data/processed/` (or set `ASTERIA_DATA_DIR`), install `requirements.txt`, and run all cells from the `notebooks/` folder. A full run takes about 35 minutes, mostly hyper-parameter search in Part 3. Results are deterministic (fixed seeds).
"""


def build() -> nbformat.NotebookNode:
    first = nbformat.read(NB_DIR / PARTS[0][0], as_version=4)
    nb = nbformat.v4.new_notebook(metadata=first.metadata)
    nb.cells.append(nbformat.v4.new_markdown_cell(INTRO))
    for i, (fname, title) in enumerate(PARTS, start=1):
        part = nbformat.read(NB_DIR / fname, as_version=4)
        if i > 1:
            sep = nbformat.v4.new_code_cell(
                f"# Part {i - 1} complete. Clear all variables so Part {i} runs exactly as its standalone\n"
                f"# notebook ({fname}); parts share data only through files on disk.\n%reset -f")
            sep.metadata["tags"] = [RESET_TAG]
            nb.cells.append(sep)
        nb.cells.append(nbformat.v4.new_markdown_cell(f"---\n# Part {i} of {len(PARTS)}: {title}\n*(source: `notebooks/{fname}`)*"))
        for cell in part.cells:
            cell = nbformat.from_dict(cell)
            if cell.cell_type == "code":
                cell.outputs, cell.execution_count = [], None
            nb.cells.append(cell)
    for j, cell in enumerate(nb.cells):                      # stable, unique ids -> deterministic rebuilds
        cell["id"] = f"cell-{j:03d}"
    nbformat.validate(nb)
    return nb


def source_code_cells(nb) -> list[str]:
    """Code cells excluding the part separators (used by the tests to detect drift)."""
    return [c.source for c in nb.cells if c.cell_type == "code" and RESET_TAG not in c.metadata.get("tags", [])]


if __name__ == "__main__":
    nb = build()
    nbformat.write(nb, OUT)
    n_code = sum(c.cell_type == "code" for c in nb.cells)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(nb.cells)} cells ({n_code} code)")
