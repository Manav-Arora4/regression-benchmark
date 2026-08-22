"""Execute remaining project notebooks with full cell outputs."""

import sys
import time
from pathlib import Path
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


def run_notebook(filename: str) -> None:
    nb_path = NOTEBOOK_DIR / filename
    out_path = NOTEBOOK_DIR / filename.replace(".ipynb", ".executed.ipynb")
    print(f"\n=======================================================")
    print(f"Starting execution of: {filename}")
    print(f"=======================================================")
    t0 = time.time()
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    ep = ExecutePreprocessor(timeout=7200, kernel_name="python3")
    try:
        ep.preprocess(nb, {"metadata": {"path": str(NOTEBOOK_DIR)}})
    except Exception as e:
        print(f"Error during execution of {filename}: {e}")
        with open(out_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        raise e

    with open(out_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    elapsed = time.time() - t0
    print(f"Successfully completed {filename} in {elapsed:.2f} seconds ({elapsed/60:.2f} mins)")
    print(f"Output saved to: {out_path.name}")


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else [
        "15_LightGBM.ipynb",
        "14_XGBoost.ipynb",
        "16_CatBoost.ipynb",
        "13_Gradient_Boosting.ipynb",
        "17_Model_Comparison.ipynb",
    ]

    for target in targets:
        run_notebook(target)

    print("\nAll target notebooks executed successfully!")
