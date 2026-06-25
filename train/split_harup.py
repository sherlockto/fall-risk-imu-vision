import os
import runpy


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

PREPROCESS_SCRIPT = os.path.join(
    BASE_DIR,
    "datasets",
    "preprocess_harup.py"
)

print(
    "train/split_harup.py is kept for compatibility. "
    "Running datasets/preprocess_harup.py instead."
)

runpy.run_path(
    PREPROCESS_SCRIPT,
    run_name="__main__"
)
