"""Download the preprocessed test sets and put the classifier checkpoints in place.

    python scripts/fetch_data.py [--checkpoints-from DIR]

* Datasets: shallow clones of the public preprocessed-image repositories into
  ``data/`` (Training + Testing; only Testing is used).
* Checkpoints: ``assets/checkpoints/<combo>.h5``.  They are too large for git;
  copy them from DIR (a folder holding ``<combo>/best_model_val_acc.h5``) or
  download them from the project's shared drive (link in the report).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
DATASETS = {
    "Brain-Tumor-MRI_Median-Mean-Hybrid_Filter":
        "https://github.com/ricardotran92/Brain-Tumor-MRI_Median-Mean-Hybrid_Filter.git",
    "Brain-Tumor-MRI_DWT": "https://github.com/ricardotran92/Brain-Tumor-MRI_DWT.git",
}
COMBOS = ("04_07_01", "04_03_01")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints-from", type=Path)
    args = ap.parse_args()

    data_dir = CODE_DIR / "data"
    data_dir.mkdir(exist_ok=True)
    for name, url in DATASETS.items():
        if (data_dir / name).exists():
            print(f"[data] {name} already present")
            continue
        subprocess.run(["git", "clone", "--depth", "1", url, str(data_dir / name)], check=True)

    ckpt_dir = CODE_DIR / "assets" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for combo in COMBOS:
        dst = ckpt_dir / f"{combo}.h5"
        if dst.exists():
            print(f"[ckpt] {dst.name} already present")
        elif args.checkpoints_from:
            shutil.copy2(args.checkpoints_from / combo / "best_model_val_acc.h5", dst)
            print(f"[ckpt] copied {dst.name}")
        else:
            print(f"[ckpt] MISSING {dst} - download it from the shared drive")


if __name__ == "__main__":
    main()
