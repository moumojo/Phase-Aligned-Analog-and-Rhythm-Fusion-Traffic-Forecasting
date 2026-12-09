"""Portable loader for the eight processed traffic arrays."""
import os
from pathlib import Path
import numpy as np

DATA_ROOT = Path(os.environ.get("PARF_DATA_ROOT", Path(__file__).resolve().parent)).expanduser()
STAGE2_PATH_MAP = {
    "bj": "bjfine-tuning.npy", "sh": "shfine-tuning.npy", "hz": "hzfine-tuning.npy",
    "pems03": "03fine-tuning.npy", "pems04": "04fine-tunning.npy",
    "pems08": "08fine-tuning.npy", "bike": "bikefine-tuning.npy", "taxi": "taxifine-tuning.npy",
}

def load_stage2_raw_data(dataset_key):
    if dataset_key not in STAGE2_PATH_MAP:
        raise ValueError(f"Unknown dataset {dataset_key!r}; choose from {list(STAGE2_PATH_MAP)}")
    name = STAGE2_PATH_MAP[dataset_key]
    candidates = [DATA_ROOT / "stage2" / name, DATA_ROOT / name]
    if dataset_key == "pems04":
        candidates += [DATA_ROOT / "stage2" / "04fine-tuning.npy", DATA_ROOT / "04fine-tuning.npy"]
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing {name}. Place the processed array in {DATA_ROOT / 'stage2'} or set PARF_DATA_ROOT. See data/README.md.")
    array = np.load(path, allow_pickle=False)
    if array.ndim != 3 or array.shape[-1] < 1:
        raise ValueError(f"Expected [nodes, time, channels], received {array.shape} from {path}")
    return array
