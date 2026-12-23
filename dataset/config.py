"""Dataset locations, splits and shared TTFN training defaults."""

import os
from pathlib import Path

from yacs.config import CfgNode


DATASETS = {"rwtamper": "RWTamper", "rtm": "RealTextManipulation", "doctamper": "DocTamperV1"}
SUBSETS = {"base": "base", "osns": "osn", "post": "post"}
DOC_SPLITS = {"testing": "TestingSet", "fcd": "FCD", "scd": "SCD"}


def rwtamper_directory(root, folder):
    """Prefer base/ while supporting older RWTamper layouts."""
    path = root / folder
    if folder == "base" and not path.exists() and (root / "ori").is_dir():
        return root / "ori"
    return path


def default_config(dataset):
    doc = dataset == "doctamper"
    data = Path(os.environ.get("TTFN_DATA_ROOT", Path(__file__).resolve().parents[2] / "datasets"))
    return CfgNode(
        dict(
            dataset=dataset,
            path=str(data / DATASETS[dataset]),
            osn="osn",
            document_type="",
            tamper_type="",
            val_dataset="DocTamperV1-TestingSet",
            ocr_dir=".",
            crop_size=512,
            train_bs=12,
            val_bs=1,
            num_epochs=15 if doc else 200,
            val_epoch=1 if doc else 5,
            print_step=50,
            lr=1e-4,
            lr_min=1e-6,
            warmup_iter=1500,
            grad_accu=1,
            weight=True,
            amp=True,
            threshold=0.5,
            seed={"rwtamper": 406, "rtm": 5201314, "doctamper": 2025}[dataset],
            pretrained=True,
            workers=4,
        )
    )
