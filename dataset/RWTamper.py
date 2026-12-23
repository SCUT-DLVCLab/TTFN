from pathlib import Path

from .cached import CachedTamperDataset
from .config import rwtamper_directory


class RWTamperDataset(CachedTamperDataset):
    def __init__(self, args, mode="train"):
        root = Path(args["path"])
        manifest = root / ("train.csv" if mode == "train" else "test.csv")
        directory = rwtamper_directory(root, args["osn"])
        super().__init__(args, mode, directory, manifest, "imgs", "masks", 127)
