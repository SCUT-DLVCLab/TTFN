from pathlib import Path

from .cached import CachedTamperDataset


class RTMDataset(CachedTamperDataset):
    def __init__(self, args, mode="train"):
        root = Path(args["path"])
        manifest = root / ("train.txt" if mode == "train" else "test.txt")
        super().__init__(args, mode, root, manifest, "JPEGImages", "SegmentationClass", 0, ".jpg")
