"""RWTamper and RTM share preprocessing and the optional DCT cache format."""

import pickle
import random
import zlib
from pathlib import Path

import lmdb
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset

from .views import normalize_rgb, principal_component, read_mask


def _decode(record, key):
    header = pickle.loads(record[f"{key}_header"])
    raw = zlib.decompress(record[f"{key}_data"])
    return np.frombuffer(raw, dtype=header["dtype"]).reshape(header["shape"])


def read_dct(env, name):
    with env.begin() as txn:
        data = txn.get(name.encode())
        if data is None:
            raise KeyError(f"Missing DCT entry: {name}")
        image = pickle.loads(data)
        key = f"qtb_{image['qtb_id']}"
        table = txn.get(key.encode())
        if table is None:
            raise KeyError(f"Missing quantization table: {key} ({name})")
        return _decode(image, "dct"), _decode(pickle.loads(table), "qtb")


def _pad(tensor, height, width, value=0):
    h, w = tensor.shape[-2:]
    if h > height or w > width:
        raise ValueError(f"Unexpected spatial size {(h, w)} for target {(height, width)}")
    if (h, w) == (height, width):
        return tensor
    return F.pad(tensor, (0, width - w, 0, height - h), value=value)


def aligned_crop(views, size):
    """Sample an 8-aligned crop, preferring mixed foreground/background."""
    mask = views["mask"]
    h, w = mask.shape[-2:]
    attempts = 10 if mask.any() else 1
    for _ in range(attempts):
        top = random.randint(0, h - size) // 8 * 8
        left = random.randint(0, w - size) // 8 * 8
        patch = mask[..., top : top + size, left : left + size]
        if patch.any() and not patch.all():
            break
    dims = [axis for axis in (-1, -2) if random.random() < 0.5]
    for key, view in views.items():
        patch = view[..., top : top + size, left : left + size]
        views[key] = patch.flip(dims) if dims else patch.contiguous()


class CachedTamperDataset(Dataset):
    def __init__(self, args, mode, root, manifest, image_dir, label_dir, threshold, suffix=""):
        self.train = mode == "train"
        self.root = Path(root)
        self.image_dir = self.root / image_dir
        self.label_dir = self.root / label_dir
        self.ocr = self.root / args.get("ocr_dir", "paddle")
        self.threshold = threshold
        self.size = args["crop_size"]
        filters = (args.get("document_type", ""), args.get("tamper_type", ""))
        lines = manifest.read_text(encoding="utf-8-sig").splitlines()
        self.imgs = [
            s.strip() + suffix for s in lines if s.strip() and all(t in s for t in filters)
        ]
        if not self.imgs:
            raise ValueError(f"No matching samples in {manifest}")
        self.cache = self.root / "dct_coeff"
        self.has_cache = (self.cache / "data.mdb").is_file()
        self.env = None

    def __len__(self):
        return len(self.imgs)

    def _frequency(self, name):
        if not self.has_cache:
            import jpegio

            jpeg = jpegio.read(str(self.image_dir / name))
            return jpeg.coef_arrays[0].copy(), jpeg.quant_tables[0].copy()
        # Open lazily in each data loader worker.
        if self.env is None:
            self.env = lmdb.open(str(self.cache), readonly=True, lock=False, readahead=False)
        return read_dct(self.env, name)

    def __getitem__(self, index):
        name = self.imgs[index]
        relative = Path(name).with_suffix(".png")
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Expected a relative sample path: {name}")
        with Image.open(self.image_dir / name) as source:
            image = source.convert("RGB")
        w, h = image.size
        minimum = self.size if self.train else 32
        height = max(minimum, (h + 7) // 8 * 8)
        width = max(minimum, (w + 7) // 8 * 8)
        label = self.label_dir / relative
        dct, qt = self._frequency(name)
        views = {
            "img": torch.from_numpy(np.array(image)).permute(2, 0, 1),
            "pca": principal_component(image),
            "dct": torch.from_numpy(np.clip(np.abs(dct), 0, 20).astype(np.uint8)),
            "mask": torch.from_numpy(read_mask(label, self.threshold, image.size))[None],
        }
        for key in ("char_mask", "line_mask"):
            path = self.ocr / (key + "s") / relative
            views[key] = torch.from_numpy(read_mask(path, 127, image.size))[None]
        for key, value in views.items():
            views[key] = _pad(value, height, width, 127 if key == "img" else 0)
        if self.train:
            aligned_crop(views, self.size)
        views["img"] = normalize_rgb(Image.fromarray(views["img"].permute(1, 2, 0).numpy()))
        for key in ("mask", "char_mask", "line_mask"):
            views[key] = views[key].long()
        return dict(
            views,
            qt=qt.astype(np.float32).clip(0, 127),
            path=str(label),
            name=str(relative),
            original_size=(h, w),
        )
