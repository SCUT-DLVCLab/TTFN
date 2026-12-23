"""DocTamper LMDB samples with synchronized augmentation and JPEG views."""

import io
import pickle
import random
import tempfile
from pathlib import Path

import albumentations as A
import jpegio
import lmdb
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .views import normalize_rgb, principal_component, read_mask


def _jpeg_views(image, quality):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=int(quality))
    compressed = Image.open(buffer).convert("RGB")
    if hasattr(jpegio.DecompressedJpeg, "read_mem"):
        jpeg = jpegio.read(buffer.getvalue())
    else:  # Standard jpegio releases may only accept a filename.
        with tempfile.NamedTemporaryFile(suffix=".jpg") as file:
            file.write(buffer.getvalue())
            file.flush()
            jpeg = jpegio.read(file.name)
    dct = np.clip(np.abs(jpeg.coef_arrays[0]), 0, 20)
    return compressed, dct, jpeg.quant_tables[0].astype(np.float32)


class _DocTamper(Dataset):
    def __init__(self, args, name):
        self.args = args
        self.root = Path(args["path"]) / name
        self.ocr = self.root / args.get("ocr_dir", ".")
        self.env = lmdb.open(str(self.root), readonly=True, lock=False, readahead=False)
        with self.env.begin() as txn:
            self.length = int(txn.get(b"num-samples"))

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        key = f"{index:09d}"
        with self.env.begin() as txn:
            image = Image.open(io.BytesIO(txn.get(f"image-{key}".encode()))).convert("RGB")
            label = Image.open(io.BytesIO(txn.get(f"label-{key}".encode()))).convert("L")
        masks = {"mask": (np.asarray(label) > 0).astype(np.uint8)}
        for field in ("char_mask", "line_mask"):
            path = self.ocr / (field + "s") / f"{key}.png"
            masks[field] = read_mask(path, 0, image.size)
        image, masks, quality = self.transform(index, image, masks)
        image, dct, qt = _jpeg_views(image, quality)
        return {
            "img": normalize_rgb(image),
            "pca": principal_component(image),
            "dct": dct,
            "qt": qt,
            "path": f"{key}.jpg",
            "name": f"{key}.png",
            "original_size": image.size[::-1],
            **{k: torch.from_numpy(v.copy())[None].long() for k, v in masks.items()},
        }


class DocDataset(_DocTamper):
    def __init__(self, args, name="DocTamperV1-TrainingSet"):
        super().__init__(args, name)
        self.augment = A.Compose(
            [
                A.Flip(p=0.5),
                A.HorizontalFlip(p=0.5),
                A.ToGray(p=0.5),
                A.OneOf([A.VerticalFlip(), A.RandomRotate90(), A.Transpose()], p=0.5),
            ],
            additional_targets={"char_mask": "mask", "line_mask": "mask"},
        )

    def transform(self, index, image, masks):
        if image.size != (512, 512):
            raise ValueError(
                f"Expected a 512×512 DocTamper crop at index {index}, got {image.size}"
            )
        data = self.augment(image=np.array(image), **masks)
        return Image.fromarray(data.pop("image")), data, np.random.randint(75, 101)


class DocValDataset(_DocTamper):
    def __init__(self, args, minq=75, name="DocTamperV1-TestingSet"):
        super().__init__(args, name)
        path = Path(__file__).resolve().parents[1] / "pks" / f"{name}_{minq}.pk"
        with path.open("rb") as file:
            self.record = pickle.load(file)

    def transform(self, index, image, masks):
        # Optional OCR robustness experiment. Never corrupt masks by default.
        if self.args.get("infer_random_mask_enable", False) and random.random() < self.args.get(
            "infer_random_mask_prob", 1
        ):
            ratio = random.choice(self.args.get("infer_random_mask_ratios", [0.05]))
            aspect = random.uniform(*self.args.get("infer_random_mask_aspect", (0.3, 3.0)))
            h, w = masks["mask"].shape
            area = max(1, int(h * w * ratio))
            height = max(1, min(h, round((area / aspect) ** 0.5)))
            width = max(1, min(w, round((area * aspect) ** 0.5)))
            y, x = random.randint(0, h - height), random.randint(0, w - width)
            for field in ("line_mask", "char_mask"):
                masks[field][y : y + height, x : x + width] = self.args.get(
                    "infer_random_mask_fill", 0
                )
        return image, masks, self.record[index][0]
