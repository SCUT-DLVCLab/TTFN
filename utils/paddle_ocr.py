"""Generate TTFN line and character/word masks with PP-OCRv5."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def line_quad(points):
    """Return the line corners in top-left, top-right, bottom-right, bottom-left order."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) != 4:
        points = cv2.boxPoints(cv2.minAreaRect(points))
    sums = points.sum(axis=1)
    diffs = points[:, 1] - points[:, 0]
    return points[[sums.argmin(), diffs.argmin(), sums.argmax(), diffs.argmax()]]


def build_masks(result, shape):
    """Rasterize recognized lines and their non-space tokens at the source resolution."""
    height, width = shape
    line_mask = np.zeros(shape, dtype=np.uint8)
    char_mask = np.zeros_like(line_mask)
    if result is None:
        return line_mask, char_mask
    lines = result["rec_polys"]
    regions = result.get("text_word_region", [])
    words = result.get("text_word", [])
    if len(lines) != len(regions) or len(lines) != len(words):
        raise ValueError("PaddleOCR returned incomplete word boxes. Check return_word_box support.")

    def fill(mask, points):
        points = np.asarray(points, dtype=np.int32).reshape(-1, 2).copy()
        np.clip(points, (0, 0), (width - 1, height - 1), out=points)
        cv2.fillPoly(mask, [points], 255)

    for poly, boxes, tokens in zip(lines, regions, words):
        fill(line_mask, poly)
        spans = []
        for box, token in zip(boxes, tokens):
            if isinstance(token, str) and token.strip():
                xs = np.asarray(box, dtype=np.float32).reshape(-1, 2)[:, 0]
                spans.append((float(xs.min()), float(xs.max())))
        if not spans:
            continue

        # Map each token's horizontal extent onto both slanted edges of its line.
        tl, tr, br, bl = line_quad(poly)
        left = min(start for start, _ in spans)
        extent = max(max(end for _, end in spans) - left, 1e-6)
        for start, end in spans:
            t0, t1 = (start - left) / extent, (end - left) / extent
            quad = [
                tl + (tr - tl) * t0,
                tl + (tr - tl) * t1,
                bl + (br - bl) * t1,
                bl + (br - bl) * t0,
            ]
            fill(char_mask, np.rint(quad))
    return line_mask, char_mask


def image_files(root, output):
    """Preserve relative paths and reject ambiguous output names before inference."""
    files = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in EXTENSIONS or not path.is_file():
            continue
        if any(output / folder in path.parents for folder in ("line_masks", "char_masks")):
            continue
        name = path.relative_to(root).with_suffix(".png")
        if name in files:
            raise ValueError(f"Both {files[name]} and {path} map to {name}")
        files[name] = path
    if not files:
        raise ValueError(f"No supported images found in {root}")
    yield from files.items()


def doc_images(root):
    """Read the original DocTamper images directly from a split's LMDB."""
    import lmdb

    with lmdb.open(str(root), readonly=True, lock=False, readahead=False) as env:
        with env.begin() as txn:
            size = int(txn.get(b"num-samples"))
            for index in range(size):
                key = f"{index:09d}"
                yield Path(key + ".png"), txn.get(f"image-{key}".encode())


def make_ocr(device):
    from paddleocr import PaddleOCR

    if not hasattr(PaddleOCR, "predict"):
        raise ImportError("This script requires PaddleOCR 3.x with return_word_box support.")

    return PaddleOCR(
        text_detection_model_name="PP-OCRv5_server_det",
        text_recognition_model_name="PP-OCRv5_server_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device=device,
    )


def generate(sources, output, device, overwrite=False, blank_on_error=False):
    ocr = None
    saved = skipped = failed = blanks = 0
    for name, source in sources:
        paths = [output / folder / name for folder in ("line_masks", "char_masks")]
        if not overwrite and all(p.is_file() for p in paths):
            skipped += 1
            continue
        if ocr is None:
            ocr = make_ocr(device)
        try:
            if isinstance(source, Path):
                image = cv2.imread(str(source))
            elif source:
                image = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR)
            else:
                image = None
            if image is None:
                raise ValueError("Could not read source image")
            try:
                results = ocr.predict(image, return_word_box=True)
                result = results[0] if results else None
            except Exception as exc:
                if not blank_on_error:
                    raise
                print(f"{name}: OCR failed, writing blank masks: {exc}", file=sys.stderr)
                result = None
                blanks += 1
            masks = build_masks(result, image.shape[:2])
            for path, mask in zip(paths, masks):
                if not overwrite and path.is_file():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(path), mask):
                    raise OSError(f"Could not write {path}")
            saved += 1
        except Exception as exc:
            failed += 1
            print(f"{name}: {exc}", file=sys.stderr)
        if (saved + failed) % 100 == 0:
            print(f"Saved {saved}, skipped {skipped}, failed {failed}", flush=True)
    print(f"Saved {saved}, skipped {skipped}, blank fallbacks {blanks}, failed {failed}")
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-dir", type=Path, help="Image folder, scanned recursively")
    source.add_argument("--lmdb-dir", type=Path, help="DocTamper split containing data.mdb")
    parser.add_argument("--output-dir", type=Path, required=True, help="Root for both mask folders")
    parser.add_argument("--device", default="cpu", help="Paddle device, e.g. cpu or gpu:0")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing masks")
    parser.add_argument(
        "--blank-on-error",
        action="store_true",
        help="Save blank masks on OCR exceptions (original DocTamper behavior)",
    )
    args = parser.parse_args()
    root = (args.input_dir or args.lmdb_dir).resolve()
    output = args.output_dir.resolve()
    if not root.is_dir():
        parser.error(f"Missing input directory: {root}")
    if args.lmdb_dir and not (root / "data.mdb").is_file():
        parser.error(f"No data.mdb in {root}")
    sources = doc_images(root) if args.lmdb_dir else image_files(root, output)
    try:
        return generate(sources, output, args.device, args.overwrite, args.blank_on_error)
    except (ImportError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
