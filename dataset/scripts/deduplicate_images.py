"""
Deduplicate staged images using exact SHA-256 and perceptual dHash
so exact and near-duplicate images are removed before splitting.
"""

import hashlib
import json
from pathlib import Path
from PIL import Image

DATASET_DIR = Path(__file__).resolve().parent.parent
STAGED_DIR = DATASET_DIR / "raw" / "staged"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _dhash(path: Path, hash_size: int = 8) -> int:
    with Image.open(path) as im:
        gray = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = list(gray.getdata())
    diff = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            if pixels[offset + col] > pixels[offset + col + 1]:
                diff |= 1 << (row * hash_size + col)
    return diff


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def deduplicate_staged(max_dhash_distance: int = 4) -> dict:
    imgs_dir = STAGED_DIR / "images"
    lbls_dir = STAGED_DIR / "labels"
    if not imgs_dir.exists():
        return {"kept": 0, "removed_exact": 0, "removed_near": 0}

    seen_sha: set[str] = set()
    kept_dhashes: list[int] = []
    removed_exact = 0
    removed_near = 0
    kept = 0

    for img_path in sorted(imgs_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_path = lbls_dir / f"{img_path.stem}.txt"

        sha = _sha256(img_path)
        if sha in seen_sha:
            img_path.unlink(missing_ok=True)
            lbl_path.unlink(missing_ok=True)
            removed_exact += 1
            continue

        try:
            dh = _dhash(img_path)
        except Exception:
            img_path.unlink(missing_ok=True)
            lbl_path.unlink(missing_ok=True)
            removed_exact += 1
            continue

        if any(_hamming(dh, prev) <= max_dhash_distance for prev in kept_dhashes):
            img_path.unlink(missing_ok=True)
            lbl_path.unlink(missing_ok=True)
            removed_near += 1
            continue

        seen_sha.add(sha)
        kept_dhashes.append(dh)
        kept += 1

    return {
        "kept_unique_images": kept,
        "removed_exact_duplicates": removed_exact,
        "removed_near_duplicates": removed_near,
    }


if __name__ == "__main__":
    print(json.dumps(deduplicate_staged(), indent=2))
