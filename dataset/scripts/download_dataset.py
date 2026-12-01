"""
Selective, resumable Open Images V7 downloader for VisionX.

Downloads only the requested categories (up to --max-per-category images each),
verifies image integrity, and preserves original license & author attribution.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from io import BytesIO
import json
from pathlib import Path
from PIL import Image
import requests

DATASET_DIR = Path(__file__).resolve().parent.parent
RAW_OI_DIR = DATASET_DIR / "raw" / "open_images"
META_DIR = DATASET_DIR / "metadata"

OPEN_IMAGES_URLS = {
    "validation": {
        "bbox": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
        "images": "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
    },
    "test": {
        "bbox": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
        "images": "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv",
    },
}


def download_file_resumable(url: str, dest: Path) -> Path:
    """Download a metadata CSV file if not already cached locally."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)
    return dest


def load_target_mids(
    everyday_only: bool = False, categories: list[str] | None = None
) -> dict[str, dict]:
    """Load Open Images MID -> VisionX category metadata from class_mapping.json."""
    mapping_file = META_DIR / "class_mapping.json"
    if not mapping_file.exists():
        raise FileNotFoundError(
            "class_mapping.json not found. Run filter_categories.py first."
        )
    data = json.loads(mapping_file.read_text(encoding="utf-8"))
    oi_cats = {
        c["source_id"]: c
        for c in data["categories"]
        if c["source"] == "open_images_v7"
    }

    if categories:
        wanted = {c.strip().lower() for c in categories if c.strip()}
        return {
            mid: info
            for mid, info in oi_cats.items()
            if info["name"].lower() in wanted or mid.lower() in wanted
        }

    if everyday_only:
        everyday_ids = {
            v["source_id"]
            for v in data["everyday_object_audit"].values()
            if v["status"] == "available_in_open_images_v7"
        }
        return {mid: info for mid, info in oi_cats.items() if mid in everyday_ids}

    return oi_cats


def _download_single_image(
    split: str, image_id: str, img_dir: Path, fallback_url: str
) -> tuple[str, bool, str]:
    dest = img_dir / f"{image_id}.jpg"
    if dest.exists() and dest.stat().st_size > 0:
        return image_id, True, "cached"

    urls = [f"https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg"]
    if fallback_url:
        urls.append(fallback_url)

    for url in urls:
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200 or not resp.content:
                continue
            # Verify image is not corrupted
            with Image.open(BytesIO(resp.content)) as im:
                im.verify()
            with Image.open(BytesIO(resp.content)) as im:
                rgb = im.convert("RGB")
                rgb.save(dest, format="JPEG", quality=92)
            return image_id, True, "downloaded"
        except Exception:
            if dest.exists():
                dest.unlink(missing_ok=True)
            continue

    return image_id, False, "failed"


def run_download(
    split: str = "validation",
    max_per_category: int = 5,
    everyday_only: bool = False,
    categories: list[str] | None = None,
    workers: int = 8,
) -> dict:
    if split not in OPEN_IMAGES_URLS:
        raise ValueError(f"Unsupported split '{split}'. Choose from {list(OPEN_IMAGES_URLS)}")

    target_mids = load_target_mids(everyday_only=everyday_only, categories=categories)
    if not target_mids:
        raise ValueError("No matching Open Images V7 categories selected.")

    bbox_csv = download_file_resumable(
        OPEN_IMAGES_URLS[split]["bbox"],
        RAW_OI_DIR / f"{split}-annotations-bbox.csv",
    )
    meta_csv = download_file_resumable(
        OPEN_IMAGES_URLS[split]["images"],
        RAW_OI_DIR / f"{split}-images-with-rotation.csv",
    )

    # 1. Scan bbox CSV selectively for target MIDs
    per_cat_images: dict[str, set[str]] = {mid: set() for mid in target_mids}
    selected_image_ids: set[str] = set()
    annotations_by_image: dict[str, list[dict]] = {}

    with bbox_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mid = row.get("LabelName", "").strip()
            if mid not in target_mids:
                continue
            img_id = row.get("ImageID", "").strip()
            if not img_id:
                continue

            if len(per_cat_images[mid]) < max_per_category or img_id in per_cat_images[mid]:
                per_cat_images[mid].add(img_id)
                selected_image_ids.add(img_id)
                annotations_by_image.setdefault(img_id, []).append(
                    {
                        "label_mid": mid,
                        "xmin": float(row["XMin"]),
                        "xmax": float(row["XMax"]),
                        "ymin": float(row["YMin"]),
                        "ymax": float(row["YMax"]),
                        "is_occluded": row.get("IsOccluded", "0") == "1",
                        "is_truncated": row.get("IsTruncated", "0") == "1",
                        "is_depiction": row.get("IsDepiction", "0") == "1",
                    }
                )

    # 2. Load attribution & license info for selected images
    attribution_by_image: dict[str, dict] = {}
    with meta_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row.get("ImageID", "").strip()
            if img_id in selected_image_ids:
                attribution_by_image[img_id] = {
                    "original_url": row.get("OriginalURL", ""),
                    "license": row.get("License", ""),
                    "author": row.get("Author", ""),
                    "title": row.get("Title", ""),
                }

    # 3. Download images concurrently & resumably
    img_dir = RAW_OI_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    downloaded_ids: set[str] = set()
    failed_count = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                _download_single_image,
                split,
                img_id,
                img_dir,
                attribution_by_image.get(img_id, {}).get("original_url", ""),
            )
            for img_id in sorted(selected_image_ids)
        ]
        for fut in as_completed(futures):
            img_id, ok, _ = fut.result()
            if ok:
                downloaded_ids.add(img_id)
            else:
                failed_count += 1

    manifest_path = RAW_OI_DIR / "downloaded_manifest.json"
    existing_manifest = {}
    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for img_id in downloaded_ids:
        existing_manifest[img_id] = {
            "split": split,
            "image_path": str(img_dir / f"{img_id}.jpg"),
            "annotations": annotations_by_image.get(img_id, []),
            "attribution": attribution_by_image.get(img_id, {}),
        }

    manifest_path.write_text(
        json.dumps(existing_manifest, indent=2), encoding="utf-8"
    )

    return {
        "split": split,
        "target_categories": len(target_mids),
        "selected_images": len(selected_image_ids),
        "downloaded_or_cached": len(downloaded_ids),
        "failed_downloads": failed_count,
        "total_manifest_images": len(existing_manifest),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Selective Open Images V7 downloader")
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--max-per-category", type=int, default=5)
    parser.add_argument("--everyday-only", action="store_true")
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    summary = run_download(
        split=args.split,
        max_per_category=args.max_per_category,
        everyday_only=args.everyday_only,
        categories=args.categories,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2))
