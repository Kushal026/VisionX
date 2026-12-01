"""
Convert Open Images V7 bounding boxes and optional custom annotations
into consistent VisionX YOLO-format labels in dataset/raw/staged/.
"""

import json
from pathlib import Path
import shutil
from PIL import Image

DATASET_DIR = Path(__file__).resolve().parent.parent
RAW_OI_DIR = DATASET_DIR / "raw" / "open_images"
CUSTOM_DIR = DATASET_DIR / "custom"
STAGED_DIR = DATASET_DIR / "raw" / "staged"
META_DIR = DATASET_DIR / "metadata"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _clamp_box(xmin: float, xmax: float, ymin: float, ymax: float) -> tuple[float, float, float, float] | None:
    x1 = max(0.0, min(1.0, xmin))
    x2 = max(0.0, min(1.0, xmax))
    y1 = max(0.0, min(1.0, ymin))
    y2 = max(0.0, min(1.0, ymax))
    w = x2 - x1
    h = y2 - y1
    if w <= 0.002 or h <= 0.002:
        return None
    xc = x1 + w / 2.0
    yc = y1 + h / 2.0
    return round(xc, 6), round(yc, 6), round(w, 6), round(h, 6)


def convert_all() -> dict:
    mapping_file = META_DIR / "class_mapping.json"
    if not mapping_file.exists():
        raise FileNotFoundError("class_mapping.json not found. Run filter_categories.py first.")

    mapping_data = json.loads(mapping_file.read_text(encoding="utf-8"))
    mid_to_vid = {
        c["source_id"]: c["visionx_id"]
        for c in mapping_data["categories"]
        if c["source"] == "open_images_v7"
    }
    num_classes = mapping_data["total_categories"]

    staged_imgs = STAGED_DIR / "images"
    staged_lbls = STAGED_DIR / "labels"
    if STAGED_DIR.exists():
        shutil.rmtree(STAGED_DIR)
    staged_imgs.mkdir(parents=True, exist_ok=True)
    staged_lbls.mkdir(parents=True, exist_ok=True)

    converted_images = 0
    total_boxes = 0
    skipped_invalid_boxes = 0
    skipped_corrupt_images = 0

    manifest_path = RAW_OI_DIR / "downloaded_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for img_id, entry in manifest.items():
            src_img = Path(entry["image_path"])
            if not src_img.exists():
                continue
            try:
                with Image.open(src_img) as im:
                    im.verify()
            except Exception:
                skipped_corrupt_images += 1
                continue

            yolo_lines: list[str] = []
            for ann in entry.get("annotations", []):
                mid = ann.get("label_mid")
                if mid not in mid_to_vid:
                    continue
                vid = mid_to_vid[mid]
                box = _clamp_box(ann["xmin"], ann["xmax"], ann["ymin"], ann["ymax"])
                if box is None:
                    skipped_invalid_boxes += 1
                    continue
                xc, yc, w, h = box
                yolo_lines.append(f"{vid} {xc} {yc} {w} {h}")

            if not yolo_lines:
                continue

            shutil.copy2(src_img, staged_imgs / f"{img_id}.jpg")
            (staged_lbls / f"{img_id}.txt").write_text(
                "\n".join(yolo_lines) + "\n", encoding="utf-8"
            )
            converted_images += 1
            total_boxes += len(yolo_lines)

    # Also include user-annotated custom everyday images from dataset/custom/
    custom_imgs_dir = CUSTOM_DIR / "images"
    custom_lbls_dir = CUSTOM_DIR / "labels"
    custom_added = 0
    if custom_imgs_dir.exists() and custom_lbls_dir.exists():
        for img_path in custom_imgs_dir.iterdir():
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            lbl_path = custom_lbls_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue

            valid_lines: list[str] = []
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                xc, yc, w, h = [float(v) for v in parts[1:]]
                if 0 <= cls_id < num_classes and all(0.0 <= v <= 1.0 for v in (xc, yc, w, h)) and w > 0 and h > 0:
                    valid_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

            if not valid_lines:
                continue

            dest_name = f"custom_{img_path.stem}"
            shutil.copy2(img_path, staged_imgs / f"{dest_name}{img_path.suffix.lower()}")
            (staged_lbls / f"{dest_name}.txt").write_text(
                "\n".join(valid_lines) + "\n", encoding="utf-8"
            )
            custom_added += 1
            total_boxes += len(valid_lines)

    return {
        "converted_oi_images": converted_images,
        "custom_images_added": custom_added,
        "total_staged_images": converted_images + custom_added,
        "total_yolo_boxes": total_boxes,
        "skipped_invalid_boxes": skipped_invalid_boxes,
        "skipped_corrupt_images": skipped_corrupt_images,
    }


if __name__ == "__main__":
    print(json.dumps(convert_all(), indent=2))
