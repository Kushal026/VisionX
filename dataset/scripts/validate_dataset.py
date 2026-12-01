"""
Split staged images into stratified train/val/test sets and run full
dataset quality control checks (missing labels, invalid bboxes, leakage, etc.).
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil

DATASET_DIR = Path(__file__).resolve().parent.parent
STAGED_DIR = DATASET_DIR / "raw" / "staged"
PROCESSED_DIR = DATASET_DIR / "processed"
META_DIR = DATASET_DIR / "metadata"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def split_staged_to_processed(
    train_ratio: float = 0.7, val_ratio: float = 0.2, seed: int = 42
) -> dict:
    staged_imgs = STAGED_DIR / "images"
    staged_lbls = STAGED_DIR / "labels"
    if not staged_imgs.exists():
        raise FileNotFoundError("Staged directory not found. Run convert_annotations.py first.")

    for split in ("train", "val", "test"):
        img_out = PROCESSED_DIR / "images" / split
        lbl_out = PROCESSED_DIR / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for p in img_out.iterdir():
            if p.is_file() and p.name != ".gitkeep":
                p.unlink()
        for p in lbl_out.iterdir():
            if p.is_file() and p.name != ".gitkeep":
                p.unlink()

    # Group by rarest class present in image for stratified split
    class_freq: Counter[int] = Counter()
    items: list[tuple[Path, Path, list[int]]] = []
    for img_path in sorted(staged_imgs.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_path = staged_lbls / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        cls_ids = [
            int(line.split()[0])
            for line in lbl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not cls_ids:
            continue
        for c in set(cls_ids):
            class_freq[c] += 1
        items.append((img_path, lbl_path, cls_ids))

    by_primary_class: dict[int, list[tuple[Path, Path]]] = defaultdict(list)
    for img_path, lbl_path, cls_ids in items:
        rarest = min(set(cls_ids), key=lambda c: class_freq[c])
        by_primary_class[rarest].append((img_path, lbl_path))

    rng = random.Random(seed)
    counts = {"train": 0, "val": 0, "test": 0}

    for _, group in by_primary_class.items():
        rng.shuffle(group)
        n = len(group)
        if n == 1:
            splits = ["train"]
        elif n == 2:
            splits = ["train", "val"]
        else:
            n_train = max(1, int(round(n * train_ratio)))
            n_val = max(1, int(round(n * val_ratio)))
            if n_train + n_val >= n:
                n_train = max(1, n - 2)
                n_val = 1
            splits = (
                ["train"] * n_train
                + ["val"] * n_val
                + ["test"] * (n - n_train - n_val)
            )

        for (img_p, lbl_p), split in zip(group, splits):
            shutil.copy2(img_p, PROCESSED_DIR / "images" / split / img_p.name)
            shutil.copy2(lbl_p, PROCESSED_DIR / "labels" / split / lbl_p.name)
            counts[split] += 1

    return counts


def validate_processed_dataset() -> dict:
    class_names = json.loads((META_DIR / "class_names.json").read_text(encoding="utf-8"))
    num_classes = int(class_names["total_categories"])

    issues: list[str] = []
    split_hashes: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    total_boxes = 0

    for split in ("train", "val", "test"):
        img_dir = PROCESSED_DIR / "images" / split
        lbl_dir = PROCESSED_DIR / "labels" / split
        imgs = {
            p.stem: p
            for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        }
        lbls = {
            p.stem: p
            for p in lbl_dir.iterdir()
            if p.is_file() and p.suffix == ".txt"
        }

        missing_lbls = set(imgs.keys()) - set(lbls.keys())
        orphan_lbls = set(lbls.keys()) - set(imgs.keys())
        if missing_lbls:
            issues.append(f"[{split}] Missing labels for {len(missing_lbls)} images")
        if orphan_lbls:
            issues.append(f"[{split}] Orphan labels for {len(orphan_lbls)} files")

        for stem, img_p in imgs.items():
            split_counts[split] += 1
            h = hashlib.sha256(img_p.read_bytes()).hexdigest()
            if h in split_hashes[split]:
                issues.append(f"[{split}] Duplicate image hash: {img_p.name}")
            split_hashes[split].add(h)

            if stem in lbls:
                lines = [
                    ln.strip()
                    for ln in lbls[stem].read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                if not lines:
                    issues.append(f"[{split}] Empty annotation file: {lbls[stem].name}")
                for line in lines:
                    parts = line.split()
                    if len(parts) != 5:
                        issues.append(f"[{split}] Malformed box in {lbls[stem].name}")
                        continue
                    cid = int(parts[0])
                    xc, yc, w, h_box = [float(x) for x in parts[1:]]
                    if not (0 <= cid < num_classes):
                        issues.append(f"[{split}] Out-of-range class ID {cid} in {lbls[stem].name}")
                    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h_box <= 1.0):
                        issues.append(f"[{split}] Invalid bbox coords in {lbls[stem].name}")
                    total_boxes += 1

    # Check train/val/test leakage
    tv_leak = split_hashes["train"] & split_hashes["val"]
    tt_leak = split_hashes["train"] & split_hashes["test"]
    vt_leak = split_hashes["val"] & split_hashes["test"]
    if tv_leak or tt_leak or vt_leak:
        issues.append(
            f"Split leakage detected: train∩val={len(tv_leak)}, train∩test={len(tt_leak)}, val∩test={len(vt_leak)}"
        )

    return {
        "valid": len(issues) == 0,
        "split_images": split_counts,
        "total_images": sum(split_counts.values()),
        "total_annotations": total_boxes,
        "issues_count": len(issues),
        "issues": issues[:50],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split & validate VisionX processed dataset")
    parser.add_argument("--split", action="store_true", help="Split staged data into processed/")
    args = parser.parse_args()

    if args.split:
        split_res = split_staged_to_processed()
        print("Split result:", json.dumps(split_res))
    report = validate_processed_dataset()
    print(json.dumps(report, indent=2))
