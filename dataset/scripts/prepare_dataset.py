"""
End-to-end VisionX 500+ Category Dataset Preparation Pipeline.

Orchestrates:
1. filter_categories.py (601 Open Images V7 + custom everyday classes -> 612 total)
2. download_dataset.py (selective resumable download)
3. convert_annotations.py (YOLO format conversion)
4. deduplicate_images.py (exact + perceptual deduplication)
5. validate_dataset.py (stratified split + quality control)
6. generate_statistics.py (dataset_statistics.json)
"""

import argparse
import json
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from filter_categories import build_class_mapping
from download_dataset import run_download
from convert_annotations import convert_all
from deduplicate_images import deduplicate_staged
from validate_dataset import split_staged_to_processed, validate_processed_dataset
from generate_statistics import generate_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare VisionX 500+ category dataset")
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--max-per-category", type=int, default=5)
    parser.add_argument("--everyday-only", action="store_true")
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    print("1/6 Generating 500+ category mapping...")
    mapping = build_class_mapping()
    print(f"    -> {mapping['total_categories']} categories mapped.")

    if not args.skip_download:
        print(f"2/6 Downloading Open Images V7 ({args.split}, max {args.max_per_category}/cat)...")
        dl = run_download(
            split=args.split,
            max_per_category=args.max_per_category,
            everyday_only=args.everyday_only,
            categories=args.categories,
        )
        print("    ->", json.dumps(dl))
    else:
        print("2/6 Skipping download (--skip-download).")

    print("3/6 Converting annotations to YOLO format...")
    conv = convert_all()
    print("    ->", json.dumps(conv))

    print("4/6 Deduplicating staged images...")
    dedup = deduplicate_staged()
    print("    ->", json.dumps(dedup))

    print("5/6 Stratified splitting & validating dataset...")
    split_res = split_staged_to_processed()
    val_res = validate_processed_dataset()
    print("    -> Split:", json.dumps(split_res))
    print("    -> Valid:", val_res["valid"], "Issues:", val_res["issues_count"])

    print("6/6 Generating dataset_statistics.json...")
    stats = generate_stats()
    print(
        f"    -> Populated categories: {stats['populated_categories_count']}/{stats['total_defined_categories']}, "
        f"Images: {stats['total_images']}, Instances: {stats['total_object_instances']}"
    )


if __name__ == "__main__":
    main()
