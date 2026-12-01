"""
Generate dataset_statistics.json from the processed VisionX dataset.
Records exact image/instance counts per category, split distribution,
and underrepresented categories (< 10 instances).
"""

from collections import Counter
import json
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = DATASET_DIR / "processed"
META_DIR = DATASET_DIR / "metadata"


def generate_stats() -> dict:
    names_data = json.loads((META_DIR / "class_names.json").read_text(encoding="utf-8"))
    id_to_name = {int(k): v for k, v in names_data["names"].items()}

    split_images = {"train": 0, "val": 0, "test": 0}
    split_instances = {"train": 0, "val": 0, "test": 0}
    per_cat_splits: dict[int, dict[str, int]] = {
        cid: {"train": 0, "val": 0, "test": 0} for cid in id_to_name
    }
    per_cat_images: dict[int, int] = {cid: 0 for cid in id_to_name}

    for split in ("train", "val", "test"):
        lbl_dir = PROCESSED_DIR / "labels" / split
        if not lbl_dir.exists():
            continue
        for lbl_file in lbl_dir.glob("*.txt"):
            split_images[split] += 1
            seen_in_img: set[int] = set()
            for line in lbl_file.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                if cid in per_cat_splits:
                    per_cat_splits[cid][split] += 1
                    split_instances[split] += 1
                    seen_in_img.add(cid)
            for cid in seen_in_img:
                per_cat_images[cid] += 1

    populated_categories = []
    underrepresented_categories = []
    for cid, name in id_to_name.items():
        tr = per_cat_splits[cid]["train"]
        va = per_cat_splits[cid]["val"]
        te = per_cat_splits[cid]["test"]
        tot = tr + va + te
        if tot > 0:
            populated_categories.append(
                {
                    "class_id": cid,
                    "name": name,
                    "images": per_cat_images[cid],
                    "instances": tot,
                    "train_instances": tr,
                    "val_instances": va,
                    "test_instances": te,
                }
            )
        if tot < 10:
            underrepresented_categories.append(name)

    stats = {
        "total_defined_categories": len(id_to_name),
        "populated_categories_count": len(populated_categories),
        "underrepresented_categories_count": len(underrepresented_categories),
        "total_images": sum(split_images.values()),
        "total_object_instances": sum(split_instances.values()),
        "split_image_distribution": split_images,
        "split_instance_distribution": split_instances,
        "populated_categories": sorted(
            populated_categories, key=lambda x: x["instances"], reverse=True
        ),
        "underrepresented_sample_names": underrepresented_categories[:50],
    }

    (META_DIR / "dataset_statistics.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats


if __name__ == "__main__":
    s = generate_stats()
    print(
        json.dumps(
            {
                "total_defined_categories": s["total_defined_categories"],
                "populated_categories_count": s["populated_categories_count"],
                "total_images": s["total_images"],
                "total_object_instances": s["total_object_instances"],
                "split_image_distribution": s["split_image_distribution"],
            },
            indent=2,
        )
    )
