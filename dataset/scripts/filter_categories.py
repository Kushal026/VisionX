"""
Retrieve official Open Images V7 boxable categories, verify everyday object
coverage, and generate VisionX 500+ class mapping & YAML configuration.
"""

import csv
import io
import json
from pathlib import Path
import requests
import yaml

DATASET_DIR = Path(__file__).resolve().parent.parent
RAW_OI_DIR = DATASET_DIR / "raw" / "open_images"
META_DIR = DATASET_DIR / "metadata"

OIDV7_CLASSES_URL = (
    "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
)

# Everyday items explicitly required by VisionX (with exact Open Images V7 names where present)
REQUIRED_EVERYDAY_CATEGORIES = [
    "Pen",
    "Pencil",
    "Toothbrush",
    "Ruler",
    "Eraser",
    "Marker",
    "Sharpener",
    "Notebook",
    "Calculator",
    "Remote control",
    "Headphones",
    "Charger",
    "USB cable",
    "Scissors",
    "Stapler",
    "Computer mouse",
    "Computer keyboard",
    "Water bottle",
    "Glass",
    "Mug",
    "Wallet",
    "Keys",
    "Sunglasses",
    "Power bank",
    "Watch",
    "Tape dispenser",
]

# Explicit verified equivalents in Open Images V7 (never falsely map distinct objects)
VERIFIED_OI_ALIASES = {
    "Sharpener": "Pencil sharpener",
}


def fetch_or_load_oidv7_classes() -> list[tuple[str, str]]:
    RAW_OI_DIR.mkdir(parents=True, exist_ok=True)
    cached_csv = RAW_OI_DIR / "oidv7-class-descriptions-boxable.csv"

    if cached_csv.exists():
        text = cached_csv.read_text(encoding="utf-8")
    else:
        resp = requests.get(OIDV7_CLASSES_URL, timeout=30)
        resp.raise_for_status()
        text = resp.text
        cached_csv.write_text(text, encoding="utf-8")

    rows = list(csv.reader(io.StringIO(text)))
    classes: list[tuple[str, str]] = []
    for row in rows[1:]:
        if len(row) >= 2 and row[0].strip() and row[1].strip():
            classes.append((row[0].strip(), row[1].strip()))
    return classes


def build_class_mapping() -> dict:
    META_DIR.mkdir(parents=True, exist_ok=True)
    oi_classes = fetch_or_load_oidv7_classes()
    oi_by_lower = {name.lower(): (mid, name) for mid, name in oi_classes}

    mapping_entries: list[dict] = []
    names_dict: dict[int, str] = {}

    # 1. Add all 601 official Open Images V7 boxable categories
    for idx, (mid, display_name) in enumerate(oi_classes):
        mapping_entries.append(
            {
                "visionx_id": idx,
                "name": display_name,
                "source": "open_images_v7",
                "source_id": mid,
            }
        )
        names_dict[idx] = display_name

    # 2. Check all 26 required everyday categories; add missing ones as explicit custom classes
    everyday_audit: dict[str, dict] = {}
    next_id = len(mapping_entries)
    for req in REQUIRED_EVERYDAY_CATEGORIES:
        lookup_name = VERIFIED_OI_ALIASES.get(req, req)
        match = oi_by_lower.get(lookup_name.lower())
        if match:
            mid, oi_name = match
            vid = next(
                e["visionx_id"] for e in mapping_entries if e["source_id"] == mid
            )
            everyday_audit[req] = {
                "status": "available_in_open_images_v7",
                "visionx_id": vid,
                "mapped_name": oi_name,
                "source_id": mid,
            }
        else:
            mapping_entries.append(
                {
                    "visionx_id": next_id,
                    "name": req,
                    "source": "custom",
                    "source_id": f"custom_{req.lower().replace(' ', '_')}",
                }
            )
            names_dict[next_id] = req
            everyday_audit[req] = {
                "status": "requires_custom_collection",
                "visionx_id": next_id,
                "mapped_name": req,
                "custom_dir": "dataset/custom/",
            }
            next_id += 1

    class_names_payload = {
        "total_categories": len(names_dict),
        "open_images_v7_count": len(oi_classes),
        "custom_everyday_count": len(names_dict) - len(oi_classes),
        "names": {str(k): v for k, v in names_dict.items()},
    }
    class_mapping_payload = {
        "total_categories": len(mapping_entries),
        "everyday_object_audit": everyday_audit,
        "categories": mapping_entries,
    }

    (META_DIR / "class_names.json").write_text(
        json.dumps(class_names_payload, indent=2), encoding="utf-8"
    )
    (META_DIR / "class_mapping.json").write_text(
        json.dumps(class_mapping_payload, indent=2), encoding="utf-8"
    )

    # Write Ultralytics dataset YAML
    yaml_payload = {
        "path": str((DATASET_DIR / "processed").resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(names_dict),
        "names": names_dict,
    }
    with (DATASET_DIR / "visionx_500plus.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_payload, f, sort_keys=False, allow_unicode=True)

    return class_mapping_payload


if __name__ == "__main__":
    result = build_class_mapping()
    avail = sum(
        1
        for v in result["everyday_object_audit"].values()
        if v["status"] == "available_in_open_images_v7"
    )
    custom = result["total_categories"] - 601
    print(
        f"Generated VisionX mapping: {result['total_categories']} total categories "
        f"(601 Open Images V7 + {custom} custom everyday classes; "
        f"{avail}/26 everyday items matched in Open Images V7)."
    )
