"""
Visualize dataset comparison: side-by-side images with bounding boxes.

Usage:
    python visualize_comparison.py \
        --mine ./TrashDetective.yolov8 \
        --theirs ./ColleagueDataset \
        --pool-splits \
        --category only_they_found_trash \
        --n 10 \
        --output comparison_they_found.png

Categories:
    only_they_found_trash  — they labeled trash, your label is empty
    only_in_mine_trash     — image only in your dataset, with trash
    disagree_on_classes    — both found trash but different classes
    both_have_trash        — both found trash (shows side by side)
"""

import argparse
import os
import re
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
from difflib import SequenceMatcher
import yaml
import random

# ──────────────────────────────────────────────────────────────────
#  CLASSES & COLORS (using YOUR class IDs as canonical)
# ──────────────────────────────────────────────────────────────────

MY_CLASS_NAMES = {
    0: 'bulky waste',
    1: 'cardboard',
    2: 'litter',
    3: 'other',
    4: 'trash bag'
}

THEIR_CLASS_NAMES = {
    0: 'litter',
    1: 'bulky waste',
    2: 'garbage bag',
    3: 'cardboard',
    4: 'other garbage'
}

# Mapping: their class ID → my class ID
THEIR_TO_MINE = {
    0: 2,  # litter → litter
    1: 0,  # bulky waste → bulky waste
    2: 4,  # garbage bag → trash bag
    3: 1,  # cardboard → cardboard
    4: 3,  # other garbage → other
}

CLASS_COLORS_BGR = {
    0: (255, 100, 50),   # bulky waste — blue-ish
    1: (50, 200, 50),    # cardboard — green
    2: (50, 50, 255),    # litter — red
    3: (200, 200, 50),   # other — cyan
    4: (200, 50, 200),   # trash bag — magenta
}

SYNONYMS = {
    "garbage bag": "trash bag",
    "other garbage": "other",
}


# ──────────────────────────────────────────────────────────────────
#  FILENAME NORMALIZATION (same as compare_datasets.py)
# ──────────────────────────────────────────────────────────────────

def normalize_stem(stem):
    stem = re.sub(r'_(jpg|jpeg|png|bmp|tif|tiff|webp)\.rf\.[A-Za-z0-9]+$', '', stem)
    stem = stem.replace('-', '.')
    return stem


def get_image_map(folder):
    """Returns dict: normalized_stem → full file path"""
    img_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    result = {}
    folder = Path(folder)
    if folder.exists():
        for f in folder.iterdir():
            if f.suffix.lower() in img_extensions:
                norm = normalize_stem(f.stem)
                result[norm] = str(f)
    return result


def get_label_map(folder):
    """Returns dict: normalized_stem → full label file path"""
    result = {}
    folder = Path(folder)
    if folder.exists():
        for f in folder.iterdir():
            if f.suffix.lower() == '.txt':
                norm = normalize_stem(f.stem)
                result[norm] = str(f)
    return result


# ──────────────────────────────────────────────────────────────────
#  DRAWING
# ──────────────────────────────────────────────────────────────────

def draw_bboxes(img, label_path, class_names, class_id_remap=None):
    """Draw YOLO bounding boxes on image. Returns annotated copy + object count."""
    annotated = img.copy()
    h, w = annotated.shape[:2]
    count = 0

    if not label_path or not os.path.exists(label_path):
        return annotated, 0

    with open(label_path, 'r') as f:
        lines = f.readlines()

    class_counts = defaultdict(int)

    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue

        raw_class_id = int(parts[0])
        display_class_id = class_id_remap.get(raw_class_id, raw_class_id) if class_id_remap else raw_class_id
        color = CLASS_COLORS_BGR.get(display_class_id, (255, 255, 255))
        name = MY_CLASS_NAMES.get(display_class_id, f"class_{display_class_id}")
        class_counts[display_class_id] += 1
        count += 1

        if len(parts) == 5:
            _, xc, yc, bw, bh = map(float, parts)
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)
        elif len(parts) > 5:
            coords = list(map(float, parts[1:]))
            xs = [int(coords[i] * w) for i in range(0, len(coords), 2)]
            ys = [int(coords[i] * h) for i in range(1, len(coords), 2)]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
        else:
            continue

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label_text = name
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(annotated, label_text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Draw legend
    ly = 25
    total_text = f"Objects: {count}"
    cv2.putText(annotated, total_text, (10, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
    cv2.putText(annotated, total_text, (10, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    ly += 28

    for cid in sorted(class_counts):
        c = CLASS_COLORS_BGR.get(cid, (255, 255, 255))
        n = MY_CLASS_NAMES.get(cid, f"class_{cid}")
        txt = f"{n}: {class_counts[cid]}"
        cv2.rectangle(annotated, (10, ly - 12), (26, ly + 4), c, -1)
        cv2.putText(annotated, txt, (32, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(annotated, txt, (32, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        ly += 24

    return annotated, count


def add_title_bar(img, title, color=(60, 60, 60)):
    """Add a title bar on top of the image."""
    h, w = img.shape[:2]
    bar_h = 36
    bar = np.full((bar_h, w, 3), color, dtype=np.uint8)
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    tx = (w - tw) // 2
    cv2.putText(bar, title, (tx, bar_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return np.vstack([bar, img])


# ──────────────────────────────────────────────────────────────────
#  POOL DATASETS
# ──────────────────────────────────────────────────────────────────

def pool_dataset(base_path, splits):
    """Collect all images and labels across splits."""
    img_map = {}  # norm_stem → image_path
    lbl_map = {}  # norm_stem → label_path
    for split in splits:
        img_dir = Path(base_path) / split / "images"
        lbl_dir = Path(base_path) / split / "labels"
        for norm, path in get_image_map(img_dir).items():
            if norm not in img_map:
                img_map[norm] = path
        for norm, path in get_label_map(lbl_dir).items():
            if norm not in lbl_map:
                lbl_map[norm] = path
    return img_map, lbl_map


def has_objects(label_path):
    if not label_path or not os.path.exists(label_path):
        return False
    return len(open(label_path).read().strip()) > 0


# ──────────────────────────────────────────────────────────────────
#  CATEGORIZE
# ──────────────────────────────────────────────────────────────────

def get_class_ids(label_path, remap=None):
    """Read class IDs from a YOLO label file. Optionally remap IDs."""
    ids = defaultdict(int)
    if not label_path or not os.path.exists(label_path):
        return ids
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                cid = int(parts[0])
                if remap:
                    cid = remap.get(cid, cid)
                ids[cid] += 1
    return dict(ids)


def categorize(my_imgs, my_lbls, their_imgs, their_lbls):
    my_norms = set(my_imgs.keys())
    their_norms = set(their_imgs.keys())
    all_norms = my_norms | their_norms

    categories = {
        "both_have_trash": [],
        "only_they_found_trash": [],
        "only_in_mine_trash": [],
        "disagree_on_classes": [],
    }

    for norm in sorted(all_norms):
        in_mine = norm in my_norms
        in_theirs = norm in their_norms

        my_lbl = my_lbls.get(norm)
        their_lbl = their_lbls.get(norm)
        my_has = has_objects(my_lbl) if in_mine else False
        their_has = has_objects(their_lbl) if in_theirs else False

        entry = {
            "norm": norm,
            "my_img": my_imgs.get(norm),
            "their_img": their_imgs.get(norm),
            "my_lbl": my_lbl if my_has else None,
            "their_lbl": their_lbl if their_has else None,
            "my_has": my_has,
            "their_has": their_has,
        }

        if in_mine and in_theirs:
            if my_has and their_has:
                categories["both_have_trash"].append(entry)
                # Check for class disagreement
                my_ids = get_class_ids(my_lbl)
                their_ids = get_class_ids(their_lbl, remap=THEIR_TO_MINE)
                if set(my_ids.keys()) != set(their_ids.keys()):
                    categories["disagree_on_classes"].append(entry)
            elif not my_has and their_has:
                categories["only_they_found_trash"].append(entry)
        elif in_mine and not in_theirs:
            if my_has:
                categories["only_in_mine_trash"].append(entry)

    return categories


# ──────────────────────────────────────────────────────────────────
#  BUILD COMPARISON GRID
# ──────────────────────────────────────────────────────────────────

def build_grid(entries, category, n=10, img_size=640):
    """Build a grid of side-by-side comparisons."""
    if len(entries) > n:
        entries = random.sample(entries, n)

    rows = []
    for e in entries:
        # Load images
        if category == "only_in_mine_trash":
            img_path = e["my_img"]
            if not img_path:
                continue
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, (img_size, img_size))

            clean = img.copy()
            clean = add_title_bar(clean, "Original (not in their dataset)", (100, 60, 60))
            annotated, _ = draw_bboxes(img, e["my_lbl"], MY_CLASS_NAMES)
            annotated = add_title_bar(annotated, "My labels", (50, 120, 50))
            row = np.hstack([clean, annotated])

        elif category == "only_they_found_trash":
            # Both have the image, but only they have labels
            my_img_path = e["my_img"]
            their_img_path = e["their_img"]

            if my_img_path:
                img_mine = cv2.imread(my_img_path)
            elif their_img_path:
                img_mine = cv2.imread(their_img_path)
            else:
                continue

            if their_img_path:
                img_theirs = cv2.imread(their_img_path)
            else:
                img_theirs = img_mine.copy()

            if img_mine is None or img_theirs is None:
                continue

            img_mine = cv2.resize(img_mine, (img_size, img_size))
            img_theirs = cv2.resize(img_theirs, (img_size, img_size))

            left = add_title_bar(img_mine, "Mine: NO LABELS (empty)", (50, 50, 180))
            right, _ = draw_bboxes(img_theirs, e["their_lbl"], THEIR_CLASS_NAMES, THEIR_TO_MINE)
            right = add_title_bar(right, "Theirs: found trash", (50, 120, 50))
            row = np.hstack([left, right])

        elif category in ("both_have_trash", "disagree_on_classes"):
            my_img_path = e["my_img"]
            their_img_path = e["their_img"] or my_img_path

            img_mine = cv2.imread(my_img_path) if my_img_path else None
            img_theirs = cv2.imread(their_img_path) if their_img_path else None
            if img_mine is None:
                continue
            if img_theirs is None:
                img_theirs = img_mine.copy()

            img_mine = cv2.resize(img_mine, (img_size, img_size))
            img_theirs = cv2.resize(img_theirs, (img_size, img_size))

            left, _ = draw_bboxes(img_mine, e["my_lbl"], MY_CLASS_NAMES)
            left = add_title_bar(left, "My labels", (50, 120, 50))
            right, _ = draw_bboxes(img_theirs, e["their_lbl"], THEIR_CLASS_NAMES, THEIR_TO_MINE)
            right = add_title_bar(right, "Their labels", (180, 100, 50))
            row = np.hstack([left, right])
        else:
            continue

        # Add image name at top
        short_name = e["norm"][:60] + "..." if len(e["norm"]) > 60 else e["norm"]
        name_bar = np.full((28, row.shape[1], 3), (40, 40, 40), dtype=np.uint8)
        cv2.putText(name_bar, short_name, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        row = np.vstack([name_bar, row])

        rows.append(row)

    if not rows:
        print("No images found to visualize.")
        return None

    # Add spacing between rows
    spacer_h = 4
    spaced_rows = []
    for i, row in enumerate(rows):
        spaced_rows.append(row)
        if i < len(rows) - 1:
            spacer = np.full((spacer_h, row.shape[1], 3), (30, 30, 30), dtype=np.uint8)
            spaced_rows.append(spacer)

    grid = np.vstack(spaced_rows)
    return grid


# ──────────────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Visualize dataset comparison")
    parser.add_argument("--mine", required=True)
    parser.add_argument("--theirs", required=True)
    parser.add_argument("--category", default="only_they_found_trash",
                        choices=["only_they_found_trash", "only_in_mine_trash",
                                 "both_have_trash", "disagree_on_classes"])
    parser.add_argument("--n", type=int, default=10, help="Number of images to show")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--pool-splits", action="store_true")
    parser.add_argument("--output", default=None, help="Save to file instead of displaying")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--img-size", type=int, default=640)

    args = parser.parse_args()
    random.seed(args.seed)

    print("Pooling datasets...")
    my_imgs, my_lbls = pool_dataset(args.mine, args.splits)
    their_imgs, their_lbls = pool_dataset(args.theirs, args.splits)
    print(f"  Mine:   {len(my_imgs)} images, {len(my_lbls)} labels")
    print(f"  Theirs: {len(their_imgs)} images, {len(their_lbls)} labels")

    print("Categorizing...")
    categories = categorize(my_imgs, my_lbls, their_imgs, their_lbls)
    for cat, entries in categories.items():
        print(f"  {cat}: {len(entries)}")

    entries = categories.get(args.category, [])
    if not entries:
        print(f"No images in category '{args.category}'")
        return

    print(f"\nVisualizing {min(args.n, len(entries))} of {len(entries)} '{args.category}' images...")
    grid = build_grid(entries, args.category, n=args.n, img_size=args.img_size)

    if grid is None:
        return

    if args.output:
        cv2.imwrite(args.output, grid)
        print(f"Saved to {args.output}")
    else:
        grid_rgb = cv2.cvtColor(grid, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(16, 5 * min(args.n, len(entries))))
        plt.imshow(grid_rgb)
        plt.axis('off')
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()