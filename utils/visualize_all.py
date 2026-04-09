"""
Visualize all labeled images in a YOLO dataset folder and save annotated versions.

Usage:
    python visualize_all.py \
        --dataset ./TrashDetective.yolov8 \
        --split train \
        --output ./results_train

    # Only images with labels (skip empty)
    python visualize_all.py \
        --dataset ./TrashDetective.yolov8 \
        --split train \
        --output ./results_train \
        --only-labeled

    # Also do val
    python visualize_all.py \
        --dataset ./TrashDetective.yolov8 \
        --split val \
        --output ./results_val
"""

import argparse
import os
import cv2
from pathlib import Path
from collections import defaultdict

CLASS_NAMES = {
    0: 'bulky waste',
    1: 'cardboard',
    2: 'litter',
    3: 'other',
    4: 'trash bag'
}

CLASS_COLORS_BGR = {
    0: (255, 100, 50),
    1: (50, 200, 50),
    2: (50, 50, 255),
    3: (200, 200, 50),
    4: (200, 50, 200),
}


def draw_bboxes(img, label_path):
    h, w = img.shape[:2]
    class_counts = defaultdict(int)

    with open(label_path, 'r') as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue

        cid = int(parts[0])
        color = CLASS_COLORS_BGR.get(cid, (255, 255, 255))
        name = CLASS_NAMES.get(cid, f"class_{cid}")
        class_counts[cid] += 1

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

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, name, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    total = sum(class_counts.values())

    ly = 25
    cv2.putText(img, f"Objects: {total}", (10, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
    cv2.putText(img, f"Objects: {total}", (10, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    ly += 28

    for cid in sorted(class_counts):
        c = CLASS_COLORS_BGR.get(cid, (255, 255, 255))
        n = CLASS_NAMES.get(cid, f"class_{cid}")
        txt = f"{n}: {class_counts[cid]}"
        cv2.rectangle(img, (10, ly - 12), (26, ly + 4), c, -1)
        cv2.putText(img, txt, (32, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, txt, (32, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        ly += 24

    return img, total


def main():
    parser = argparse.ArgumentParser(description="Visualize all labeled images in a YOLO dataset")
    parser.add_argument("--dataset", required=True, help="Path to dataset root")
    parser.add_argument("--split", default="train", help="Split to process (train, val)")
    parser.add_argument("--output", required=True, help="Output folder for annotated images")
    parser.add_argument("--only-labeled", action="store_true",
                        help="Only process images that have non-empty labels")

    args = parser.parse_args()

    img_dir = Path(args.dataset) / args.split / "images"
    lbl_dir = Path(args.dataset) / args.split / "labels"
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not img_dir.exists():
        print(f"Error: {img_dir} does not exist")
        return

    img_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    images = sorted([f for f in img_dir.iterdir() if f.suffix.lower() in img_extensions])

    print(f"Dataset:  {args.dataset}")
    print(f"Split:    {args.split}")
    print(f"Images:   {len(images)}")
    print(f"Output:   {out_dir}")
    print(f"Only labeled: {args.only_labeled}")
    print()

    processed = 0
    skipped = 0
    total_objects = 0

    for i, img_path in enumerate(images):
        label_path = lbl_dir / (img_path.stem + ".txt")
        has_labels = label_path.exists() and label_path.stat().st_size > 0 and \
                     len(label_path.read_text().strip()) > 0

        if args.only_labeled and not has_labels:
            skipped += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  Warning: could not read {img_path.name}")
            skipped += 1
            continue

        if has_labels:
            img, n_objects = draw_bboxes(img, str(label_path))
            total_objects += n_objects
        else:
            n_objects = 0

        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), img)
        processed += 1

        if (i + 1) % 100 == 0 or (i + 1) == len(images):
            print(f"  [{i+1}/{len(images)}] processed: {processed}, skipped: {skipped}")

    print(f"\nDone!")
    print(f"  Processed: {processed}")
    print(f"  Skipped:   {skipped}")
    print(f"  Total objects drawn: {total_objects}")
    print(f"  Output: {out_dir}")


if __name__ == "__main__":
    main()