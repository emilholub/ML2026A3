import xml.etree.ElementTree as ET
import shutil
import os
from collections import defaultdict

# ── Config ────────────────────────────────────────────────────────────────────
XML_PATH = "./annotations_train_final.xml"
IMAGE_SRC = "./contains_waste/contains_waste_train"
OUTPUT_DIR = "./dataset/train"

LABELS = ["litter", "bulky waste", "garbage bag", "cardboard", "other garbage"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}

os.makedirs(os.path.join(OUTPUT_DIR, "images"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "labels"), exist_ok=True)

tree = ET.parse(XML_PATH)
root = tree.getroot()

class_counts = defaultdict(int)
images_with_boxes = 0
images_skipped = 0

for image in root.findall("image"):
    fname = os.path.basename(image.get("name"))
    w = float(image.get("width"))
    h = float(image.get("height"))

    boxes = image.findall("box")
    if not boxes:
        continue

    src = os.path.join(IMAGE_SRC, fname)
    if not os.path.exists(src):
        print(f"WARNING: image not found — {fname}")
        images_skipped += 1
        continue

    # Write YOLO label file
    label_lines = []
    for box in boxes:
        label = box.get("label")
        if label not in LABEL_TO_ID:
            print(f"WARNING: unknown label '{label}' in {fname}")
            continue

        xtl = float(box.get("xtl"))
        ytl = float(box.get("ytl"))
        xbr = float(box.get("xbr"))
        ybr = float(box.get("ybr"))

        cx = ((xtl + xbr) / 2) / w
        cy = ((ytl + ybr) / 2) / h
        bw = (xbr - xtl) / w
        bh = (ybr - ytl) / h

        cls_id = LABEL_TO_ID[label]
        label_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        class_counts[label] += 1

    if not label_lines:
        continue

    # Copy image
    shutil.copy2(src, os.path.join(OUTPUT_DIR, "images", fname))

    # Write label file
    label_fname = os.path.splitext(fname)[0] + ".txt"
    with open(os.path.join(OUTPUT_DIR, "labels", label_fname), "w") as f:
        f.write("\n".join(label_lines))

    images_with_boxes += 1

# ── Write data.yaml ───────────────────────────────────────────────────────────
with open("./dataset/data.yaml", "w") as f:
    f.write(f"train: train/images\n")
    f.write(f"val: val/images\n\n")
    f.write(f"nc: {len(LABELS)}\n")
    f.write(f"names: {LABELS}\n")

# ── Summary ───────────────────────────────────────────────────────────────────
print(f"\n── Results ──────────────────────────────")
print(f"Images processed:  {images_with_boxes}")
print(f"Images skipped:    {images_skipped}")
print(f"\n── Class counts ─────────────────────────")
total = 0
for label in LABELS:
    count = class_counts[label]
    total += count
    print(f"  {label:<20} {count:>5}")
print(f"  {'TOTAL':<20} {total:>5}")
print(f"\nOutput → {OUTPUT_DIR}")