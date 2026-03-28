import xml.etree.ElementTree as ET
import shutil
import os

# ── Config ────────────────────────────────────────────────────────────────────
IMAGE_ROOT = "./UrbanWaste-images-10k-right"  # folder containing year_2016/
TRAIN_XML = "./annotations_train.xml"
VAL_XML = "./annotations_validation.xml"
TRAIN_OUT = "./contains_waste/contains_waste_train"
VAL_OUT = "./contains_waste/contains_waste_validation"

os.makedirs(TRAIN_OUT, exist_ok=True)
os.makedirs(VAL_OUT, exist_ok=True)

def copy_garbage_images(xml_path, output_folder):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    total = 0
    copied = 0
    skipped = 0

    for image in root.findall("image"):
        total += 1
        tags = [tag.get("label") for tag in image.findall("tag")]

        if "contains_garbage" not in tags:
            continue

        rel_path = image.get("name")  # e.g. year_2016/TMX.../filename.jpg
        src = os.path.join(IMAGE_ROOT, rel_path)
        dst = os.path.join(output_folder, os.path.basename(rel_path))

        if not os.path.exists(src):
            print(f"  WARNING: not found — {src}")
            skipped += 1
            continue

        shutil.copy2(src, dst)
        copied += 1

    print(f"  {copied} copied, {skipped} not found, {total - copied - skipped} empty (skipped)")
    return copied

print("Processing train...")
train_count = copy_garbage_images(TRAIN_XML, TRAIN_OUT)

print("Processing validation...")
val_count = copy_garbage_images(VAL_XML, VAL_OUT)

print(f"\nDone. {train_count} train images, {val_count} val images.")