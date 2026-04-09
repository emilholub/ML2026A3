import hashlib
from pathlib import Path
from PIL import Image
import imagehash
from collections import defaultdict
from tqdm import tqdm


root = Path("../UrbanWaste-images-10k-right")
all_images = list(root.rglob("*.*"))

THRESHOLD = 6  # hamming distance — lower = stricter, Roboflow likely uses ~5-10

hashes = []
for img_path in tqdm(all_images, desc="Hashing images"):
    try:
        h = imagehash.phash(Image.open(img_path))
        hashes.append((img_path, h))
    except:
        pass

print(f"\nComparing {len(hashes)} images (this may take a moment)...")

duplicates = []
for i in tqdm(range(len(hashes)), desc="Finding near-duplicates"):
    for j in range(i + 1, len(hashes)):
        dist = hashes[i][1] - hashes[j][1]
        if dist <= THRESHOLD:
            duplicates.append((hashes[i][0], hashes[j][0], dist))

print(f"\nNear-duplicates found: {len(duplicates)}")
for a, b, dist in duplicates:
    print(f"  distance={dist}  {a}  <->  {b}")