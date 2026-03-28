import os
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.widgets import Button

OUTPUT_FOLDER = "./labels_year_2016"

LABELS = {
    0: "bulky waste",
    1: "garbage bag",
    2: "cardboard",
    3: "litter",
    4: "other waste",
}

COLORS = {
    0: "red",
    1: "lime",
    2: "blue",
    3: "yellow",
    4: "magenta",
}

def draw_boxes(image_path, label_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    boxes = []
    with open(label_path) as f:
        for line in f.readlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            boxes.append((cls, x1, y1, bw * w, bh * h))
    return img, boxes

pairs = []
for subfolder in sorted(os.listdir(OUTPUT_FOLDER)):
    images_dir = os.path.join(OUTPUT_FOLDER, subfolder, "images")
    annotations_dir = os.path.join(OUTPUT_FOLDER, subfolder, "annotations")
    if not os.path.exists(images_dir) or not os.path.exists(annotations_dir):
        continue
    for fname in sorted(os.listdir(images_dir)):
        if not fname.endswith(".jpg"):
            continue
        image_path = os.path.join(images_dir, fname)
        label_path = os.path.join(annotations_dir, fname.replace(".jpg", ".txt"))
        if os.path.exists(label_path):
            pairs.append((subfolder, image_path, label_path))

print(f"Found {len(pairs)} images.")

idx = [0]

fig, ax = plt.subplots(figsize=(10, 10))
plt.subplots_adjust(bottom=0.1)

def show(i):
    ax.clear()
    subfolder, img_path, lbl_path = pairs[i]
    img, boxes = draw_boxes(img_path, lbl_path)
    ax.imshow(img)
    for cls, x1, y1, bw, bh in boxes:
        color = COLORS.get(cls, "white")
        rect = patches.Rectangle((x1, y1), bw, bh,
                                  linewidth=2, edgecolor=color, facecolor="none")
        ax.add_patch(rect)
        ax.text(x1, y1 - 5, LABELS.get(cls, str(cls)),
                color=color, fontsize=9, fontweight="bold")
    ax.set_title(f"[{i+1}/{len(pairs)}] {subfolder} — {os.path.basename(img_path)}")
    ax.axis("off")
    fig.canvas.draw()

def next_img(event):
    idx[0] = min(idx[0] + 1, len(pairs) - 1)
    show(idx[0])

def prev_img(event):
    idx[0] = max(idx[0] - 1, 0)
    show(idx[0])

ax_prev = plt.axes([0.3, 0.02, 0.15, 0.05])
ax_next = plt.axes([0.55, 0.02, 0.15, 0.05])
btn_prev = Button(ax_prev, "← Prev")
btn_next = Button(ax_next, "Next →")
btn_prev.on_clicked(prev_img)
btn_next.on_clicked(next_img)

show(0)
plt.show()