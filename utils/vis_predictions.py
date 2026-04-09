import cv2
import matplotlib.pyplot as plt
import os
import glob

# ==========================================
# --- CONFIGURATION: CLASSES & COLORS ---
# ==========================================

CLASS_NAMES = {
    0: 'bulky waste',
    1: 'cardboard',
    2: 'litter',
    3: 'other',
    4: 'trash bag'
}

CLASS_COLORS = {
    0: (255, 0, 0),  # Blue
    1: (0, 255, 0),  # Green
    2: (0, 0, 255),  # Red
    3: (255, 255, 0),  # Cyan
    4: (255, 0, 255),  # Magenta
}
DEFAULT_COLOR = (255, 255, 255)


def visualize_yolo_labels(image_path, label_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image at:\n{image_path}")
        return

    img_height, img_width, _ = img.shape

    if not os.path.exists(label_path):
        print(f"Error: Label file not found at:\n{label_path}")
        return

    with open(label_path, 'r') as f:
        lines = f.readlines()

    # --- NEW: Dictionaries to track counts ---
    class_counts = {}
    total_objects = 0

    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue

        class_id = int(parts[0])

        # Increment the count for this specific class
        class_counts[class_id] = class_counts.get(class_id, 0) + 1
        total_objects += 1

        color = CLASS_COLORS.get(class_id, DEFAULT_COLOR)
        class_name = CLASS_NAMES.get(class_id, f"Unknown ID {class_id}")

        # Handle Bounding Boxes
        if len(parts) == 5:
            _, x_center, y_center, width, height = map(float, parts)
            x_min = int((x_center - width / 2) * img_width)
            y_min = int((y_center - height / 2) * img_height)
            x_max = int((x_center + width / 2) * img_width)
            y_max = int((y_center + height / 2) * img_height)

        # Handle Polygons
        elif len(parts) > 5:
            coords = list(map(float, parts[1:]))
            x_coords = coords[0::2]
            y_coords = coords[1::2]
            x_min = int(min(x_coords) * img_width)
            x_max = int(max(x_coords) * img_width)
            y_min = int(min(y_coords) * img_height)
            y_max = int(max(y_coords) * img_height)
        else:
            continue

            # Draw thinner rectangle and text
        cv2.rectangle(img, (x_min, y_min), (x_max, y_max), color, 1)
        cv2.putText(img, class_name, (x_min, y_min - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # --- 5. Draw the Legend with Counts ---
    legend_x = 15
    legend_y = 30

    # Draw Total Objects counter at the top of the legend
    total_text = f"Total Objects: {total_objects}"
    cv2.putText(img, total_text, (legend_x, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
    cv2.putText(img, total_text, (legend_x, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    legend_y += 35  # Move down a bit more for the start of the list

    for c_id in sorted(class_counts.keys()):
        c_color = CLASS_COLORS.get(c_id, DEFAULT_COLOR)
        c_name = CLASS_NAMES.get(c_id, f"Unknown ({c_id})")
        count = class_counts[c_id]

        # Draw color swatch
        cv2.rectangle(img, (legend_x, legend_y - 15), (legend_x + 20, legend_y + 5), c_color, -1)
        cv2.rectangle(img, (legend_x, legend_y - 15), (legend_x + 20, legend_y + 5), (0, 0, 0), 1)

        # Draw text next to swatch (Name: Count)
        label_text = f"{c_name}: {count}"
        cv2.putText(img, label_text, (legend_x + 30, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img, label_text, (legend_x + 30, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        legend_y += 30

        # 6. Display
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(10, 10))
    plt.imshow(img_rgb)
    plt.axis('off')
    plt.show()


# ==========================================
# --- FILE PATHS & AUTO-SEARCH LOGIC ---
# ==========================================

LABEL_DIR = r"C:\Users\morit\Documents\Desktop\TrashDetective.yolov8\train\labels"
IMAGE_DIR = r"C:\Users\morit\Documents\Desktop\TrashDetective.yolov8\train\images"

LABEL_FILENAME = "pano_0000_001829_heading208-53_pitch-0-13_right90_square_fov90-0_640x640_jpg.rf.4tVlj4ajmHtle0RKyyif.txt"
LABEL_FILE = os.path.join(LABEL_DIR, LABEL_FILENAME)

base_name = LABEL_FILENAME.split('.rf.')[0].replace('_jpg', '')
search_pattern = os.path.join(IMAGE_DIR, f"{base_name}*.jpg")
matching_images = glob.glob(search_pattern)

if not matching_images:
    print(f"Error: Could not find a matching image for {base_name}")
else:
    IMAGE_FILE = matching_images[0]
    print(f"Successfully found image: {os.path.basename(IMAGE_FILE)}")

    visualize_yolo_labels(IMAGE_FILE, LABEL_FILE)