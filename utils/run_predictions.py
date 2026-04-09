"""
Run YOLO model on test images and save top N predictions ranked by confidence.

Usage:
    python run_predictions.py --weights best.pt --images ./test_images --output ./test_results
    python run_predictions.py --weights best.pt --images ./test_images --output ./test_results --top 50 --conf 0.2
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO


CLASS_COLORS_BGR = {
    0: (255, 100, 50),
    1: (50, 200, 50),
    2: (50, 50, 255),
    3: (200, 200, 50),
    4: (200, 50, 200),
}

# Per-class confidence thresholds
# Adjust these based on your model's behavior
CLASS_CONF = {
    0: 0.35,   # bulky waste
    1: 0.30,   # cardboard
    2: 0.15,   # litter — low conf but usually correct
    3: 0.30,   # other
    4: 0.40,   # trash bag — needs higher conf
}
DEFAULT_CONF = 0.25


def filter_boxes(result, class_conf):
    """Filter detections by per-class confidence. Returns masks of which boxes to keep."""
    if len(result.boxes) == 0:
        return []
    keep = []
    for cls_id, conf in zip(result.boxes.cls, result.boxes.conf):
        threshold = class_conf.get(int(cls_id), DEFAULT_CONF)
        keep.append(float(conf) >= threshold)
    return keep


def main():
    parser = argparse.ArgumentParser(description="Run YOLO predictions on test images")
    parser.add_argument("--weights", required=True, help="Path to best.pt weights file")
    parser.add_argument("--images", required=True, help="Folder with test images")
    parser.add_argument("--output", default="./test_results", help="Output folder")
    parser.add_argument("--top", type=int, default=100, help="Save top N images by confidence")
    parser.add_argument("--conf", type=float, default=0.15, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--device", default="cpu", help="Device: cpu or 0 for GPU")
    parser.add_argument("--show", type=int, default=5, help="Display top N in window (0 to disable)")
    args = parser.parse_args()

    model = YOLO(args.weights)
    print(f"Model loaded: {args.weights}")
    print(f"Test images:  {args.images}")
    print(f"Device:       {args.device}")
    print(f"\nPer-class confidence thresholds:")
    for cid, thr in sorted(CLASS_CONF.items()):
        name = model.names.get(cid, f"class_{cid}")
        print(f"  {name:15s} {thr}")
    print()

    # Run with lowest threshold to catch everything, filter per-class after
    min_conf = min(CLASS_CONF.values()) * 0.8  # slightly below lowest to be safe
    results = model.predict(
        source=args.images,
        conf=min_conf,
        imgsz=args.imgsz,
        save=False,
        device=args.device,
    )

    scored = []
    for r in results:
        keep = filter_boxes(r, CLASS_CONF)
        if any(keep):
            kept_confs = [float(c) for c, k in zip(r.boxes.conf, keep) if k]
            best_conf = max(kept_confs)
            n_objects = sum(keep)
        else:
            best_conf = 0.0
            n_objects = 0
        scored.append({
            "result": r,
            "keep": keep,
            "best_conf": best_conf,
            "n_objects": n_objects,
            "path": r.path,
        })

    scored.sort(key=lambda x: x["best_conf"], reverse=True)
    top = scored[:args.top]

    total_with_detections = sum(1 for s in scored if s["n_objects"] > 0)
    print(f"Total images:          {len(scored)}")
    print(f"Images with detections: {total_with_detections}")
    print(f"Saving top {len(top)} by confidence")
    print()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, entry in enumerate(top):
        r = entry["result"]
        img = r.orig_img.copy()
        keep = entry["keep"]

        for j, (box, cls_id, conf) in enumerate(zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf)):
            if not keep or not keep[j]:
                continue
            x1, y1, x2, y2 = map(int, box)
            cls_id = int(cls_id)
            conf = float(conf)
            name = r.names[cls_id]
            color = CLASS_COLORS_BGR.get(cls_id, (255, 255, 255))

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(img, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        summary = f"#{i+1} | {entry['n_objects']} objects | best conf: {entry['best_conf']:.2f}"
        cv2.putText(img, summary, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img, summary, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        filename = Path(entry["path"]).stem
        out_path = out_dir / f"{i+1:03d}_{filename}.jpg"
        cv2.imwrite(str(out_path), img)

        if (i + 1) % 25 == 0:
            print(f"  Saved {i+1}/{len(top)}")

    print(f"\nSaved {len(top)} annotated images to: {out_dir}")

    # Print top 10 summary
    print(f"\n{'='*60}")
    print(f"  TOP 10 PREDICTIONS")
    print(f"{'='*60}")
    for i, entry in enumerate(top[:10]):
        name = Path(entry["path"]).name
        print(f"  #{i+1:2d}  {entry['n_objects']:2d} objects  conf {entry['best_conf']:.2f}  {name}")

    # Show top N in window if requested
    if args.show > 0:
        print(f"\nDisplaying top {min(args.show, len(top))} — press any key for next, 'q' to quit")
        for i, entry in enumerate(top[:args.show]):
            filename = Path(entry["path"]).stem
            img = cv2.imread(str(out_dir / f"{i+1:03d}_{filename}.jpg"))
            cv2.imshow(f"#{i+1} - {Path(entry['path']).name}", img)
            key = cv2.waitKey(0) & 0xFF
            cv2.destroyAllWindows()
            if key == ord('q'):
                break


if __name__ == "__main__":
    main()

#python run_predictions.py --weights "C:\Users\morit\Documents\Desktop\best.pt" --images "C:\Users\morit\Documents\Desktop\TrashDetective-test" --output ./test_results