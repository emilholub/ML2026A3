import os
import csv
import random
from dataclasses import dataclass
from typing import Any, List, Dict, Optional, Union, Tuple

import cv2
import torch
import requests
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from transformers import AutoModelForMaskGeneration, AutoProcessor, pipeline

# ─── Data Classes ───────────────────────────────────────────────────────────────

@dataclass
class BoundingBox:
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def xyxy(self) -> List[float]:
        return [self.xmin, self.ymin, self.xmax, self.ymax]

@dataclass
class DetectionResult:
    score: float
    label: str
    box: BoundingBox
    mask: Optional[np.array] = None

    @classmethod
    def from_dict(cls, detection_dict: Dict) -> 'DetectionResult':
        return cls(score=detection_dict['score'],
                   label=detection_dict['label'],
                   box=BoundingBox(xmin=detection_dict['box']['xmin'],
                                   ymin=detection_dict['box']['ymin'],
                                   xmax=detection_dict['box']['xmax'],
                                   ymax=detection_dict['box']['ymax']))

# ─── Detection Function ──────────────────────────────────────────────────────────

def detect(
    image: Image.Image,
    labels: List[str],
    threshold: float = 0.3,
    detector_id: Optional[str] = None
) -> List[DetectionResult]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector_id = detector_id if detector_id is not None else "IDEA-Research/grounding-dino-tiny"
    object_detector = pipeline(model=detector_id, task="zero-shot-object-detection", device=device)

    labels = [label if label.endswith(".") else label + "." for label in labels]
    results = object_detector(image, candidate_labels=labels, threshold=threshold)
    results = [DetectionResult.from_dict(result) for result in results]

    return results

# ─── Settings ───────────────────────────────────────────────────────────────────

labels = ["garbage bag.", "litter.", "trash.", "waste.", "garbage."]
threshold = 0.3
detector_id = "IDEA-Research/grounding-dino-tiny"
base_path = r"C:\Users\mzoln\OneDrive\Pulpit\ML2026A3\UrbanWaste-images-10k-right"

splits = {
    "year_2016": "train", "year_2017": "train",
    "year_2018": "train", "year_2019": "train",
    "year_2020": "validation", "year_2021": "validation",
    "year_2022": "test",  "year_2023": "test"
}

# ─── Run on All Images ───────────────────────────────────────────────────────────

results = []

for year_folder, split in splits.items():
    year_path = os.path.join(base_path, year_folder)
    if not os.path.exists(year_path):
        continue

    for root, dirs, files in os.walk(year_path):
        for filename in files:
            if not filename.endswith(".jpg"):
                continue

            image_path = os.path.join(root, filename)

            try:
                image = Image.open(image_path).convert("RGB")
                detections = detect(image, labels, threshold, detector_id)

                has_waste = len(detections) > 0
                max_score = max([d.score for d in detections], default=0.0)

                results.append({
                    "filename": image_path,
                    "split": split,
                    "year": year_folder,
                    "has_waste": has_waste,
                    "confidence": round(max_score, 3)
                })

                print(f"Done: {filename} | waste: {has_waste} | score: {max_score:.2f}")

            except Exception as e:
                print(f"Error on {filename}: {e}")

# ─── Save Results ────────────────────────────────────────────────────────────────

with open("waste_labels.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["filename", "split", "year", "has_waste", "confidence"])
    writer.writeheader()
    writer.writerows(results)

print("Done! Labels saved to waste_labels.csv")