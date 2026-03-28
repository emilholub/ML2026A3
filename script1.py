import os
from autodistill_grounding_dino import GroundingDINO
from autodistill.detection import CaptionOntology

INPUT_FOLDER = "./UrbanWaste-images-10k-right/year_2016"
OUTPUT_FOLDER = "./labels_year_2016"

base_model = GroundingDINO(
    ontology=CaptionOntology({
        # ── Bulky waste ───────────────────────────────────────────
        "sofa left on street": "bulky waste",
        "mattress left on street": "bulky waste",
        "furniture dumped on street": "bulky waste",
        "large appliance left outside": "bulky waste",
        "discarded bicycle": "bulky waste",
        "old refrigerator on street": "bulky waste",
        "dumped washing machine": "bulky waste",

        # ── Garbage bags ──────────────────────────────────────────
        "black garbage bag": "garbage bag",
        "tied plastic garbage bag": "garbage bag",
        "pile of garbage bags": "garbage bag",
        "white garbage bag": "garbage bag",
        "overfull garbage bag": "garbage bag",

        # ── Cardboard ─────────────────────────────────────────────
        "flattened cardboard box": "cardboard",
        "pile of cardboard": "cardboard",
        "brown cardboard box": "cardboard",
        "stacked cardboard": "cardboard",
        "torn cardboard": "cardboard",

        # ── Litter ────────────────────────────────────────────────
        "scattered trash on ground": "litter",
        "discarded plastic bottle": "litter",
        "discarded food container": "litter",
        "litter on pavement": "litter",
        "broken glass on street": "litter",
        "discarded coffee cup": "litter",
        "plastic bag blowing on street": "litter",

        # ── Other waste ───────────────────────────────────────────
        "pile of dumped waste": "other waste",
        "construction debris": "other waste",
        "discarded electronics": "other waste",
        "waste next to bin": "other waste",
        "overflowing waste bin": "other waste",
    }),
    box_threshold=0.75,
    text_threshold=0.75,
)

# Loop over each subfolder
for subfolder in os.listdir(INPUT_FOLDER):
    subfolder_path = os.path.join(INPUT_FOLDER, subfolder)
    if not os.path.isdir(subfolder_path):
        continue

    output_path = os.path.join(OUTPUT_FOLDER, subfolder)
    print(f"Labeling {subfolder_path} → {output_path}")

    base_model.label(subfolder_path, extension=".jpg", output_folder=output_path)