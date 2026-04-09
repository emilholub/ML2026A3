"""
Merge colleague's labels into your dataset for images you missed.

Takes the comparison Excel report and overwrites your empty label files
with remapped versions of their labels.

Usage:
    # Dry run first (shows what would change, doesn't write anything)
    python merge_labels.py \
        --mine ./TrashDetective.yolov8 \
        --theirs ./ColleagueDataset \
        --xlsx comparison_report.xlsx \
        --dry-run

    # Actually merge
    python merge_labels.py \
        --mine ./TrashDetective.yolov8 \
        --theirs ./ColleagueDataset \
        --xlsx comparison_report.xlsx

    # Merge only specific categories
    python merge_labels.py \
        --mine ./TrashDetective.yolov8 \
        --theirs ./ColleagueDataset \
        --xlsx comparison_report.xlsx \
        --categories only_they_found_trash
"""

import argparse
import os
import re
import shutil
from pathlib import Path
from datetime import datetime

try:
    import openpyxl
except ImportError:
    openpyxl = None


# ──────────────────────────────────────────────────────────────────
#  CLASS REMAPPING: their class IDs → your class IDs
# ──────────────────────────────────────────────────────────────────

THEIR_TO_MINE = {
    0: 2,  # litter → litter
    1: 0,  # bulky waste → bulky waste
    2: 4,  # garbage bag → trash bag
    3: 1,  # cardboard → cardboard
    4: 3,  # other garbage → other
}


# ──────────────────────────────────────────────────────────────────
#  FILENAME NORMALIZATION (same as compare_datasets.py)
# ──────────────────────────────────────────────────────────────────

def normalize_stem(stem):
    stem = re.sub(r'_(jpg|jpeg|png|bmp|tif|tiff|webp)\.rf\.[A-Za-z0-9]+$', '', stem)
    stem = stem.replace('-', '.')
    return stem


def build_label_index(base_path, splits):
    """
    Build lookup: normalized_stem → actual label file path.
    Searches across all splits.
    """
    index = {}  # norm_stem → full path to .txt
    for split in splits:
        lbl_dir = Path(base_path) / split / "labels"
        if not lbl_dir.exists():
            continue
        for f in lbl_dir.iterdir():
            if f.suffix.lower() == '.txt':
                norm = normalize_stem(f.stem)
                if norm not in index:
                    index[norm] = str(f)
    return index


def has_objects(label_path):
    if not label_path or not os.path.exists(label_path):
        return False
    return len(open(label_path).read().strip()) > 0


# ──────────────────────────────────────────────────────────────────
#  REMAP LABEL FILE CONTENT
# ──────────────────────────────────────────────────────────────────

def remap_label_content(their_label_path, class_remap):
    """
    Read their label file, remap class IDs, return new content as string.
    Preserves bounding box / polygon coordinates exactly.
    """
    lines = []
    with open(their_label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            old_id = int(parts[0])
            new_id = class_remap.get(old_id, old_id)
            parts[0] = str(new_id)
            lines.append(' '.join(parts))
    return '\n'.join(lines) + '\n' if lines else ''


# ──────────────────────────────────────────────────────────────────
#  FIND MERGE CANDIDATES (from Excel or direct scan)
# ──────────────────────────────────────────────────────────────────

def get_candidates_from_xlsx(xlsx_path, categories_to_merge):
    """Read the Excel report and extract normalized stems for given categories."""
    if openpyxl is None:
        raise ImportError("openpyxl is required. Install with: pip install openpyxl")

    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    candidates = set()

    # Check "All Data" sheet
    if "All Data" in wb.sheetnames:
        ws = wb["All Data"]
        rows = list(ws.iter_rows(values_only=True))
        if rows:
            header = rows[0]
            image_col = None
            status_col = None
            for i, h in enumerate(header):
                if h and "image" in str(h).lower():
                    image_col = i
                if h and "status" in str(h).lower():
                    status_col = i

            if image_col is not None and status_col is not None:
                for row in rows[1:]:
                    status = str(row[status_col]) if row[status_col] else ""
                    stem = str(row[image_col]) if row[image_col] else ""
                    if status in categories_to_merge and stem:
                        candidates.add(stem)

    wb.close()
    return candidates


def get_candidates_from_scan(my_labels, their_labels, categories_to_merge):
    """Direct scan: find images where they have labels and mine are empty."""
    candidates = set()
    my_norms = set(my_labels.keys())
    their_norms = set(their_labels.keys())

    for norm in my_norms & their_norms:
        my_path = my_labels[norm]
        their_path = their_labels[norm]
        my_has = has_objects(my_path)
        their_has = has_objects(their_path)

        if "only_they_found_trash" in categories_to_merge:
            if not my_has and their_has:
                candidates.add(norm)

    return candidates


# ──────────────────────────────────────────────────────────────────
#  MERGE
# ──────────────────────────────────────────────────────────────────

def merge_labels(mine_path, theirs_path, splits, candidates, class_remap,
                 dry_run=False, backup=True):
    """
    For each candidate:
      1. Find the matching label file in YOUR dataset (could be in train/ or val/)
      2. Verify it's empty (safety check)
      3. Read their label file, remap class IDs
      4. Overwrite your empty file with the remapped content
    """
    my_label_index = build_label_index(mine_path, splits)
    their_label_index = build_label_index(theirs_path, splits)

    stats = {
        "merged": 0,
        "skipped_not_empty": 0,
        "skipped_no_match_mine": 0,
        "skipped_no_match_theirs": 0,
        "skipped_their_empty": 0,
        "errors": 0,
    }

    backup_dir = None
    if backup and not dry_run:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = Path(mine_path) / f"_backup_labels_{timestamp}"
        backup_dir.mkdir(exist_ok=True)

    merged_details = []

    for norm_stem in sorted(candidates):
        my_label_path = my_label_index.get(norm_stem)
        their_label_path = their_label_index.get(norm_stem)

        # Can't find my label file
        if not my_label_path:
            stats["skipped_no_match_mine"] += 1
            continue

        # Can't find their label file
        if not their_label_path:
            stats["skipped_no_match_theirs"] += 1
            continue

        # Their label is empty too
        if not has_objects(their_label_path):
            stats["skipped_their_empty"] += 1
            continue

        # Safety: skip if my label already has content
        if has_objects(my_label_path):
            stats["skipped_not_empty"] += 1
            continue

        # Remap their labels
        try:
            new_content = remap_label_content(their_label_path, class_remap)
        except Exception as e:
            print(f"  ERROR reading {their_label_path}: {e}")
            stats["errors"] += 1
            continue

        if not new_content.strip():
            stats["skipped_their_empty"] += 1
            continue

        # Count objects in new content
        n_objects = len([l for l in new_content.strip().splitlines() if l.strip()])

        detail = {
            "norm": norm_stem,
            "my_file": my_label_path,
            "their_file": their_label_path,
            "objects": n_objects,
        }

        if dry_run:
            print(f"  [DRY RUN] Would overwrite: {my_label_path}")
            print(f"            Source: {their_label_path}")
            print(f"            Objects: {n_objects}")
            print()
        else:
            # Backup original
            if backup_dir:
                rel = os.path.relpath(my_label_path, mine_path)
                backup_file = backup_dir / rel
                backup_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(my_label_path, backup_file)

            # Write remapped content
            with open(my_label_path, 'w') as f:
                f.write(new_content)

        merged_details.append(detail)
        stats["merged"] += 1

    return stats, merged_details, backup_dir


# ──────────────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Merge colleague's labels into your dataset for missed images")
    parser.add_argument("--mine", required=True,
                        help="Path to your dataset (TrashDetective.yolov8)")
    parser.add_argument("--theirs", required=True,
                        help="Path to colleague's dataset")
    parser.add_argument("--xlsx", default=None,
                        help="Excel report from compare_datasets.py (optional, "
                             "will scan directly if not provided)")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--categories", nargs="+",
                        default=["only_they_found_trash"],
                        help="Which categories to merge (default: only_they_found_trash)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be changed without writing")
    parser.add_argument("--no-backup", action="store_true",
                        help="Skip creating backup of original labels")

    args = parser.parse_args()

    print("=" * 60)
    print("  LABEL MERGE TOOL")
    print("=" * 60)
    print(f"  Your dataset:  {args.mine}")
    print(f"  Their dataset: {args.theirs}")
    print(f"  Categories:    {args.categories}")
    print(f"  Dry run:       {args.dry_run}")
    print(f"  Backup:        {not args.no_backup}")
    print()

    # Print class remapping
    print("  Class remapping (theirs → yours):")
    for their_id, my_id in sorted(THEIR_TO_MINE.items()):
        print(f"    {their_id} → {my_id}")
    print()

    # Find candidates
    if args.xlsx:
        print(f"Reading candidates from: {args.xlsx}")
        candidates = get_candidates_from_xlsx(args.xlsx, set(args.categories))
        print(f"  Found {len(candidates)} candidates in Excel report")
    else:
        print("No Excel file provided, scanning datasets directly...")
        my_labels = build_label_index(args.mine, args.splits)
        their_labels = build_label_index(args.theirs, args.splits)
        print(f"  My labels:    {len(my_labels)}")
        print(f"  Their labels: {len(their_labels)}")
        candidates = get_candidates_from_scan(my_labels, their_labels,
                                               set(args.categories))
        print(f"  Found {len(candidates)} candidates")

    if not candidates:
        print("\nNo candidates found. Nothing to merge.")
        return

    # Merge
    print(f"\n{'─' * 60}")
    if args.dry_run:
        print("  DRY RUN — no files will be modified")
    else:
        print("  MERGING LABELS")
    print(f"{'─' * 60}\n")

    stats, details, backup_dir = merge_labels(
        mine_path=args.mine,
        theirs_path=args.theirs,
        splits=args.splits,
        candidates=candidates,
        class_remap=THEIR_TO_MINE,
        dry_run=args.dry_run,
        backup=not args.no_backup,
    )

    # Report
    print(f"\n{'=' * 60}")
    print(f"  RESULTS")
    print(f"{'=' * 60}")
    print(f"  Merged:                    {stats['merged']}")
    print(f"  Skipped (yours not empty): {stats['skipped_not_empty']}")
    print(f"  Skipped (not in yours):    {stats['skipped_no_match_mine']}")
    print(f"  Skipped (not in theirs):   {stats['skipped_no_match_theirs']}")
    print(f"  Skipped (theirs empty):    {stats['skipped_their_empty']}")
    print(f"  Errors:                    {stats['errors']}")

    if backup_dir and not args.dry_run:
        print(f"\n  Backup of original (empty) labels saved to:")
        print(f"    {backup_dir}")
        print(f"  To undo: copy backup labels back over the merged ones.")

    if details:
        total_objects = sum(d["objects"] for d in details)
        print(f"\n  Total new annotations added: {total_objects}")
        print(f"  Average objects per image:   {total_objects / len(details):.1f}")


if __name__ == "__main__":
    main()