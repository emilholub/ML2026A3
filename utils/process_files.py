import shutil
from pathlib import Path


def flatten_image_folder(source_folder, destination_folder):
    # Set up paths
    src_path = Path(source_folder)
    dest_path = Path(destination_folder)

    # Create the destination folder if it doesn't exist
    dest_path.mkdir(parents=True, exist_ok=True)

    # Common image extensions to look for
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.tiff'}

    # Recursively find all files in the source folder
    for file_path in src_path.rglob('*'):
        # Check if it's a file and if it has an image extension
        if file_path.is_file() and file_path.suffix.lower() in image_extensions:

            # Prepare the new path in the destination folder
            new_file_path = dest_path / file_path.name

            # Handle duplicate names to prevent overwriting
            counter = 1
            while new_file_path.exists():
                new_file_path = dest_path / f"{file_path.stem}_{counter}{file_path.suffix}"
                counter += 1

            # Copy the file (copy2 preserves metadata like creation dates)
            shutil.copy2(file_path, new_file_path)
            print(f"Copied: {file_path.name} -> {new_file_path.name}")

    print("\nDone! All images have been copied.")


# --- How to use it ---
# Replace these strings with your actual folder paths
SOURCE_DIR = r"C:\Users\morit\Documents\Desktop\GEO5017-Project-UrbanWaste\UrbanWaste-images-10k-right\year_2023"
DEST_DIR = r"C:\Users\morit\Documents\Desktop\TrashDetective-test"

flatten_image_folder(SOURCE_DIR, DEST_DIR)