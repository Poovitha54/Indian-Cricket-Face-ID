"""Dataset inspection and validation script for Indian Cricket Team Face ID.

Checks all 10 player folders inside dataset/ without modifying or deleting
any files, and reports:
- Image counts per player
- Valid vs. corrupted/unreadable images
- Unsupported file extensions
- Empty folders and training readiness recommendations
"""

from pathlib import Path
from typing import Dict, List

from PIL import Image, UnidentifiedImageError

from face_utils import FaceFeatureExtractor

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

EXPECTED_PLAYERS: List[str] = [
    "Virat_Kohli",
    "Rohit_Sharma",
    "Jasprit_Bumrah",
    "Hardik_Pandya",
    "Ravindra_Jadeja",
    "Rishabh_Pant",
    "KL_Rahul",
    "Shubman_Gill",
    "Mohammed_Siraj",
    "Suryakumar_Yadav",
]

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_TRAINING_IMAGES = 2
RECOMMENDED_IMAGES = 15


def validate_image_file(img_path: Path) -> None:
    """Verify an image file is readable and non-corrupted without modifying it."""
    # Check OpenCV decoding (same reader used during training)
    image_rgb = FaceFeatureExtractor.load_image_rgb(img_path)
    if image_rgb.ndim != 3 or image_rgb.shape[0] == 0 or image_rgb.shape[1] == 0:
        raise ValueError("Image has invalid dimensions.")

    # Extra structural check with Pillow to catch truncated files
    try:
        with Image.open(img_path) as pil_img:
            pil_img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Corrupted or truncated image ({exc})") from exc


def inspect_dataset() -> None:
    """Inspect all 10 player folders in dataset/ and display a summary report."""
    print(f"Inspecting dataset directory: {DATASET_DIR}\n")

    if not DATASET_DIR.is_dir():
        print(f"[ERROR] Dataset folder not found at: {DATASET_DIR}")
        raise SystemExit(1)

    existing_dirs = sorted([p.name for p in DATASET_DIR.iterdir() if p.is_dir()])
    missing_folders = [p for p in EXPECTED_PLAYERS if p not in existing_dirs]
    extra_folders = [p for p in existing_dirs if p not in EXPECTED_PLAYERS]

    if missing_folders:
        print("[WARNING] Missing expected player folders:", ", ".join(missing_folders))
    if extra_folders:
        print("[NOTE] Extra folders found in dataset/:", ", ".join(extra_folders))

    rows: List[Dict[str, object]] = []
    corrupted_details: List[str] = []
    unsupported_details: List[str] = []

    for player in EXPECTED_PLAYERS:
        player_dir = DATASET_DIR / player
        if not player_dir.is_dir():
            rows.append(
                {
                    "player": player,
                    "total_files": 0,
                    "valid": 0,
                    "corrupted": 0,
                    "unsupported": 0,
                    "status": "Folder Missing",
                }
            )
            continue

        all_files = sorted([p for p in player_dir.iterdir() if p.is_file()])
        valid_count = 0
        corrupted_count = 0
        unsupported_count = 0

        for file_path in all_files:
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                unsupported_count += 1
                unsupported_details.append(f"{player}/{file_path.name}")
                continue

            try:
                validate_image_file(file_path)
                valid_count += 1
            except (FileNotFoundError, ValueError) as exc:
                corrupted_count += 1
                corrupted_details.append(f"{player}/{file_path.name} -> {exc}")

        if len(all_files) == 0:
            status = "Empty (0 images)"
        elif valid_count == 0:
            status = "No Valid Images"
        elif valid_count < MIN_TRAINING_IMAGES:
            status = f"Too Few (<{MIN_TRAINING_IMAGES})"
        elif valid_count < RECOMMENDED_IMAGES:
            status = f"Low (<{RECOMMENDED_IMAGES} rec.)"
        else:
            status = "Ready"

        rows.append(
            {
                "player": player,
                "total_files": len(all_files),
                "valid": valid_count,
                "corrupted": corrupted_count,
                "unsupported": unsupported_count,
                "status": status,
            }
        )

    # Print formatted summary table
    header = (
        f"{'Player Folder':<20} | {'Files':>5} | {'Valid':>5} | "
        f"{'Corrupt':>7} | {'Other':>5} | {'Status'}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['player']:<20} | {row['total_files']:>5} | {row['valid']:>5} | "
            f"{row['corrupted']:>7} | {row['unsupported']:>5} | {row['status']}"
        )

    total_files = sum(int(r["total_files"]) for r in rows)
    total_valid = sum(int(r["valid"]) for r in rows)
    total_corrupted = sum(int(r["corrupted"]) for r in rows)
    total_unsupported = sum(int(r["unsupported"]) for r in rows)

    print("-" * len(header))
    print(
        f"{'TOTAL':<20} | {total_files:>5} | {total_valid:>5} | "
        f"{total_corrupted:>7} | {total_unsupported:>5} |"
    )

    if corrupted_details:
        print("\nCorrupted / Unreadable Images Found:")
        for item in corrupted_details:
            print(f"  - {item}")

    if unsupported_details:
        print("\nUnsupported File Formats Found (ignored by training):")
        for item in unsupported_details:
            print(f"  - {item}")

    empty_players = [str(r["player"]) for r in rows if int(r["valid"]) == 0]
    under_min = [
        str(r["player"])
        for r in rows
        if 0 < int(r["valid"]) < MIN_TRAINING_IMAGES
    ]
    below_rec = [
        str(r["player"])
        for r in rows
        if MIN_TRAINING_IMAGES <= int(r["valid"]) < RECOMMENDED_IMAGES
    ]

    print("\n=== Training Readiness Summary ===")
    if empty_players or under_min:
        print("Training Ready: NO")
        if empty_players:
            print(f"- Empty / 0 valid images: {', '.join(empty_players)}")
        if under_min:
            print(
                f"- Below minimum ({MIN_TRAINING_IMAGES} valid images needed): "
                f"{', '.join(under_min)}"
            )
    else:
        print("Training Ready: YES (minimum requirement met for all 10 players)")

    if below_rec:
        print(
            f"- Recommended to add more photos (aim for {RECOMMENDED_IMAGES}+ per player): "
            f"{', '.join(below_rec)}"
        )


if __name__ == "__main__":
    inspect_dataset()
