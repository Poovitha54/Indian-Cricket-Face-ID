"""Dataset discovery, image handling, and verified player data helpers.

Handles:
1. Recursive discovery of all player folders under raw_dataset/archive (2)/indian cricketer/
   with deduplication and clean display name normalization.
2. Safe image loading and thumbnail generation with graceful fallback for missing
   or corrupted files.
3. Loading verified player profiles and career statistics from data/players_verified.json
   without inventing or fabricating missing records.
4. Optional on-demand Wikipedia REST API summary lookup with source attribution.
"""

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

from PIL import Image, ImageOps, UnidentifiedImageError
import requests

BASE_DIR = Path(__file__).resolve().parent
RAW_DATASET_DIR = BASE_DIR / "raw_dataset" / "archive (2)" / "indian cricketer"
TRAINED_DATASET_DIR = BASE_DIR / "dataset"
VERIFIED_DATA_PATH = BASE_DIR / "data" / "players_verified.json"

RAW_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif", ".gif"}

AI_SUPPORTED_PLAYERS: Dict[str, str] = {
    "Virat Kohli": "Virat_Kohli",
    "Rohit Sharma": "Rohit_Sharma",
    "Jasprit Bumrah": "Jasprit_Bumrah",
    "Hardik Pandya": "Hardik_Pandya",
    "Ravindra Jadeja": "Ravindra_Jadeja",
    "Rishabh Pant": "Rishabh_Pant",
    "KL Rahul": "KL_Rahul",
    "Shubman Gill": "Shubman_Gill",
    "Mohammed Siraj": "Mohammed_Siraj",
    "Suryakumar Yadav": "Suryakumar_Yadav",
}
# AI_SUPPORTED_PLAYERS maps the 10 curated players to their dataset/ subfolders.
# It is kept for trained-image gallery lookups on those 10 players.
# The active set of AI-supported players for classification is derived at runtime
# from the loaded model's label_encoder.classes_ and passed into scan_all_players().


def clean_player_name(folder_name: str) -> str:
    """Normalize a raw dataset folder name into a clean player display name.

    Strips trailing dataset disambiguation digits (e.g., 'Virender Sehwag2' ->
    'Virender Sehwag', 'M.S. Dhoni1' -> 'M.S. Dhoni') and collapses extra spaces.
    """
    cleaned = re.sub(r"\d+$", "", folder_name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or folder_name.strip()


def normalize_lookup_key(name: str) -> str:
    """Create a punctuation- and case-insensitive key for deduplication and matching."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def load_verified_database() -> Dict[str, Any]:
    """Load verified player profiles and career statistics from disk."""
    if not VERIFIED_DATA_PATH.is_file():
        return {"metadata": {}, "players": {}}
    try:
        data = json.loads(VERIFIED_DATA_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("players"), dict):
            return data
    except Exception:
        pass
    return {"metadata": {}, "players": {}}


def _build_verified_lookup(verified_players: Dict[str, Any]) -> Dict[str, Tuple[str, Dict[str, Any]]]:
    """Map normalized player keys to (canonical_verified_name, profile_dict)."""
    lookup: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for player_name, profile in verified_players.items():
        lookup[normalize_lookup_key(player_name)] = (player_name, profile)
        full_name = profile.get("full_name")
        if isinstance(full_name, str) and full_name.strip():
            lookup.setdefault(normalize_lookup_key(full_name), (player_name, profile))
    return lookup


def _count_images_in_dir(directory: Path) -> List[str]:
    """Return sorted image file paths directly inside a directory."""
    if not directory.is_dir():
        return []
    files: List[str] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_file() and entry.suffix.lower() in RAW_IMAGE_EXTENSIONS:
            files.append(str(entry))
    return files


def scan_all_players(ai_classes: Optional[List[str]] = None) -> Dict[str, Any]:
    """Recursively scan raw_dataset and dataset/ to build a deduplicated player index.

    Args:
        ai_classes: List of player name strings from the loaded model's label_encoder.
            When provided, every player whose normalized name matches one of these
            strings is marked is_ai_supported=True regardless of AI_SUPPORTED_PLAYERS.
            When None or empty, falls back to the static AI_SUPPORTED_PLAYERS dict.

    Returns a dictionary containing:
    - players: sorted list of player metadata dicts
    - player_by_key: mapping from canonical key to player dict
    - total_players: count of unique valid players
    - total_raw_images: total images across raw_dataset folders
    - total_trained_images: total images across trained dataset/ folders
    - ai_supported_count: count of AI-supported players
    - verified_profiles_count: count of players with verified local bios/stats
    """
    verified_db = load_verified_database()
    verified_lookup = _build_verified_lookup(verified_db.get("players", {}))

    # Build the effective AI-supported lookup from model classes if available,
    # otherwise fall back to the static 10-player dict.
    if ai_classes:
        # Normalize every class name from the model for fast lookup.
        # We do NOT have dataset/ folder mappings for the 323 expanded players,
        # so trained_folder is set to None for all but the 10 curated ones.
        curated_folder_map = {normalize_lookup_key(k): v for k, v in AI_SUPPORTED_PLAYERS.items()}
        ai_lookup: Dict[str, Tuple[str, Optional[str]]] = {}
        for cls_name in ai_classes:
            norm = normalize_lookup_key(cls_name)
            folder = curated_folder_map.get(norm)  # None for most of the 323
            ai_lookup[norm] = (cls_name, folder)
    else:
        ai_lookup = {normalize_lookup_key(k): (k, v) for k, v in AI_SUPPORTED_PLAYERS.items()}

    players_map: Dict[str, Dict[str, Any]] = {}

    if RAW_DATASET_DIR.is_dir():
        # Recursively walk raw_dataset/archive (2)/indian cricketer/ so nested
        # subfolders are also discovered cleanly if present.
        for root_str, _, filenames in os.walk(RAW_DATASET_DIR):
            root_path = Path(root_str)
            if root_path == RAW_DATASET_DIR:
                continue

            image_files = sorted(
                [
                    str(root_path / fname)
                    for fname in filenames
                    if Path(fname).suffix.lower() in RAW_IMAGE_EXTENSIONS
                ],
                key=lambda s: Path(s).name.lower(),
            )
            # Only treat directories with images or direct children of RAW_DATASET_DIR as players
            is_direct_child = root_path.parent == RAW_DATASET_DIR
            if not image_files and not is_direct_child:
                continue

            display_name = clean_player_name(root_path.name)
            if not display_name:
                continue

            norm_key = normalize_lookup_key(display_name)
            if norm_key in players_map:
                # Merge duplicate folder entries cleanly without double-counting
                existing = players_map[norm_key]
                existing_set = set(existing["image_paths"])
                for img_path in image_files:
                    if img_path not in existing_set:
                        existing["image_paths"].append(img_path)
                        existing_set.add(img_path)
                existing["raw_image_count"] = len(existing["image_paths"])
                if root_path.name not in existing["raw_folders"]:
                    existing["raw_folders"].append(root_path.name)
                continue

            ai_match = ai_lookup.get(norm_key)
            trained_folder = ai_match[1] if ai_match else None
            trained_imgs = (
                _count_images_in_dir(TRAINED_DATASET_DIR / trained_folder)
                if trained_folder
                else []
            )

            verified_match = verified_lookup.get(norm_key)
            verified_profile = verified_match[1] if verified_match else None

            first_alpha = next(
                (ch.upper() for ch in display_name if ch.isalpha()), "#"
            )

            players_map[norm_key] = {
                "key": norm_key,
                "name": ai_match[0] if ai_match else display_name,
                "raw_folders": [root_path.name],
                "first_letter": first_alpha,
                "image_paths": image_files,
                "raw_image_count": len(image_files),
                "is_ai_supported": ai_match is not None,
                "trained_folder": trained_folder,
                "trained_image_paths": trained_imgs,
                "trained_image_count": len(trained_imgs),
                "has_verified_profile": verified_profile is not None,
                "verified_profile": verified_profile,
                "wikipedia_search_url": (
                    f"https://en.wikipedia.org/wiki/{quote(display_name.replace(' ', '_'))}"
                ),
            }

    # Ensure all AI-supported players appear even if raw_dataset were moved.
    # For the 323-class expanded model most players will already be found above;
    # this loop catches any that were only in dataset/ and not in raw_dataset/.
    for ai_norm_key, (ai_name, trained_folder) in ai_lookup.items():
        if ai_norm_key not in players_map:
            trained_imgs = (
                _count_images_in_dir(TRAINED_DATASET_DIR / trained_folder)
                if trained_folder
                else []
            )
            verified_match = verified_lookup.get(ai_norm_key)
            verified_profile = verified_match[1] if verified_match else None
            players_map[ai_norm_key] = {
                "key": ai_norm_key,
                "name": ai_name,
                "raw_folders": [],
                "first_letter": ai_name[0].upper(),
                "image_paths": list(trained_imgs),
                "raw_image_count": 0,
                "is_ai_supported": True,
                "trained_folder": trained_folder,
                "trained_image_paths": trained_imgs,
                "trained_image_count": len(trained_imgs),
                "has_verified_profile": verified_profile is not None,
                "verified_profile": verified_profile,
                "wikipedia_search_url": (
                    f"https://en.wikipedia.org/wiki/{quote(ai_name.replace(' ', '_'))}"
                ),
            }

    players = sorted(players_map.values(), key=lambda p: p["name"].lower())
    total_raw_images = sum(p["raw_image_count"] for p in players)
    total_trained_images = sum(p["trained_image_count"] for p in players)
    verified_count = sum(1 for p in players if p["has_verified_profile"])

    return {
        "players": players,
        "player_by_key": players_map,
        "total_players": len(players),
        "total_raw_images": total_raw_images,
        "total_trained_images": total_trained_images,
        "ai_supported_count": sum(1 for p in players if p["is_ai_supported"]),
        "verified_profiles_count": verified_count,
    }


def open_valid_pil_image(image_path: str) -> Optional[Image.Image]:
    """Safely open and orient an image from disk, returning None if unreadable."""
    try:
        with Image.open(image_path) as img:
            oriented = ImageOps.exif_transpose(img)
            return oriented.convert("RGB")
    except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError):
        return None


def get_player_thumbnail_base64(
    image_paths: Tuple[str, ...],
    fallback_paths: Tuple[str, ...] = (),
    size: Tuple[int, int] = (320, 260),
) -> Optional[str]:
    """Load the first readable image and return a base64 JPEG data URI for fast UI cards."""
    candidates = list(image_paths[:6]) + list(fallback_paths[:4])
    for path_str in candidates:
        pil_img = open_valid_pil_image(path_str)
        if pil_img is None:
            continue
        fitted = ImageOps.fit(pil_img, size, method=Image.Resampling.LANCZOS)
        buffer = BytesIO()
        fitted.save(buffer, format="JPEG", quality=82)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    return None


def get_player_gallery_images(
    player: Dict[str, Any], max_images: int = 6
) -> List[Tuple[str, Image.Image]]:
    """Load up to max_images valid dataset photos for a player's profile view."""
    results: List[Tuple[str, Image.Image]] = []
    seen = set()
    all_paths = list(player.get("image_paths", [])) + list(
        player.get("trained_image_paths", [])
    )
    for path_str in all_paths:
        if path_str in seen:
            continue
        seen.add(path_str)
        pil_img = open_valid_pil_image(path_str)
        if pil_img is not None:
            results.append((Path(path_str).name, pil_img))
        if len(results) >= max_images:
            break
    return results


def fetch_wikipedia_summary(player_name: str) -> Dict[str, Any]:
    """Fetch a verified biographical summary from Wikipedia's REST API on demand.

    Used only when the user clicks to look up a player not yet in the local
    verified JSON, and gracefully reports connection/lookup status without
    fabricating any information.
    """
    candidates = [
        player_name.replace(" ", "_"),
        f"{player_name.replace(' ', '_')}_(cricketer)",
    ]
    headers = {
        "User-Agent": "IndianCricketFaceID-AcademicProject/1.0 (Educational Streamlit App)"
    }
    for title in candidates:
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title)}"
        try:
            resp = requests.get(url, headers=headers, timeout=5)
            if resp.status_code == 200:
                payload = resp.json()
                extract = payload.get("extract")
                page_url = (
                    payload.get("content_urls", {})
                    .get("desktop", {})
                    .get("page")
                )
                if extract and payload.get("type") != "disambiguation":
                    return {
                        "ok": True,
                        "title": payload.get("title", player_name),
                        "description": payload.get("description", ""),
                        "extract": extract,
                        "url": page_url or f"https://en.wikipedia.org/wiki/{quote(title)}",
                    }
        except Exception as exc:
            return {
                "ok": False,
                "error": f"Unable to reach Wikipedia online ({exc}).",
            }
    return {
        "ok": False,
        "error": f"No unambiguous Wikipedia cricket summary found for '{player_name}'.",
    }
