"""Expanded training & dataset face-quality audit pipeline for all eligible players.

Scans all folders in:
    raw_dataset/archive (2)/indian cricketer/
and optionally genuine labelled external player folders in:
    dataset_external/

Key capabilities:
1. Preserves distinct folder identities (never silently merges similar names or
   strips numeric suffixes without verification).
2. Verifies image readability (OpenCV + Pillow fallback for GIF/JFIF/BMP/WEBP).
3. Runs MTCNN face detection (matching face_utils.py parameters) to reject
   unreadable, zero-face, and multi-face images.
4. Detects exact (SHA-256) and near-duplicate (64-bit perceptual dHash) images
   within each player folder and across folders.
5. Caches audit metadata and 512-D FaceNet (InceptionResnetV1) embeddings in
   batches with resume support and progress/ETA reporting.
6. Evaluates with duplicate-aware stratified group splitting and saves a
   separate model bundle to models/face_svm_all_players.joblib and metrics to
   models/training_metrics_all_players.json without touching the original
   10-player model (models/face_svm_model.joblib).
7. Includes a conservative Unknown-person rejection mechanism combining
   calibrated SVM probability and L2 embedding cosine similarity to class
   centroids, with explicit documentation of open-set limitations.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN

# ---------------------------------------------------------------------------
# Project paths and constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = BASE_DIR / "raw_dataset" / "archive (2)" / "indian cricketer"
DEFAULT_EXTERNAL_DIR = BASE_DIR / "dataset_external"
MODELS_DIR = BASE_DIR / "models"
CACHE_DIR = BASE_DIR / "cache" / "all_players"

AUDIT_CACHE_PATH = CACHE_DIR / "audit_cache.json"
AUDIT_REPORT_PATH = MODELS_DIR / "dataset_audit_all_players.json"
EMBEDDINGS_NPZ_PATH = CACHE_DIR / "embeddings_cache.npz"
EMBEDDINGS_INDEX_PATH = CACHE_DIR / "embeddings_index.json"
EMBEDDINGS_MEMMAP_PATH = CACHE_DIR / "embeddings_memmap.dat"
EMBEDDINGS_MEMMAP_META_PATH = CACHE_DIR / "embeddings_memmap_meta.json"
EMBEDDING_DIM = 512

ALL_PLAYERS_MODEL_PATH = MODELS_DIR / "face_svm_all_players.joblib"
ALL_PLAYERS_METRICS_PATH = MODELS_DIR / "training_metrics_all_players.json"
ORIGINAL_MODEL_PATH = MODELS_DIR / "face_svm_model.joblib"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif", ".gif"}
DEFAULT_MIN_SAMPLES_PER_CLASS = 5
DEFAULT_MIN_EVAL_GROUPS = 2
DEFAULT_MAX_IMAGE_DIM = 1024
DEFAULT_DHASH_THRESHOLD = 5
DEFAULT_PROB_THRESHOLD = 0.90
DEFAULT_EMBED_BATCH_SIZE = 4

# Worker-local singleton for multiprocessing MTCNN audit
_WORKER_MTCNN: Optional[MTCNN] = None
_WORKER_MAX_DIM: int = DEFAULT_MAX_IMAGE_DIM
_WORKER_PROB_THRESHOLD: float = DEFAULT_PROB_THRESHOLD


def _init_audit_worker(max_dim: int, prob_threshold: float) -> None:
    """Initialize one CPU MTCNN instance per worker process."""
    global _WORKER_MTCNN, _WORKER_MAX_DIM, _WORKER_PROB_THRESHOLD
    torch.set_num_threads(1)
    _WORKER_MAX_DIM = max_dim
    _WORKER_PROB_THRESHOLD = prob_threshold
    _WORKER_MTCNN = MTCNN(
        image_size=160,
        margin=20,
        min_face_size=40,
        keep_all=False,
        post_process=True,
        device=torch.device("cpu"),
    )


def load_image_rgb_safe(image_path: Path, max_dim: Optional[int] = None) -> np.ndarray:
    """Decode an image file into an RGB numpy array safely without OOM on huge files."""
    if not image_path.is_file() or image_path.stat().st_size == 0:
        raise ValueError("Empty or missing file")

    # Prefer Pillow first so oversized JPEGs can be drafted/thumbnailed cleanly
    try:
        with Image.open(image_path) as pil_img:
            pil_img.seek(0)
            if max_dim is not None and pil_img.format == "JPEG":
                pil_img.draft("RGB", (max_dim, max_dim))
            oriented = ImageOps.exif_transpose(pil_img)
            if max_dim is not None and max(oriented.size) > max_dim:
                oriented.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
            rgb = np.asarray(oriented.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError, MemoryError) as pil_exc:
        # Fallback to OpenCV decoding
        try:
            file_bytes = np.fromfile(str(image_path), dtype=np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if image_bgr is None or image_bgr.size == 0:
                raise ValueError(f"Unreadable or corrupted image ({pil_exc})") from pil_exc
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        except Exception as cv_exc:
            raise ValueError(f"Unreadable or corrupted image ({cv_exc})") from cv_exc

    if rgb.ndim != 3 or rgb.shape[0] < 20 or rgb.shape[1] < 20:
        raise ValueError(f"Invalid image dimensions: {rgb.shape}")
    return rgb


def downscale_rgb(image_rgb: np.ndarray, max_dim: int) -> np.ndarray:
    """Proportionally resize oversized images so MTCNN runs consistently on CPU."""
    h, w = image_rgb.shape[:2]
    if max(h, w) <= max_dim:
        return image_rgb
    pil_img = Image.fromarray(image_rgb)
    pil_img.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
    return np.asarray(pil_img, dtype=np.uint8)


def compute_dhash_int(image_rgb: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate image detection."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance_64(h1: int, h2: int) -> int:
    """Return Hamming distance between two 64-bit integer hashes."""
    return (h1 ^ h2).bit_count()


def _audit_single_player_folder(
    task: Tuple[str, str, str, List[str]]
) -> Tuple[str, List[Dict[str, Any]]]:
    """Audit all image files in one player folder inside a worker process."""
    player_id, source_group, folder_str, file_list = task
    records: List[Dict[str, Any]] = []

    for fname in file_list:
        fpath = Path(folder_str) / fname
        rel_key = f"{source_group}/{player_id}/{fname}"
        try:
            stat = fpath.stat()
            raw_bytes = fpath.read_bytes()
            sha256 = hashlib.sha256(raw_bytes).hexdigest()
        except OSError as exc:
            records.append(
                {
                    "rel_key": rel_key,
                    "player_id": player_id,
                    "source_group": source_group,
                    "path": str(fpath),
                    "file_size": 0,
                    "mtime_ns": 0,
                    "sha256": None,
                    "dhash": None,
                    "readable": False,
                    "face_count": 0,
                    "det_conf": None,
                    "status": "rejected_unreadable",
                    "error": str(exc),
                }
            )
            continue

        try:
            rgb_scaled = load_image_rgb_safe(fpath, max_dim=_WORKER_MAX_DIM)
            dhash_val = compute_dhash_int(rgb_scaled)
        except Exception as exc:
            records.append(
                {
                    "rel_key": rel_key,
                    "player_id": player_id,
                    "source_group": source_group,
                    "path": str(fpath),
                    "file_size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "sha256": sha256,
                    "dhash": None,
                    "readable": False,
                    "face_count": 0,
                    "det_conf": None,
                    "status": "rejected_unreadable",
                    "error": str(exc),
                }
            )
            continue

        pil_img = Image.fromarray(rgb_scaled)
        try:
            boxes, probs = _WORKER_MTCNN.detect(pil_img)
        except Exception as exc:
            records.append(
                {
                    "rel_key": rel_key,
                    "player_id": player_id,
                    "source_group": source_group,
                    "path": str(fpath),
                    "file_size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "sha256": sha256,
                    "dhash": dhash_val,
                    "readable": True,
                    "face_count": 0,
                    "det_conf": None,
                    "status": "rejected_detection_error",
                    "error": str(exc),
                }
            )
            continue

        valid_probs: List[float] = []
        if boxes is not None and probs is not None:
            for box, prob in zip(boxes, probs):
                if box is not None and prob is not None and float(prob) >= _WORKER_PROB_THRESHOLD:
                    valid_probs.append(float(prob))

        face_count = len(valid_probs)
        best_prob = max(valid_probs) if valid_probs else None
        if face_count == 0:
            status = "rejected_no_face"
        elif face_count > 1:
            status = "rejected_multiple_faces"
        else:
            status = "valid_single_face"

        records.append(
            {
                "rel_key": rel_key,
                "player_id": player_id,
                "source_group": source_group,
                "path": str(fpath),
                "file_size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": sha256,
                "dhash": dhash_val,
                "readable": True,
                "face_count": face_count,
                "det_conf": best_prob,
                "status": status,
                "error": None,
            }
        )

    gc.collect()
    return f"{source_group}/{player_id}", records


def discover_player_folders(
    raw_dir: Path, external_dir: Optional[Path], include_external: bool
) -> List[Tuple[str, str, Path, List[str]]]:
    """Discover all player folders while preserving distinct folder identities."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    folders: List[Tuple[str, str, Path, List[str]]] = []
    for sub in sorted(raw_dir.iterdir(), key=lambda p: p.name.lower()):
        if not sub.is_dir():
            continue
        files = sorted(
            [
                f.name
                for f in sub.iterdir()
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
            ]
        )
        folders.append((sub.name, "raw_indian_cricketer", sub, files))

    if include_external and external_dir is not None and external_dir.is_dir():
        for sub in sorted(external_dir.iterdir(), key=lambda p: p.name.lower()):
            if not sub.is_dir():
                continue
            files = sorted(
                [
                    f.name
                    for f in sub.iterdir()
                    if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
                ]
            )
            folders.append((sub.name, "dataset_external", sub, files))

    return folders


def find_potential_name_overlaps(folder_names: List[str]) -> Dict[str, List[str]]:
    """Detect folders that would collide if trailing digits/punctuation were stripped.

    Does NOT merge them automatically; reports them transparently for manual review.
    """
    grouped: Dict[str, List[str]] = defaultdict(list)
    for name in folder_names:
        base = re.sub(r"\d+$", "", name).strip()
        key = re.sub(r"[^a-z0-9]", "", base.lower())
        grouped[key].append(name)
    return {k: v for k, v in grouped.items() if len(v) > 1}


def assign_duplicate_clusters(
    records: List[Dict[str, Any]], dhash_threshold: int = DEFAULT_DHASH_THRESHOLD
) -> None:
    """Cluster exact (SHA-256) and near-duplicate (dHash) valid images per player.

    Mutates each valid single-face record in place with:
    - cluster_id: integer cluster ID within the player
    - is_duplicate: True for secondary copies inside a duplicate cluster
    - duplicate_type: 'exact_sha256', 'near_dhash', or None
    - duplicate_of: rel_key of the kept representative image
    """
    by_player: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        rec["is_duplicate"] = False
        rec["duplicate_type"] = None
        rec["duplicate_of"] = None
        rec["cluster_id"] = None
        if rec["status"] == "valid_single_face":
            by_player[f"{rec['source_group']}/{rec['player_id']}"].append(rec)

    for _, items in by_player.items():
        items.sort(key=lambda r: r["rel_key"].lower())
        representatives: List[Tuple[int, Dict[str, Any]]] = []
        sha_to_rep: Dict[str, Tuple[int, Dict[str, Any]]] = {}

        for item in items:
            sha = item.get("sha256")
            dh = item.get("dhash")

            # 1. Exact byte-hash duplicate check
            if sha and sha in sha_to_rep:
                cid, rep = sha_to_rep[sha]
                item["cluster_id"] = cid
                item["is_duplicate"] = True
                item["duplicate_type"] = "exact_sha256"
                item["duplicate_of"] = rep["rel_key"]
                continue

            # 2. Perceptual dHash near-duplicate check
            matched_rep: Optional[Tuple[int, Dict[str, Any]]] = None
            if dh is not None:
                for cid, rep in representatives:
                    rep_dh = rep.get("dhash")
                    if rep_dh is not None and hamming_distance_64(int(dh), int(rep_dh)) <= dhash_threshold:
                        matched_rep = (cid, rep)
                        break

            if matched_rep is not None:
                cid, rep = matched_rep
                item["cluster_id"] = cid
                item["is_duplicate"] = True
                item["duplicate_type"] = "near_dhash"
                item["duplicate_of"] = rep["rel_key"]
            else:
                cid = len(representatives)
                item["cluster_id"] = cid
                representatives.append((cid, item))
                if sha:
                    sha_to_rep[sha] = (cid, item)


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON atomically via a temporary file so interrupted batches never corrupt state."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp_path, path)


def run_dataset_audit(
    raw_dir: Path,
    external_dir: Optional[Path],
    include_external: bool,
    min_samples: int,
    max_dim: int,
    dhash_threshold: int,
    workers: int,
    batch_size: int,
    skip_benchmark: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run resumable MTCNN face-quality & duplicate audit across all player folders."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    folders = discover_player_folders(raw_dir, external_dir, include_external)
    overlap_warnings = find_potential_name_overlaps([f[0] for f in folders])

    # Load existing audit cache for seamless resume
    cached_by_rel: Dict[str, Dict[str, Any]] = {}
    if AUDIT_CACHE_PATH.is_file():
        try:
            loaded = json.loads(AUDIT_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cached_by_rel = loaded
        except Exception:
            cached_by_rel = {}

    pending_tasks: List[Tuple[str, str, str, List[str]]] = []
    reused_records: List[Dict[str, Any]] = []

    for player_id, source_group, folder_path, file_list in folders:
        uncached_files: List[str] = []
        for fname in file_list:
            rel_key = f"{source_group}/{player_id}/{fname}"
            fpath = folder_path / fname
            cached = cached_by_rel.get(rel_key)
            if cached is not None:
                try:
                    st_info = fpath.stat()
                    if (
                        cached.get("file_size") == st_info.st_size
                        and cached.get("mtime_ns") == st_info.st_mtime_ns
                    ):
                        reused_records.append(cached)
                        continue
                except OSError:
                    pass
            uncached_files.append(fname)

        if uncached_files:
            pending_tasks.append((player_id, source_group, str(folder_path), uncached_files))

    total_files_all = sum(len(f[3]) for f in folders)
    pending_files = sum(len(t[3]) for t in pending_tasks)
    print(
        f"Discovered {len(folders)} player folders ({total_files_all} image files). "
        f"Cached: {len(reused_records)}, To audit: {pending_files} across {len(pending_tasks)} folders."
    )

    all_records: List[Dict[str, Any]] = list(reused_records)
    if pending_tasks:
        t_start = time.time()
        processed_files = 0
        completed_folders = 0

        if workers <= 1:
            _init_audit_worker(max_dim, DEFAULT_PROB_THRESHOLD)
            for task in pending_tasks:
                _, folder_records = _audit_single_player_folder(task)
                all_records.extend(folder_records)
                for rec in folder_records:
                    cached_by_rel[rec["rel_key"]] = rec

                completed_folders += 1
                processed_files += len(folder_records)

                if completed_folders % max(1, batch_size) == 0 or completed_folders == len(pending_tasks):
                    AUDIT_CACHE_PATH.write_text(
                        json.dumps(cached_by_rel), encoding="utf-8"
                    )
                    elapsed = time.time() - t_start
                    rate = processed_files / max(elapsed, 0.001)
                    eta = (pending_files - processed_files) / max(rate, 0.001)
                    print(
                        f"  [Audit Batch] {completed_folders}/{len(pending_tasks)} folders | "
                        f"{processed_files}/{pending_files} files ({processed_files / max(pending_files, 1) * 100:.1f}%) | "
                        f"Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s"
                    )
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_audit_worker,
                initargs=(max_dim, DEFAULT_PROB_THRESHOLD),
            ) as executor:
                futures = [executor.submit(_audit_single_player_folder, t) for t in pending_tasks]
                for fut in as_completed(futures):
                    _, folder_records = fut.result()
                    all_records.extend(folder_records)
                    for rec in folder_records:
                        cached_by_rel[rec["rel_key"]] = rec

                    completed_folders += 1
                    processed_files += len(folder_records)

                    if completed_folders % max(1, batch_size) == 0 or completed_folders == len(pending_tasks):
                        AUDIT_CACHE_PATH.write_text(
                            json.dumps(cached_by_rel), encoding="utf-8"
                        )
                        elapsed = time.time() - t_start
                        rate = processed_files / max(elapsed, 0.001)
                        eta = (pending_files - processed_files) / max(rate, 0.001)
                        print(
                            f"  [Audit Batch] {completed_folders}/{len(pending_tasks)} folders | "
                            f"{processed_files}/{pending_files} files ({processed_files / max(pending_files, 1) * 100:.1f}%) | "
                            f"Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s"
                        )

    # Deduplicate valid single-face images per player
    assign_duplicate_clusters(all_records, dhash_threshold=dhash_threshold)

    # Cross-player exact SHA-256 check (informational)
    sha_to_players: Dict[str, set] = defaultdict(set)
    for rec in all_records:
        if rec["status"] == "valid_single_face" and rec.get("sha256"):
            sha_to_players[rec["sha256"]].add(rec["player_id"])
    cross_player_exact_dups = {
        sha: sorted(list(pids))
        for sha, pids in sha_to_players.items()
        if len(pids) > 1
    }

    # Summarize per-player counts
    records_by_player: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in all_records:
        records_by_player[f"{rec['source_group']}/{rec['player_id']}"].append(rec)

    per_player_summary: Dict[str, Dict[str, Any]] = {}
    eligible_players: List[str] = []
    excluded_players: List[Dict[str, Any]] = []

    status_totals = Counter()
    dup_exact_total = 0
    dup_near_total = 0
    distinct_valid_total = 0

    for player_id, source_group, _, file_list in folders:
        pkey = f"{source_group}/{player_id}"
        p_recs = records_by_player.get(pkey, [])
        p_counts = Counter(r["status"] for r in p_recs)
        for k, v in p_counts.items():
            status_totals[k] += v

        valid_recs = [r for r in p_recs if r["status"] == "valid_single_face"]
        distinct_recs = [r for r in valid_recs if not r["is_duplicate"]]
        exact_dups = sum(1 for r in valid_recs if r["duplicate_type"] == "exact_sha256")
        near_dups = sum(1 for r in valid_recs if r["duplicate_type"] == "near_dhash")

        dup_exact_total += exact_dups
        dup_near_total += near_dups
        distinct_valid_total += len(distinct_recs)

        is_eligible = len(distinct_recs) >= min_samples
        if is_eligible:
            eligible_players.append(player_id)
        else:
            excluded_players.append(
                {
                    "player_id": player_id,
                    "source_group": source_group,
                    "total_files": len(file_list),
                    "valid_single_face": len(valid_recs),
                    "distinct_valid_single_face": len(distinct_recs),
                    "duplicates_removed": exact_dups + near_dups,
                    "rejected_unreadable": p_counts.get("rejected_unreadable", 0),
                    "rejected_no_face": p_counts.get("rejected_no_face", 0),
                    "rejected_multiple_faces": p_counts.get("rejected_multiple_faces", 0),
                }
            )

        per_player_summary[player_id] = {
            "source_group": source_group,
            "total_files": len(file_list),
            "valid_single_face": len(valid_recs),
            "distinct_valid_single_face": len(distinct_recs),
            "duplicate_exact": exact_dups,
            "duplicate_near": near_dups,
            "rejected_unreadable": p_counts.get("rejected_unreadable", 0),
            "rejected_no_face": p_counts.get("rejected_no_face", 0),
            "rejected_multiple_faces": p_counts.get("rejected_multiple_faces", 0),
            "eligible": is_eligible,
        }

    # Measure real CPU FaceNet embedding extraction speed on a small sample to estimate workload
    sample_paths = [
        Path(r["path"])
        for r in all_records
        if r["status"] == "valid_single_face" and not r["is_duplicate"]
    ][:20]
    eligible_distinct_images = sum(
        per_player_summary[p]["distinct_valid_single_face"] for p in eligible_players
    )

    est_ms_per_image = 0.0
    reused_workload: Optional[Dict[str, Any]] = None
    if skip_benchmark and AUDIT_REPORT_PATH.is_file():
        try:
            prev_rep = json.loads(AUDIT_REPORT_PATH.read_text(encoding="utf-8"))
            reused_workload = prev_rep.get("workload_estimate")
        except Exception:
            reused_workload = None

    if reused_workload is not None:
        est_ms_per_image = float(reused_workload.get("measured_ms_per_embedding_cpu", 0.0))
        bench_sample_len = int(reused_workload.get("benchmark_sample_size", 0))
    else:
        bench_sample_len = len(sample_paths)
        if sample_paths and not skip_benchmark:
            torch.set_num_threads(min(2, os.cpu_count() or 2))
            mtcnn_bench = MTCNN(
                image_size=160,
                margin=20,
                min_face_size=40,
                keep_all=False,
                post_process=True,
                device=torch.device("cpu"),
            )
            facenet_bench = InceptionResnetV1(pretrained="vggface2").eval().to(torch.device("cpu"))
            t_b0 = time.time()
            bench_ok = 0
            for sp in sample_paths:
                rgb = load_image_rgb_safe(sp, max_dim=max_dim)
                face_tensor, _ = mtcnn_bench(Image.fromarray(rgb), return_prob=True)
                del rgb
                if face_tensor is not None:
                    with torch.inference_mode():
                        _ = facenet_bench(face_tensor.unsqueeze(0))
                    del face_tensor
                    bench_ok += 1
            t_b1 = time.time()
            if bench_ok > 0:
                est_ms_per_image = ((t_b1 - t_b0) / bench_ok) * 1000.0
            del mtcnn_bench, facenet_bench
            gc.collect()

    est_total_seconds = (est_ms_per_image / 1000.0) * eligible_distinct_images

    # Check external folder status explicitly (e.g. Matheesha_Pathirana)
    external_status: Dict[str, int] = {}
    if external_dir is not None and external_dir.is_dir():
        for sub in sorted(external_dir.iterdir(), key=lambda p: p.name.lower()):
            if sub.is_dir():
                cnt = sum(
                    1
                    for f in sub.iterdir()
                    if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
                )
                external_status[sub.name] = cnt

    audit_report = {
        "raw_dataset_dir": str(raw_dir),
        "external_dir": str(external_dir) if external_dir else None,
        "include_external": include_external,
        "external_folder_image_counts": external_status,
        "min_samples_per_class": min_samples,
        "max_image_dim": max_dim,
        "dhash_threshold": dhash_threshold,
        "total_player_folders": len(folders),
        "eligible_player_classes_count": len(eligible_players),
        "excluded_player_classes_count": len(excluded_players),
        "total_files_scanned": total_files_all,
        "valid_single_face_images_before_dedup": int(status_totals.get("valid_single_face", 0)),
        "distinct_valid_single_face_images": distinct_valid_total,
        "eligible_distinct_valid_images": eligible_distinct_images,
        "duplicate_images_total": dup_exact_total + dup_near_total,
        "duplicate_exact_sha256": dup_exact_total,
        "duplicate_near_dhash": dup_near_total,
        "cross_player_exact_duplicates_count": len(cross_player_exact_dups),
        "rejected_images_total": int(
            status_totals.get("rejected_unreadable", 0)
            + status_totals.get("rejected_detection_error", 0)
            + status_totals.get("rejected_no_face", 0)
            + status_totals.get("rejected_multiple_faces", 0)
        ),
        "rejected_breakdown": {
            "unreadable_or_corrupted": int(status_totals.get("rejected_unreadable", 0)),
            "detection_errors": int(status_totals.get("rejected_detection_error", 0)),
            "no_face_detected": int(status_totals.get("rejected_no_face", 0)),
            "multiple_faces_detected": int(status_totals.get("rejected_multiple_faces", 0)),
        },
        "potential_name_overlaps_not_merged": overlap_warnings,
        "workload_estimate": {
            "benchmark_sample_size": bench_sample_len,
            "measured_ms_per_embedding_cpu": round(est_ms_per_image, 1),
            "embeddings_to_extract_for_eligible": eligible_distinct_images,
            "estimated_total_seconds_cpu_single_thread": round(est_total_seconds, 1),
            "estimated_total_minutes_cpu_single_thread": round(est_total_seconds / 60.0, 2),
        },
        "excluded_players": excluded_players,
        "eligible_players": eligible_players,
        "per_player_summary": per_player_summary,
    }

    AUDIT_REPORT_PATH.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    return audit_report, all_records


def _initialize_or_resume_memmap(
    target_keys: List[str],
) -> Tuple[np.memmap, List[bool], int]:
    """Preallocate a float32 disk-backed memmap and safely migrate any existing NPZ cache.

    Preserves the original embeddings_cache.npz and embeddings_index.json untouched.
    Returns (memmap_array, filled_flags, migrated_from_npz_count).
    """
    num_targets = len(target_keys)
    key_to_target_row = {k: i for i, k in enumerate(target_keys)}
    filled = [False] * num_targets
    migrated_count = 0

    memmap_ready = False
    if EMBEDDINGS_MEMMAP_PATH.is_file() and EMBEDDINGS_MEMMAP_META_PATH.is_file():
        try:
            meta = json.loads(EMBEDDINGS_MEMMAP_META_PATH.read_text(encoding="utf-8"))
            if (
                meta.get("keys") == target_keys
                and meta.get("shape") == [num_targets, EMBEDDING_DIM]
                and meta.get("dtype") == "float32"
                and EMBEDDINGS_MEMMAP_PATH.stat().st_size == num_targets * EMBEDDING_DIM * 4
            ):
                prev_filled = meta.get("filled", [])
                if len(prev_filled) == num_targets:
                    filled = [bool(v) for v in prev_filled]
                    memmap_ready = True
        except Exception:
            memmap_ready = False

    if memmap_ready:
        mmap = np.memmap(
            EMBEDDINGS_MEMMAP_PATH,
            dtype=np.float32,
            mode="r+",
            shape=(num_targets, EMBEDDING_DIM),
        )
    else:
        mmap = np.memmap(
            EMBEDDINGS_MEMMAP_PATH,
            dtype=np.float32,
            mode="w+",
            shape=(num_targets, EMBEDDING_DIM),
        )

    # Safely copy valid embeddings from original NPZ cache (never overwriting or deleting NPZ)
    if EMBEDDINGS_INDEX_PATH.is_file() and EMBEDDINGS_NPZ_PATH.is_file():
        try:
            old_index = json.loads(EMBEDDINGS_INDEX_PATH.read_text(encoding="utf-8"))
            with np.load(EMBEDDINGS_NPZ_PATH) as npz_data:
                if "embeddings" in npz_data and isinstance(old_index, dict):
                    old_arr = npz_data["embeddings"]
                    for cache_key, old_row in old_index.items():
                        target_row = key_to_target_row.get(cache_key)
                        if target_row is None or filled[target_row]:
                            continue
                        if 0 <= int(old_row) < len(old_arr):
                            vec = np.asarray(old_arr[int(old_row)], dtype=np.float32)
                            if vec.shape == (EMBEDDING_DIM,) and np.all(np.isfinite(vec)):
                                norm = float(np.linalg.norm(vec))
                                if norm > 0.0:
                                    mmap[target_row] = vec / norm
                                    filled[target_row] = True
                                    migrated_count += 1
                    del old_arr
            mmap.flush()
            gc.collect()
        except Exception as exc:
            print(f"[WARNING] Could not read legacy NPZ cache during migration: {exc}")

    _write_json_atomic(
        EMBEDDINGS_MEMMAP_META_PATH,
        {
            "keys": target_keys,
            "shape": [num_targets, EMBEDDING_DIM],
            "dtype": "float32",
            "filled": filled,
        },
    )
    return mmap, filled, migrated_count


def extract_embeddings_with_cache(
    records: List[Dict[str, Any]],
    eligible_players: List[str],
    max_dim: int,
    batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    verify_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Extract and cache 512-D L2-normalized FaceNet embeddings using a low-RAM memmap."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    eligible_set = set(eligible_players)

    target_records = [
        r
        for r in records
        if r["player_id"] in eligible_set
        and r["status"] == "valid_single_face"
        and not r["is_duplicate"]
    ]
    target_records.sort(key=lambda r: r["rel_key"].lower())
    target_keys = [f"{r['rel_key']}::{r.get('sha256', '')}" for r in target_records]

    mmap, filled, migrated_count = _initialize_or_resume_memmap(target_keys)
    already_cached = sum(1 for v in filled if v)
    missing_indices = [i for i, v in enumerate(filled) if not v]

    print(
        f"\nEmbedding memmap cache status: {already_cached}/{len(target_records)} ready "
        f"(migrated from NPZ: {migrated_count}); {len(missing_indices)} remaining to extract."
    )

    if verify_only:
        del mmap
        gc.collect()
        return (
            np.empty((0, EMBEDDING_DIM), dtype=np.float32),
            np.array([]),
            np.array([]),
            [],
        )

    if missing_indices:
        torch.set_num_threads(min(2, os.cpu_count() or 2))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        mtcnn = MTCNN(
            image_size=160,
            margin=20,
            min_face_size=40,
            keep_all=False,
            post_process=True,
            device=torch.device("cpu"),
        )
        facenet = InceptionResnetV1(pretrained="vggface2").eval().to(torch.device("cpu"))

        t0 = time.time()
        done_count = 0

        for start in range(0, len(missing_indices), batch_size):
            batch_rows = missing_indices[start : start + batch_size]
            tensors: List[torch.Tensor] = []
            valid_rows: List[int] = []

            for row_idx in batch_rows:
                rec = target_records[row_idx]
                try:
                    rgb = load_image_rgb_safe(Path(rec["path"]), max_dim=max_dim)
                    face_tensor, prob = mtcnn(Image.fromarray(rgb), return_prob=True)
                    del rgb
                    if face_tensor is not None and prob is not None and float(prob) >= DEFAULT_PROB_THRESHOLD:
                        tensors.append(face_tensor)
                        valid_rows.append(row_idx)
                    elif face_tensor is not None:
                        del face_tensor
                except Exception:
                    continue

            if tensors:
                try:
                    batch_tensor = torch.stack(tensors, dim=0)
                    with torch.inference_mode():
                        emb_batch = facenet(batch_tensor).cpu().numpy().astype(np.float32)
                    del batch_tensor
                    for row_idx, vec in zip(valid_rows, emb_batch):
                        norm = float(np.linalg.norm(vec))
                        if norm > 0.0:
                            vec = vec / norm
                        mmap[row_idx] = vec
                        filled[row_idx] = True
                    del emb_batch
                except RuntimeError:
                    # Low-RAM fallback: run one face at a time if oneDNN primitive alloc fails
                    gc.collect()
                    for row_idx, t_single in zip(valid_rows, tensors):
                        with torch.inference_mode():
                            vec = (
                                facenet(t_single.unsqueeze(0))
                                .squeeze(0)
                                .cpu()
                                .numpy()
                                .astype(np.float32)
                            )
                        norm = float(np.linalg.norm(vec))
                        if norm > 0.0:
                            vec = vec / norm
                        mmap[row_idx] = vec
                        filled[row_idx] = True
                        del vec
                del tensors

            mmap.flush()
            _write_json_atomic(
                EMBEDDINGS_MEMMAP_META_PATH,
                {
                    "keys": target_keys,
                    "shape": [len(target_records), EMBEDDING_DIM],
                    "dtype": "float32",
                    "filled": filled,
                },
            )
            gc.collect()

            done_count += len(batch_rows)
            elapsed = time.time() - t0
            rate = done_count / max(elapsed, 0.001)
            eta = (len(missing_indices) - done_count) / max(rate, 0.001)
            print(
                f"  [Embedding Batch] {done_count}/{len(missing_indices)} "
                f"({done_count / len(missing_indices) * 100:.1f}%) | Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s"
            )

        # Free PyTorch models before starting scikit-learn SVM training
        del mtcnn, facenet
        gc.collect()

    valid_indices = [i for i, v in enumerate(filled) if v]
    if len(valid_indices) == len(target_records):
        X = np.array(mmap, dtype=np.float32, copy=True)
    else:
        X = np.empty((len(valid_indices), EMBEDDING_DIM), dtype=np.float32)
        for out_i, src_i in enumerate(valid_indices):
            X[out_i] = mmap[src_i]

    del mmap
    gc.collect()

    labels = np.array([target_records[i]["player_id"] for i in valid_indices])
    groups = np.array(
        [f"{target_records[i]['player_id']}::cluster_{target_records[i]['cluster_id']}" for i in valid_indices]
    )
    paths = [target_records[i]["rel_key"] for i in valid_indices]
    return X, labels, groups, paths


def refine_embedding_duplicate_groups(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    cos_threshold: float = 0.97,
) -> Tuple[np.ndarray, int]:
    """Merge same-player samples whose FaceNet embeddings are near-identical (cos >= 0.97)."""
    refined_groups = groups.copy()
    merged_links = 0

    for cls_name in np.unique(y):
        idxs = np.where(y == cls_name)[0]
        if len(idxs) < 2:
            continue
        sim_matrix = X[idxs] @ X[idxs].T
        parent = list(range(len(idxs)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                if sim_matrix[a, b] >= cos_threshold or groups[idxs[a]] == groups[idxs[b]]:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[rb] = ra
                        merged_links += 1

        for local_i, global_i in enumerate(idxs):
            refined_groups[global_i] = f"{cls_name}::emb_grp_{find(local_i)}"

    return refined_groups, merged_links


def compute_class_centroids(
    X: np.ndarray, y_encoded: np.ndarray, num_classes: int
) -> np.ndarray:
    """Compute L2-normalized class prototype centroids in 512-D FaceNet space."""
    centroids = np.zeros((num_classes, X.shape[1]), dtype=np.float32)
    for cid in range(num_classes):
        vecs = X[y_encoded == cid]
        if len(vecs) > 0:
            mean_vec = vecs.mean(axis=0)
            norm = np.linalg.norm(mean_vec)
            centroids[cid] = mean_vec / norm if norm > 0 else mean_vec
    return centroids


def calibrate_unknown_rejection(
    eval_svm: SVC,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
) -> Dict[str, Any]:
    """Calibrate conservative probability and centroid-cosine rejection thresholds.

    NOTE ON OPEN-SET LIMITATIONS:
    Closed-set test splits contain only known classes. The cosine-similarity
    and probability floors below are calibrated conservatively from correct vs.
    impostor (wrong-class) margins inside the training/validation distribution.
    True open-set rejection accuracy against unseen non-dataset people cannot be
    claimed as verified until evaluated on an independent unknown-person test set.
    """
    train_centroids = compute_class_centroids(X_train, y_train, num_classes)
    probs = eval_svm.predict_proba(X_test)
    pred_ids = np.argmax(probs, axis=1)
    pred_probs = probs[np.arange(len(pred_ids)), pred_ids]

    sim_matrix = X_test @ train_centroids.T
    pred_sims = sim_matrix[np.arange(len(pred_ids)), pred_ids]

    # Impostor (non-target class) cosine similarities across known classes
    impostor_sims: List[float] = []
    genuine_correct_sims: List[float] = []
    genuine_correct_probs: List[float] = []

    for i in range(len(y_test)):
        true_c = int(y_test[i])
        pred_c = int(pred_ids[i])
        if pred_c == true_c:
            genuine_correct_sims.append(float(pred_sims[i]))
            genuine_correct_probs.append(float(pred_probs[i]))
        mask = np.ones(num_classes, dtype=bool)
        mask[true_c] = False
        impostor_sims.append(float(np.max(sim_matrix[i, mask])))

    max_impostor_p95 = float(np.percentile(impostor_sims, 95)) if impostor_sims else 0.45
    genuine_sim_p05 = float(np.percentile(genuine_correct_sims, 5)) if genuine_correct_sims else 0.45
    conservative_sim_threshold = round(max(0.40, min(0.70, (max_impostor_p95 + genuine_sim_p05) / 2.0)), 4)

    # With 300+ classes, softmax probabilities spread across many classes;
    # use a conservative probability floor alongside the cosine similarity gate.
    genuine_prob_p05 = float(np.percentile(genuine_correct_probs, 5)) if genuine_correct_probs else 0.25
    conservative_prob_threshold = round(max(0.20, min(0.60, genuine_prob_p05)), 4)

    return {
        "prob_threshold": conservative_prob_threshold,
        "cosine_similarity_threshold": conservative_sim_threshold,
        "calibration_summary": {
            "impostor_max_cosine_p95": round(max_impostor_p95, 4),
            "genuine_correct_cosine_p05": round(genuine_sim_p05, 4),
            "genuine_correct_prob_p05": round(genuine_prob_p05, 4),
        },
        "limitations": (
            "Rejection thresholds are calibrated from known-class validation margins "
            "(genuine vs. non-target classes). Verified unknown-person rejection "
            "accuracy requires testing on genuine unknown-person photographs outside "
            "the training classes."
        ),
    }


def predict_player_conservative(
    embedding: np.ndarray,
    model_bundle: Dict[str, Any],
    prob_threshold: Optional[float] = None,
    cosine_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Predict player identity with conservative probability + cosine-centroid rejection."""
    classifier = model_bundle["classifier"]
    label_encoder = model_bundle["label_encoder"]
    centroids = model_bundle.get("class_centroids")
    rej_cfg = model_bundle.get("unknown_rejection_config", {})

    eff_prob_th = (
        prob_threshold
        if prob_threshold is not None
        else float(rej_cfg.get("prob_threshold", 0.35))
    )
    eff_cos_th = (
        cosine_threshold
        if cosine_threshold is not None
        else float(rej_cfg.get("cosine_similarity_threshold", 0.48))
    )

    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    features_2d = vec.reshape(1, -1)

    probabilities = classifier.predict_proba(features_2d)[0]
    best_idx = int(np.argmax(probabilities))
    best_prob = float(probabilities[best_idx])
    class_ids = getattr(classifier, "classes_", np.arange(len(probabilities)))
    best_class_id = int(class_ids[best_idx])

    cosine_sim: Optional[float] = None
    if centroids is not None and 0 <= best_class_id < len(centroids):
        cosine_sim = float(np.dot(vec, centroids[best_class_id]))

    raw_label = str(label_encoder.inverse_transform([best_class_id])[0])
    formatted_name = raw_label.replace("_", " ")

    rejected_by_prob = best_prob < eff_prob_th
    rejected_by_cosine = cosine_sim is not None and cosine_sim < eff_cos_th
    is_unknown = rejected_by_prob or rejected_by_cosine

    all_labels = label_encoder.inverse_transform(class_ids)
    top_predictions = sorted(
        [(str(lbl).replace("_", " "), float(p)) for lbl, p in zip(all_labels, probabilities)],
        key=lambda item: item[1],
        reverse=True,
    )

    return {
        "predicted_name": "Unknown" if is_unknown else formatted_name,
        "closest_match": formatted_name,
        "raw_label": raw_label,
        "confidence": best_prob,
        "centroid_cosine_similarity": cosine_sim,
        "is_unknown": is_unknown,
        "rejected_by_prob": rejected_by_prob,
        "rejected_by_cosine": rejected_by_cosine,
        "top_predictions": top_predictions[:10],
    }


def train_all_players_pipeline(
    audit_report: Dict[str, Any],
    records: List[Dict[str, Any]],
    min_eval_groups: int,
    max_dim: int,
    embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
) -> None:
    """Extract cached embeddings, evaluate with duplicate-aware split, and save new model."""
    eligible_players: List[str] = audit_report["eligible_players"]
    if len(eligible_players) < 2:
        raise ValueError(f"Only {len(eligible_players)} eligible player(s) found; need at least 2.")

    X, y_names, groups, _ = extract_embeddings_with_cache(
        records=records,
        eligible_players=eligible_players,
        max_dim=max_dim,
        batch_size=embed_batch_size,
    )
    del records
    gc.collect()

    # Merge any residual near-duplicate embeddings within each class before splitting
    groups, merged_emb_links = refine_embedding_duplicate_groups(X, y_names, groups)
    print(f"Embedding-level duplicate group refinement merged {merged_emb_links} extra links.")

    # Separate classes with >= min_eval_groups independent groups for reliable 80:20 evaluation
    groups_per_class: Dict[str, int] = {}
    for cls_name in np.unique(y_names):
        cls_groups = set(groups[y_names == cls_name])
        groups_per_class[str(cls_name)] = len(cls_groups)

    eval_eligible = sorted([c for c, g in groups_per_class.items() if g >= min_eval_groups])
    eval_excluded = sorted([c for c, g in groups_per_class.items() if g < min_eval_groups])

    if len(eval_eligible) < 2:
        raise ValueError("Not enough classes with independent image groups for stratified evaluation.")

    eval_mask = np.isin(y_names, eval_eligible)
    X_eval = X[eval_mask]
    y_eval_names = y_names[eval_mask]
    groups_eval = groups[eval_mask]

    eval_encoder = LabelEncoder()
    y_eval_enc = eval_encoder.fit_transform(y_eval_names)
    eval_class_names = list(eval_encoder.classes_)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf.split(X_eval, y_eval_enc, groups_eval))

    X_train, X_test = X_eval[train_idx], X_eval[test_idx]
    y_train, y_test = y_eval_enc[train_idx], y_eval_enc[test_idx]

    print(
        f"\nDuplicate-aware stratified group split: {len(X_train)} train / {len(X_test)} test "
        f"across {len(eval_class_names)} evaluated classes "
        f"({len(eval_excluded)} excluded from eval due to < {min_eval_groups} independent groups)."
    )

    eval_svm = SVC(
        kernel="linear",
        C=1.0,
        probability=True,
        class_weight="balanced",
        cache_size=64,
        random_state=42,
    )
    eval_svm.fit(X_train, y_train)

    y_pred = eval_svm.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    precision_w = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recall_w = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    precision_m = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    recall_m = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_m = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    # Derive the labels actually present in the test set to avoid a mismatch
    # when a rare class has no test samples in the stratified split.
    test_labels_present = sorted(set(y_test) | set(y_pred))
    test_class_names_present = [eval_class_names[i] for i in test_labels_present]
    per_class_report = classification_report(
        y_test,
        y_pred,
        labels=test_labels_present,
        target_names=test_class_names_present,
        output_dict=True,
        zero_division=0,
    )
    # Confusion matrix restricted to the same label set so shapes match
    cm = confusion_matrix(y_test, y_pred, labels=test_labels_present)

    unknown_cfg = calibrate_unknown_rejection(
        eval_svm=eval_svm,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        num_classes=len(eval_class_names),
    )

    train_samples_count = int(len(X_train))
    test_samples_count = int(len(X_test))
    del eval_svm, X_eval, X_train, X_test, y_eval_enc, y_train, y_test, y_pred, eval_mask
    gc.collect()

    # Train final SVM across all eligible distinct single-face embeddings
    final_encoder = LabelEncoder()
    y_all_enc = final_encoder.fit_transform(y_names)
    final_class_names = list(final_encoder.classes_)

    final_svm = SVC(
        kernel="linear",
        C=1.0,
        probability=True,
        class_weight="balanced",
        cache_size=64,
        random_state=42,
    )
    print(f"Training final SVM across {len(X)} embeddings and {len(final_class_names)} classes...")
    final_svm.fit(X, y_all_enc)
    final_centroids = compute_class_centroids(X, y_all_enc, len(final_class_names))

    metrics_payload = {
        "audit_summary": {
            "total_player_folders": audit_report["total_player_folders"],
            "eligible_player_classes_count": len(final_class_names),
            "final_embeddings_count": int(len(X)),
            "duplicate_images_removed": audit_report["duplicate_images_total"],
            "rejected_images_total": audit_report["rejected_images_total"],
            "excluded_players_count": audit_report["excluded_player_classes_count"],
            "excluded_from_eval_insufficient_groups": eval_excluded,
        },
        "eval_classes_count": len(eval_class_names),
        "train_samples": train_samples_count,
        "test_samples": test_samples_count,
        "final_model_total_samples": int(len(X)),
        "classes": final_class_names,
        "accuracy": accuracy,
        "precision_weighted": precision_w,
        "recall_weighted": recall_w,
        "f1_weighted": f1_w,
        "precision_macro": precision_m,
        "recall_macro": recall_m,
        "f1_macro": f1_m,
        "per_player_performance": {
            k: v
            for k, v in per_class_report.items()
            if k not in {"accuracy", "macro avg", "weighted avg"}
        },
        "confusion_matrix": cm.tolist(),
        "unknown_rejection_config": unknown_cfg,
    }

    model_bundle = {
        "classifier": final_svm,
        "label_encoder": final_encoder,
        "classes": final_class_names,
        "class_centroids": final_centroids,
        "unknown_rejection_config": unknown_cfg,
        "metrics": metrics_payload,
        "model_type": "all_players_facenet_svm_v1",
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, ALL_PLAYERS_MODEL_PATH)
    ALL_PLAYERS_METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\n=== New All-Players Model Saved (Original 10-Player Model Preserved) ===")
    print(f"New model   : {ALL_PLAYERS_MODEL_PATH}")
    print(f"New metrics : {ALL_PLAYERS_METRICS_PATH}")
    print(f"Test Acc    : {accuracy * 100:.2f}% | Weighted F1: {f1_w:.4f}")


def print_audit_summary(report: Dict[str, Any]) -> None:
    """Print a clear, plain-English audit report."""
    rb = report["rejected_breakdown"]
    wl = report["workload_estimate"]

    print("\n" + "=" * 68)
    print("DATASET FACE-QUALITY AUDIT REPORT")
    print("=" * 68)
    print(f"Total player folders scanned          : {report['total_player_folders']}")
    print(f"Total files scanned                   : {report['total_files_scanned']}")
    print(f"Minimum distinct faces for eligibility: {report['min_samples_per_class']}")
    print(f"Eligible player classes               : {report['eligible_player_classes_count']}")
    print(f"Excluded players (< min samples)      : {report['excluded_player_classes_count']}")
    print("-" * 68)
    print(f"Valid single-face images (raw)        : {report['valid_single_face_images_before_dedup']}")
    print(f"Duplicate / near-duplicate images     : {report['duplicate_images_total']} "
          f"(exact SHA-256: {report['duplicate_exact_sha256']}, near dHash: {report['duplicate_near_dhash']})")
    print(f"Distinct valid single-face images     : {report['distinct_valid_single_face_images']}")
    print(f"Eligible distinct images for training : {report['eligible_distinct_valid_images']}")
    print("-" * 68)
    print(f"Total rejected images                 : {report['rejected_images_total']}")
    print(f"  - Unreadable / corrupted            : {rb['unreadable_or_corrupted']}")
    print(f"  - No face detected (MTCNN)          : {rb['no_face_detected']}")
    print(f"  - Multiple faces detected (MTCNN)   : {rb['multiple_faces_detected']}")
    print(f"  - Detection errors                  : {rb['detection_errors']}")
    print("-" * 68)
    print(f"Potential name overlaps (not merged)  : {len(report['potential_name_overlaps_not_merged'])}")
    print(f"External folder counts                : {report['external_folder_image_counts']}")
    print("-" * 68)
    print(
        f"Estimated FaceNet embedding workload  : {wl['embeddings_to_extract_for_eligible']} images @ "
        f"{wl['measured_ms_per_embedding_cpu']} ms/img -> "
        f"~{wl['estimated_total_seconds_cpu_single_thread']}s "
        f"(~{wl['estimated_total_minutes_cpu_single_thread']} min on CPU)"
    )
    if report["excluded_players"]:
        print("\nExcluded Players:")
        for ex in report["excluded_players"]:
            print(
                f"  - {ex['player_id']}: {ex['distinct_valid_single_face']} distinct valid "
                f"(files={ex['total_files']}, unreadable={ex['rejected_unreadable']}, "
                f"no_face={ex['rejected_no_face']}, multi_face={ex['rejected_multiple_faces']}, "
                f"dups={ex['duplicates_removed']})"
            )
    print(f"\nFull JSON audit saved to: {AUDIT_REPORT_PATH}")
    print("=" * 68)


def main() -> None:
    """CLI entry point for dataset audit and all-players model training."""
    parser = argparse.ArgumentParser(
        description="Audit and train FaceNet + SVM across all eligible Indian cricket players."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--external-dir", type=Path, default=DEFAULT_EXTERNAL_DIR)
    parser.add_argument("--include-external", action="store_true")
    parser.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES_PER_CLASS)
    parser.add_argument("--min-eval-groups", type=int, default=DEFAULT_MIN_EVAL_GROUPS)
    parser.add_argument("--max-dim", type=int, default=DEFAULT_MAX_IMAGE_DIM)
    parser.add_argument("--dhash-threshold", type=int, default=DEFAULT_DHASH_THRESHOLD)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--embed-batch-size", type=int, default=DEFAULT_EMBED_BATCH_SIZE)
    parser.add_argument(
        "--verify-cache-only",
        action="store_true",
        help="Verify/migrate the embedding memmap cache without extracting or training.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run embedding extraction and SVM training after the audit. Omit to run audit only.",
    )
    args = parser.parse_args()

    # Safety check: verify original model stays untouched
    orig_exists = ORIGINAL_MODEL_PATH.is_file()
    print(f"Original 10-player model present: {orig_exists} ({ORIGINAL_MODEL_PATH})")

    audit_report, all_records = run_dataset_audit(
        raw_dir=args.raw_dir,
        external_dir=args.external_dir,
        include_external=args.include_external,
        min_samples=args.min_samples,
        max_dim=args.max_dim,
        dhash_threshold=args.dhash_threshold,
        workers=args.workers,
        batch_size=args.batch_size,
        skip_benchmark=(args.train or args.verify_cache_only),
    )
    print_audit_summary(audit_report)

    if args.verify_cache_only:
        extract_embeddings_with_cache(
            records=all_records,
            eligible_players=audit_report["eligible_players"],
            max_dim=args.max_dim,
            batch_size=args.embed_batch_size,
            verify_only=True,
        )
    elif args.train:
        train_all_players_pipeline(
            audit_report=audit_report,
            records=all_records,
            min_eval_groups=args.min_eval_groups,
            max_dim=args.max_dim,
            embed_batch_size=args.embed_batch_size,
        )
    else:
        print("\nAudit-only mode complete. Full model training was NOT started.")
        print("To run full training later: python train_all_players.py --train")


if __name__ == "__main__":
    main()
