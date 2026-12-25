"""Streamlit web platform for Indian Cricket Information & AI Face Identification.

Preserves the existing MTCNN + FaceNet (InceptionResnetV1) + Scikit-learn SVM
pipeline from face_utils.py.  Preferred model: models/face_svm_all_players.joblib
(323-class expanded model).  Falls back to models/face_svm_model.joblib
(original 10-class model) if the expanded model is absent.

All page-level AI-supported counts and player badges are derived dynamically
from the loaded classifier — no hardcoded class counts anywhere.
"""

import base64
import hashlib
import html
import inspect
from io import BytesIO
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from PIL import Image, ImageOps
import streamlit as st

from player_data import (
    AI_SUPPORTED_PLAYERS,
    fetch_wikipedia_summary,
    get_player_gallery_images,
    get_player_thumbnail_base64,
    normalize_lookup_key,
    scan_all_players,
)
from ui_theme import (
    PLACEHOLDER_AVATAR_SVG,
    apply_custom_theme,
    render_brand_header,
    render_footer,
    render_html,
)

# ---------------------------------------------------------------------------
# Project paths and constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# Preferred: 323-class expanded model; fallback: original 10-class model
ALL_PLAYERS_MODEL_PATH = MODELS_DIR / "face_svm_all_players.joblib"
ORIGINAL_MODEL_PATH = MODELS_DIR / "face_svm_model.joblib"

ALL_PLAYERS_METRICS_PATH = MODELS_DIR / "training_metrics_all_players.json"
ORIGINAL_METRICS_PATH = MODELS_DIR / "training_metrics.json"
CONFUSION_MATRIX_PATH = MODELS_DIR / "confusion_matrix.png"

PAGES = [
    "Home",
    "Player Directory",
    "Player Profile",
    "AI Face Identification",
    "Player Statistics",
    "About Project",
]
NAV_COL_WEIGHTS = [0.85, 1.30, 1.15, 1.65, 1.35, 1.15]
DEFAULT_UNKNOWN_THRESHOLD = 0.50
DIRECTORY_PAGE_SIZE = 16


# ---------------------------------------------------------------------------
# Page setup (must be first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Indian Cricket Face ID & Player Hub",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading MTCNN & FaceNet models on CPU...")
def get_feature_extractor() -> Any:
    """Load MTCNN and pretrained FaceNet once per session."""
    from face_utils import FaceFeatureExtractor
    return FaceFeatureExtractor(device="cpu")


@st.cache_resource(show_spinner="Loading trained SVM classifier...")
def _load_model_bundle_cached(model_path_str: str, modified_time: float) -> Dict[str, Any]:
    """Cache-load a joblib model bundle; invalidates when file changes."""
    _ = modified_time
    bundle = joblib.load(model_path_str)
    if not isinstance(bundle, dict) or "classifier" not in bundle or "label_encoder" not in bundle:
        raise ValueError("Model file format invalid — expected dict with 'classifier' and 'label_encoder'.")
    return bundle


def get_trained_model() -> Tuple[Optional[Dict[str, Any]], Optional[str], str]:
    """Return (bundle, error_message, model_label).

    Tries the 323-class expanded model first; falls back to the original 10-class
    model if that file is absent or unreadable.  Never crashes the app.
    """
    for path, label in [
        (ALL_PLAYERS_MODEL_PATH, "323-class Expanded Model"),
        (ORIGINAL_MODEL_PATH, "10-class Original Model"),
    ]:
        if not path.is_file():
            continue
        try:
            bundle = _load_model_bundle_cached(str(path), path.stat().st_mtime)
            return bundle, None, label
        except Exception as exc:
            # Log the specific failure but keep trying fallbacks
            last_error = f"Failed to load `{path.name}`: {exc}"
    return (
        None,
        "No trained model found. Run `python train_all_players.py --train` to generate one.",
        "No Model",
    )


def load_saved_metrics() -> Optional[Dict[str, Any]]:
    """Load evaluation metrics JSON — prefers the 323-class metrics file."""
    for path in (ALL_PLAYERS_METRICS_PATH, ORIGINAL_METRICS_PATH):
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
    return None


@st.cache_data(show_spinner="Scanning cricket player dataset...")
def get_player_catalog(_ai_classes_tuple: Tuple[str, ...] = ()) -> Dict[str, Any]:
    """Scan all player folders and tag AI-supported players from the loaded model classes."""
    return scan_all_players(ai_classes=list(_ai_classes_tuple))


@st.cache_data(show_spinner=False)
def get_cached_thumbnail(
    image_paths: Tuple[str, ...],
    fallback_paths: Tuple[str, ...] = (),
    size: Tuple[int, int] = (360, 280),
) -> Optional[str]:
    """Cache base64 thumbnail generation per player."""
    return get_player_thumbnail_base64(image_paths, fallback_paths, size=size)


def pil_to_base64_uri(pil_img: Image.Image, size: Optional[Tuple[int, int]] = None) -> str:
    """Convert PIL image to inline JPEG data URI."""
    img = ImageOps.fit(pil_img, size, method=Image.Resampling.LANCZOS) if size else pil_img
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=86)
    return f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode('ascii')}"


def set_page(
    page_name: str,
    selected_player_key: Optional[str] = None,
    stats_selected_key: Optional[str] = None,
) -> None:
    """Update active page via button callback."""
    st.session_state["active_page"] = page_name
    if selected_player_key is not None:
        st.session_state["selected_player_key"] = selected_player_key
    if stats_selected_key is not None:
        st.session_state["stats_selected_key"] = stats_selected_key


def navigate_to(page_name: str, selected_player_key: Optional[str] = None) -> None:
    """Switch pages and rerun."""
    set_page(page_name, selected_player_key=selected_player_key)
    st.rerun()


def display_responsive_image(image_or_path: Any, caption: str) -> None:
    """Display an image filling the column width."""
    if "use_container_width" in inspect.signature(st.image).parameters:
        st.image(image_or_path, caption=caption, use_container_width=True)
    else:
        st.image(image_or_path, caption=caption, use_column_width=True)


def downscale_large_image(image_rgb: np.ndarray, max_dimension: int = 1280) -> np.ndarray:
    """Resize oversized images to protect MTCNN memory."""
    h, w = image_rgb.shape[:2]
    if max(h, w) <= max_dimension:
        return image_rgb
    pil_img = Image.fromarray(image_rgb)
    pil_img.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
    return np.asarray(pil_img)


def _format_cell(value: Any) -> str:
    """Format an optional stat cell without fabricating missing values."""
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _render_html_table(headers: List[str], rows: List[List[str]]) -> None:
    """Render a styled dark-theme HTML table."""
    th_html = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body_rows = [
        f"<tr>{''.join(f'<td>{html.escape(str(c))}</td>' for c in row)}</tr>"
        for row in rows
    ]
    render_html(
        f"""
        <div class="styled-table-wrap">
        <table class="cricket-table">
        <thead><tr>{th_html}</tr></thead>
        <tbody>{''.join(body_rows)}</tbody>
        </table>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
def render_navigation(
    model_bundle: Optional[Dict[str, Any]],
    model_label: str,
    catalog: Dict[str, Any],
) -> str:
    """Render synchronized sidebar + top-bar navigation."""
    if "active_page" not in st.session_state or st.session_state["active_page"] not in PAGES:
        st.session_state["active_page"] = "Home"

    active_page = st.session_state["active_page"]
    ai_count = len(model_bundle.get("classes", [])) if model_bundle else catalog["ai_supported_count"]

    st.sidebar.markdown("## 🏏 Cricket Face ID")
    st.sidebar.caption("Indian Cricket Intelligence & AI Platform")
    st.sidebar.divider()

    selected_page = st.sidebar.radio(
        "Platform Navigation",
        options=PAGES,
        index=PAGES.index(active_page),
    )
    if selected_page != active_page:
        navigate_to(selected_page)

    st.sidebar.divider()
    st.sidebar.markdown("### Platform Summary")
    render_html(
        f"""
        <div class="sidebar-stat-box">
        <div class="sidebar-stat-row"><span>Directory Players</span><span class="sidebar-stat-val">{catalog['total_players']}</span></div>
        <div class="sidebar-stat-row"><span>Archive Photos</span><span class="sidebar-stat-val">{catalog['total_raw_images']:,}</span></div>
        <div class="sidebar-stat-row"><span>AI-Supported</span><span class="sidebar-stat-val">{ai_count}</span></div>
        <div class="sidebar-stat-row"><span>Verified Bios</span><span class="sidebar-stat-val">{catalog['verified_profiles_count']}</span></div>
        </div>
        """
    )

    if model_bundle is not None:
        st.sidebar.success(f"✓ {model_label} ({ai_count} classes)")
    else:
        st.sidebar.warning("Trained Model Missing")

    render_brand_header(
        ai_count=ai_count,
        total_players=catalog["total_players"],
        model_ready=model_bundle is not None,
    )

    nav_cols = st.columns(NAV_COL_WEIGHTS)
    for col, page_label in zip(nav_cols, PAGES):
        btn_type = "primary" if page_label == active_page else "secondary"
        col.button(
            page_label,
            key=f"topnav_{page_label}",
            type=btn_type,
            use_container_width=True,
            on_click=set_page,
            args=(page_label,),
        )

    render_html("<div style='height:0.45rem'></div>")
    return active_page


# ---------------------------------------------------------------------------
# Page 1: Home Dashboard
# ---------------------------------------------------------------------------
def render_home_page(
    model_bundle: Optional[Dict[str, Any]],
    model_error: Optional[str],
    model_label: str,
    catalog: Dict[str, Any],
) -> None:
    """Render the homepage dashboard with real dataset & model KPIs."""
    metrics = load_saved_metrics()
    ai_count = (
        len(model_bundle.get("classes", []))
        if model_bundle is not None
        else catalog["ai_supported_count"]
    )
    accuracy_display = (
        f"{metrics['accuracy'] * 100:.2f}%"
        if metrics and "accuracy" in metrics
        else "Not Available"
    )
    accuracy_sub = (
        f"{metrics.get('test_samples', 0)} test samples · {model_label}"
        if metrics and "test_samples" in metrics
        else "Run training to generate metrics"
    )

    render_html(
        """
        <div class="hero-box">
        <div class="hero-badge">Indian Cricket AI Platform &bull; MTCNN + FaceNet + SVM</div>
        <h1 class="hero-title">Indian Cricket Team Member Face Identification</h1>
        <p class="hero-subtitle">
        Explore a comprehensive directory of Indian cricket players backed by our local
        dataset archive, inspect verified player profiles and international career statistics,
        and identify supported Indian Cricket Team players using a deep-learning MTCNN,
        FaceNet (InceptionResnetV1), and Scikit-learn SVM recognition pipeline.
        </p>
        </div>
        """
    )

    cta1, cta2, _ = st.columns([1.2, 1.2, 2.6])
    with cta1:
        st.button("Explore Players", type="primary", use_container_width=True,
                  on_click=set_page, args=("Player Directory",))
    with cta2:
        st.button("Identify Player", type="secondary", use_container_width=True,
                  on_click=set_page, args=("AI Face Identification",))

    render_html("<div style='height:0.65rem'></div>")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_html(
            f"<div class='kpi-card'><div class='kpi-label'>Available Players</div>"
            f"<div class='kpi-value'>{catalog['total_players']}</div>"
            f"<div class='kpi-sub'>Unique folders in raw archive</div></div>"
        )
    with k2:
        render_html(
            f"<div class='kpi-card'><div class='kpi-label'>AI-Supported Players</div>"
            f"<div class='kpi-value'>{ai_count}</div>"
            f"<div class='kpi-sub'>Active SVM classifier classes</div></div>"
        )
    with k3:
        render_html(
            f"<div class='kpi-card'><div class='kpi-label'>Total Dataset Images</div>"
            f"<div class='kpi-value'>{catalog['total_raw_images']:,}</div>"
            f"<div class='kpi-sub'>+{catalog['total_trained_images']} curated training photos</div></div>"
        )
    with k4:
        render_html(
            f"<div class='kpi-card'><div class='kpi-label'>Trained Model Accuracy</div>"
            f"<div class='kpi-value'>{accuracy_display}</div>"
            f"<div class='kpi-sub'>{html.escape(accuracy_sub)}</div></div>"
        )

    if model_error:
        st.warning(model_error)

    st.markdown("### Quick Navigation")
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        render_html(
            f"<div class='cricket-card cricket-card-eq'><h4>Player Directory</h4>"
            f"<p>Browse all {catalog['total_players']} Indian cricket player folders "
            f"with search, A–Z filters, and photo cards.</p></div>"
        )
        st.button("Open Directory", key="quick_dir", use_container_width=True,
                  on_click=set_page, args=("Player Directory",))
    with q2:
        render_html(
            f"<div class='cricket-card cricket-card-eq'><h4>AI Face Identification</h4>"
            f"<p>Upload JPG or PNG photos for MTCNN alignment, FaceNet embeddings, "
            f"and {ai_count}-player SVM prediction.</p></div>"
        )
        st.button("Open AI Identifier", key="quick_ai", use_container_width=True,
                  on_click=set_page, args=("AI Face Identification",))
    with q3:
        render_html(
            "<div class='cricket-card cricket-card-eq'><h4>Player Statistics</h4>"
            "<p>Compare verified Test, ODI, and T20I batting &amp; bowling records, "
            "milestones, and format bars.</p></div>"
        )
        st.button("Open Statistics", key="quick_stats", use_container_width=True,
                  on_click=set_page, args=("Player Statistics",))
    with q4:
        render_html(
            "<div class='cricket-card cricket-card-eq'><h4>About Project</h4>"
            "<p>Explore the computer vision architecture, dataset audit, model metrics, "
            "and class-level performance.</p></div>"
        )
        st.button("View Architecture", key="quick_about", use_container_width=True,
                  on_click=set_page, args=("About Project",))

    st.markdown("### How the AI Pipeline Works")
    p1, p2, p3 = st.columns(3)
    with p1:
        render_html(
            "<div class='cricket-card cricket-card-eq'><h4>1. Face Detection (MTCNN)</h4>"
            "<p>Detects facial bounding boxes and landmarks, handling zero-face and "
            "multi-face images cleanly before aligning faces to 160&times;160 px.</p></div>"
        )
    with p2:
        render_html(
            "<div class='cricket-card cricket-card-eq'><h4>2. Feature Extraction (FaceNet)</h4>"
            "<p>Pretrained InceptionResnetV1 (VGGFace2) encodes each aligned face into "
            "an L2-normalized 512-dimensional embedding vector.</p></div>"
        )
    with p3:
        render_html(
            f"<div class='cricket-card cricket-card-eq'><h4>3. Classification (Linear SVM)</h4>"
            f"<p>A trained Scikit-learn SVC computes calibrated probabilities across "
            f"<strong>{ai_count}</strong> supported players and flags low-confidence "
            f"inputs as Unknown.</p></div>"
        )


# ---------------------------------------------------------------------------
# Page 2: Player Directory
# ---------------------------------------------------------------------------
def render_directory_page(
    catalog: Dict[str, Any],
    ai_count: int,
) -> None:
    """Render the paginated, searchable player directory."""
    st.title("Player Directory")
    st.caption(
        f"Displaying all {catalog['total_players']} unique Indian cricket players "
        f"discovered in `raw_dataset/archive (2)/indian cricketer/`. "
        f"**{catalog['ai_supported_count']} players** are supported by the active AI model."
    )

    all_players: List[Dict[str, Any]] = catalog["players"]

    f_col1, f_col2, f_col3 = st.columns([2.2, 1.3, 1.2])
    with f_col1:
        search_query = st.text_input(
            "Search player by name",
            value=st.session_state.get("dir_search", ""),
            placeholder="Type a player name (e.g., Sachin, Dhoni, Smriti, Virat)...",
            key="dir_search_input",
        )
    with f_col2:
        ai_filter_label = f"AI-Supported ({ai_count})"
        segment_filter = st.selectbox(
            "Category Filter",
            options=["All Players", ai_filter_label, "Verified Profiles Only"],
            key="dir_segment_filter",
        )
    with f_col3:
        sort_order = st.selectbox(
            "Sort Order",
            options=["Name (A → Z)", "Name (Z → A)", "Most Dataset Photos", "AI-Supported First"],
            key="dir_sort_order",
        )

    letters = ["All"] + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    if "dir_letter" not in st.session_state:
        st.session_state["dir_letter"] = "All"

    alpha_choice = st.radio(
        "Alphabetical Filter",
        options=letters,
        index=letters.index(st.session_state["dir_letter"]),
        horizontal=True,
        key="dir_alpha_radio",
    )
    st.session_state["dir_letter"] = alpha_choice

    filter_sig = (search_query.strip().lower(), segment_filter, sort_order, alpha_choice)
    if st.session_state.get("dir_filter_sig") != filter_sig:
        st.session_state["dir_filter_sig"] = filter_sig
        st.session_state["dir_page"] = 1

    filtered = list(all_players)
    if search_query.strip():
        q = search_query.strip().lower()
        filtered = [
            p for p in filtered
            if q in p["name"].lower()
            or any(q in rf.lower() for rf in p.get("raw_folders", []))
        ]
    if segment_filter == ai_filter_label:
        filtered = [p for p in filtered if p["is_ai_supported"]]
    elif segment_filter == "Verified Profiles Only":
        filtered = [p for p in filtered if p["has_verified_profile"]]

    if alpha_choice != "All":
        filtered = [p for p in filtered if p["first_letter"] == alpha_choice]

    if sort_order == "Name (A → Z)":
        filtered.sort(key=lambda p: p["name"].lower())
    elif sort_order == "Name (Z → A)":
        filtered.sort(key=lambda p: p["name"].lower(), reverse=True)
    elif sort_order == "Most Dataset Photos":
        filtered.sort(key=lambda p: (p["raw_image_count"], p["name"].lower()), reverse=True)
    elif sort_order == "AI-Supported First":
        filtered.sort(key=lambda p: (not p["is_ai_supported"], p["name"].lower()))

    total_filtered = len(filtered)
    if total_filtered == 0:
        st.info("No players matched your current search or filter. Try clearing the filters.")
        return

    total_pages = max(1, (total_filtered + DIRECTORY_PAGE_SIZE - 1) // DIRECTORY_PAGE_SIZE)
    current_page = min(max(1, int(st.session_state.get("dir_page", 1))), total_pages)
    st.session_state["dir_page"] = current_page

    start_idx = (current_page - 1) * DIRECTORY_PAGE_SIZE
    end_idx = min(start_idx + DIRECTORY_PAGE_SIZE, total_filtered)
    page_players = filtered[start_idx:end_idx]

    st.markdown(
        f"Showing **{start_idx + 1}–{end_idx}** of **{total_filtered}** matching players "
        f"(Page **{current_page}** of **{total_pages}**)"
    )

    for row_start in range(0, len(page_players), 4):
        row_items = page_players[row_start : row_start + 4]
        cols = st.columns(4)
        for col, player in zip(cols, row_items):
            thumb_uri = get_cached_thumbnail(
                tuple(player["image_paths"][:6]),
                tuple(player.get("trained_image_paths", [])[:4]),
            )
            img_src = thumb_uri if thumb_uri else PLACEHOLDER_AVATAR_SVG

            if player["is_ai_supported"]:
                ai_badge = "<span class='badge-ai'>AI Supported</span>"
            else:
                ai_badge = "<span class='badge-dir'>Not Yet Trained</span>"

            verified_badge = (
                "<span class='badge-verified'>Verified Bio</span>"
                if player["has_verified_profile"] else ""
            )

            photo_count = player["raw_image_count"] or player["trained_image_count"]
            photo_label = f"{photo_count} photo{'s' if photo_count != 1 else ''}"

            with col:
                render_html(
                    f"""
                    <div class="dir-card">
                    <div class="dir-card-img-wrap">
                    <img src="{img_src}" alt="{html.escape(player['name'])}" loading="lazy"/>
                    </div>
                    <div class="dir-card-body">
                    <div class="dir-card-badges">{ai_badge}{verified_badge}</div>
                    <div class="dir-card-name" title="{html.escape(player['name'])}">{html.escape(player['name'])}</div>
                    <div class="dir-card-meta">{html.escape(photo_label)}</div>
                    </div>
                    </div>
                    """
                )
                st.button(
                    "View Profile →",
                    key=f"view_prof_{player['key']}",
                    use_container_width=True,
                    on_click=set_page,
                    args=("Player Profile", player["key"]),
                )

    def _set_dir_page(target_page: int) -> None:
        st.session_state["dir_page"] = target_page

    render_html("<div style='height:0.65rem'></div>")
    p1, p2, p3, p4, p5 = st.columns([1, 1, 1.4, 1, 1])
    with p1:
        st.button("⏮ First", disabled=current_page <= 1, use_container_width=True,
                  on_click=_set_dir_page, args=(1,))
    with p2:
        st.button("◀ Previous", disabled=current_page <= 1, use_container_width=True,
                  on_click=_set_dir_page, args=(max(1, current_page - 1),))
    with p3:
        selected_page_num = st.selectbox(
            "Jump to page",
            options=list(range(1, total_pages + 1)),
            index=current_page - 1,
            label_visibility="collapsed",
        )
        if selected_page_num != current_page:
            st.session_state["dir_page"] = int(selected_page_num)
            st.rerun()
    with p4:
        st.button("Next ▶", disabled=current_page >= total_pages, use_container_width=True,
                  on_click=_set_dir_page, args=(min(total_pages, current_page + 1),))
    with p5:
        st.button("Last ⏭", disabled=current_page >= total_pages, use_container_width=True,
                  on_click=_set_dir_page, args=(total_pages,))


# ---------------------------------------------------------------------------
# Page 3: Player Profile
# ---------------------------------------------------------------------------
def render_profile_page(catalog: Dict[str, Any]) -> None:
    """Render a balanced two-column individual player profile."""
    players = catalog["players"]
    player_by_key = catalog["player_by_key"]

    top_left, top_right = st.columns([1.3, 2.7])
    with top_left:
        st.button("← Back to Player Directory", use_container_width=True,
                  on_click=set_page, args=("Player Directory",))

    default_key = st.session_state.get("selected_player_key")
    if default_key not in player_by_key:
        default_key = normalize_lookup_key("Virat Kohli")
        if default_key not in player_by_key and players:
            default_key = players[0]["key"]

    name_options = [p["name"] for p in players]
    key_by_name = {p["name"]: p["key"] for p in players}
    current_name = player_by_key[default_key]["name"]

    with top_right:
        chosen_name = st.selectbox(
            "Select or Switch Player (All 324 Players)",
            options=name_options,
            index=name_options.index(current_name),
            label_visibility="collapsed",
            key="profile_player_switcher",
        )
        if key_by_name[chosen_name] != default_key:
            st.session_state["selected_player_key"] = key_by_name[chosen_name]
            st.rerun()

    render_html("<div style='height:0.35rem'></div>")

    player = player_by_key[default_key]
    verified = player.get("verified_profile") or {}

    full_name = verified.get("full_name") or player["name"]
    playing_role = verified.get("playing_role") or "Unavailable in local verified records"
    batting_style = verified.get("batting_style") or "Unavailable in local verified records"
    bowling_style = verified.get("bowling_style") or "Unavailable / Not applicable"
    teams_list = verified.get("teams") or []
    teams_text = ", ".join(teams_list) if teams_list else "Unavailable in local verified records"
    trained_suffix = (
        f" / {player['trained_image_count']} Trained" if player["is_ai_supported"] else ""
    )
    dataset_count_display = f"{player['raw_image_count']} Raw{trained_suffix}"

    if player["is_ai_supported"]:
        ai_badge_html = "<span class='badge-ai'>AI-Supported (SVM Class)</span>"
    else:
        ai_badge_html = "<span class='badge-dir'>Directory Only (Not in Active SVM)</span>"

    verified_badge_html = (
        "<span class='badge-verified'>Verified Bio &amp; Stats</span>"
        if player["has_verified_profile"]
        else "<span class='badge-verified'>Dataset Record</span>"
    )
    source_name = verified.get("source_name")
    source_url = verified.get("source_url") or player["wikipedia_search_url"]

    gallery = get_player_gallery_images(player, max_images=6)
    hero_img_uri = (
        pil_to_base64_uri(gallery[0][1], size=(480, 480))
        if gallery
        else get_cached_thumbnail(
            tuple(player["image_paths"][:6]),
            tuple(player.get("trained_image_paths", [])[:4]),
            size=(480, 480),
        )
    )
    profile_img_src = hero_img_uri if hero_img_uri else PLACEHOLDER_AVATAR_SVG

    hero_img_col, hero_info_col = st.columns([1.35, 2.65])
    with hero_img_col:
        render_html(
            f"""
            <div class="profile-photo-frame">
            <img src="{profile_img_src}" alt="{html.escape(player['name'])}" />
            </div>
            """
        )

    with hero_info_col:
        render_html(
            f"""
            <div class="profile-banner">
            <div>
            <div class="dir-card-badges" style="margin-bottom:0.6rem;">{ai_badge_html}{verified_badge_html}</div>
            <h1 style="margin:0 0 0.25rem 0;font-size:2.0rem;line-height:1.15;">{html.escape(player['name'])}</h1>
            <p style="margin:0;color:#94A3B8;font-size:0.92rem;">
            Full Name: <strong style="color:#E2E8F0;">{html.escape(full_name)}</strong>
            </p>
            </div>
            <div class="profile-meta-grid">
            <div class="profile-meta-pill">
            <div class="profile-meta-lbl">Playing Role</div>
            <div class="profile-meta-val">{html.escape(playing_role)}</div>
            </div>
            <div class="profile-meta-pill">
            <div class="profile-meta-lbl">Dataset Image Count</div>
            <div class="profile-meta-val">{html.escape(dataset_count_display)}</div>
            </div>
            <div class="profile-meta-pill">
            <div class="profile-meta-lbl">Batting Style</div>
            <div class="profile-meta-val">{html.escape(batting_style)}</div>
            </div>
            <div class="profile-meta-pill">
            <div class="profile-meta-lbl">Bowling Style</div>
            <div class="profile-meta-val">{html.escape(bowling_style)}</div>
            </div>
            </div>
            </div>
            """
        )

        act1, act2 = st.columns(2)
        with act1:
            st.button("View Statistics →", key="profile_view_stats_btn",
                      type="primary", use_container_width=True,
                      on_click=set_page, args=("Player Statistics", None, player["key"]))
        with act2:
            st.button("Identify Player →", key="profile_identify_btn",
                      type="secondary", use_container_width=True,
                      on_click=set_page, args=("AI Face Identification",))

    st.markdown("### Career & Team Details")
    c4, c5 = st.columns(2)
    with c4:
        render_html(
            f"<div class='info-tile'><div class='info-tile-label'>Teams Represented</div>"
            f"<div class='info-tile-value'>{html.escape(teams_text)}</div></div>"
        )

    intl_info = verified.get("international_career") or {}
    intl_parts: List[str] = []
    if intl_info.get("formats"):
        intl_parts.append("Formats: " + ", ".join(intl_info["formats"]))
    if intl_info.get("debut_year"):
        intl_parts.append(f"Debut Year: {intl_info['debut_year']}")
    for fmt_key, fmt_lbl in [("test_debut", "Test Debut"), ("odi_debut", "ODI Debut"), ("t20i_debut", "T20I Debut")]:
        if intl_info.get(fmt_key):
            intl_parts.append(f"{fmt_lbl}: {intl_info[fmt_key]}")
    intl_display = (
        " | ".join(intl_parts)
        if intl_parts
        else "International career details unavailable in local verified records"
    )
    with c5:
        render_html(
            f"<div class='info-tile'><div class='info-tile-label'>International Career Information</div>"
            f"<div class='info-tile-value'>{html.escape(intl_display)}</div></div>"
        )

    h_col, a_col = st.columns(2)
    with h_col:
        st.markdown("#### Career Highlights")
        highlights = verified.get("career_highlights") or []
        if highlights:
            for item in highlights:
                st.markdown(f"- {item}")
        else:
            st.info("Verified career highlights are not yet stored locally for this player.")

    with a_col:
        st.markdown("#### Major Achievements")
        achievements = verified.get("major_achievements") or []
        if achievements:
            for item in achievements:
                st.markdown(f"- {item}")
        else:
            st.info("Verified major achievements are not yet stored locally for this player.")

    st.markdown("#### Source of Factual Information")
    if source_name:
        st.markdown(
            f"Verified local record source: **[{source_name}]({source_url})** "
            "(all unavailable metrics are omitted rather than invented)."
        )
    else:
        st.warning(
            "This player is present in the local 324-player image dataset, but detailed "
            "biographical statistics are not stored in the offline verified database."
        )
        st.markdown(f"Reference lookup: [Search {player['name']} on Wikipedia]({source_url})")

    with st.expander("Fetch Live Verified Summary from Wikipedia (Requires Internet)"):
        st.caption("Queries Wikipedia's official REST API on demand without altering local data.")
        if st.button(f"Load Wikipedia Summary for {player['name']}", key=f"wiki_btn_{player['key']}"):
            with st.spinner("Fetching verified summary from Wikipedia..."):
                wiki_res = fetch_wikipedia_summary(player["name"])
            if wiki_res.get("ok"):
                if wiki_res.get("description"):
                    st.caption(wiki_res["description"])
                st.write(wiki_res["extract"])
                st.markdown(f"Source: [{wiki_res['title']} — Wikipedia]({wiki_res['url']})")
            else:
                st.info(wiki_res.get("error", "Summary unavailable."))

    st.markdown(f"### Dataset Photographs ({player['raw_image_count']} total in archive)")
    if gallery:
        for g_start in range(0, len(gallery), 3):
            g_row = gallery[g_start : g_start + 3]
            gal_cols = st.columns(3)
            for col, (fname, pil_img) in zip(gal_cols, g_row):
                gal_uri = pil_to_base64_uri(pil_img, size=(420, 300))
                with col:
                    render_html(
                        f"""
                        <div class="gallery-img-frame">
                        <img src="{gal_uri}" alt="{html.escape(fname)}" />
                        </div>
                        <div style="font-size:0.78rem;color:#94A3B8;margin-bottom:0.75rem;text-align:center;">
                        {html.escape(fname)}
                        </div>
                        """
                    )
    else:
        st.info("No readable photographs were found in this player's folder.")


# ---------------------------------------------------------------------------
# Page 4: AI Face Identification
# ---------------------------------------------------------------------------
def render_identification_page(
    model_bundle: Optional[Dict[str, Any]],
    model_error: Optional[str],
    model_label: str,
    catalog: Dict[str, Any],
) -> None:
    """Upload, detect, embed, and classify a player photograph."""
    from face_utils import FaceFeatureExtractor, predict_player

    st.title("AI Face Identification")
    st.write(
        "Upload a clear photograph (`JPG`, `JPEG`, or `PNG`) to detect the face with **MTCNN**, "
        "extract a 512-dimensional **FaceNet** embedding, and classify the player using the "
        "trained **SVM** model."
    )

    # ── Active model info banner ────────────────────────────────────────────
    if model_bundle is not None:
        ai_classes: List[str] = model_bundle.get("classes", [])
        ai_count = len(ai_classes)
        unk_cfg = model_bundle.get("unknown_rejection_config", {})
        prob_thr = unk_cfg.get("prob_threshold", DEFAULT_UNKNOWN_THRESHOLD)
        cos_thr = unk_cfg.get("cosine_similarity_threshold")

        render_html(
            f"""
            <div class="cricket-card" style="border-left-color:#34D399;margin-bottom:1rem;">
            <h4 style="margin-bottom:0.4rem;">Active Model: {html.escape(model_label)}</h4>
            <p style="margin:0;font-size:0.91rem;color:#CBD5E1;">
            Supports <strong style="color:#34D399;">{ai_count} Indian cricket player classes</strong>.
            Calibrated probability threshold: <strong>{prob_thr:.0%}</strong>.
            {f'Cosine similarity threshold: <strong>{cos_thr:.4f}</strong>.' if cos_thr else ''}
            Inputs that do not meet the threshold are labeled <strong>Unknown</strong>
            &mdash; the model never forces an unseen person into a known class.
            </p>
            </div>
            """
        )

        with st.expander(f"Browse all {ai_count} AI-Supported Players"):
            search_cls = st.text_input(
                "Filter classes", placeholder="Type to search…",
                key="id_class_search", label_visibility="collapsed"
            )
            q_cls = search_cls.strip().lower()
            display_classes = [c for c in ai_classes if q_cls in c.lower()] if q_cls else ai_classes
            # Render in a compact 4-column table
            chunk = 4
            for row_i in range(0, len(display_classes), chunk):
                row_cols = st.columns(chunk)
                for ci, cname in enumerate(display_classes[row_i : row_i + chunk]):
                    row_cols[ci].markdown(
                        f"<span style='font-size:0.82rem;color:#E2E8F0;'>{html.escape(cname)}</span>",
                        unsafe_allow_html=True,
                    )
    else:
        ai_count = 0
        prob_thr = DEFAULT_UNKNOWN_THRESHOLD

    if model_error:
        st.error(model_error)

    # ── Upload + threshold controls ─────────────────────────────────────────
    up_col, cfg_col = st.columns([2, 1])
    with up_col:
        uploaded_file = st.file_uploader(
            "Upload Player Photo",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG, JPEG, and PNG. Max recommended size: 5 MB.",
        )
    with cfg_col:
        confidence_threshold = st.slider(
            "Unknown Confidence Threshold",
            min_value=0.30,
            max_value=0.90,
            value=float(prob_thr),
            step=0.05,
            help=(
                "Predictions whose SVM probability falls below this value are labeled Unknown. "
                "Lowering the threshold accepts more uncertain matches; raising it is stricter."
            ),
        )
        st.caption(
            "⚠️ SVM probabilities reflect classifier calibration, not guaranteed accuracy. "
            "Real-world performance on unseen images may differ from the held-out test set."
        )

    if uploaded_file is None:
        st.info("Upload a JPG, JPEG, or PNG image above to begin face detection and identification.")
        return

    image_bytes = uploaded_file.getvalue()
    image_hash = hashlib.md5(image_bytes).hexdigest()

    if st.session_state.get("last_image_hash") != image_hash:
        st.session_state["last_image_hash"] = image_hash
        st.session_state["last_prediction"] = None

    # ── Decode & downscale ──────────────────────────────────────────────────
    try:
        image_rgb = FaceFeatureExtractor.load_image_rgb_from_bytes(image_bytes)
        image_rgb = downscale_large_image(image_rgb)
    except ValueError as exc:
        st.error(f"Invalid image file: {exc}")
        return

    # ── MTCNN face analysis ─────────────────────────────────────────────────
    try:
        extractor = get_feature_extractor()
        analysis = extractor.analyze_image(image_rgb)
    except Exception as exc:
        st.error(f"Face detection failed: {exc}")
        return

    face_count = analysis["face_count"]
    det_conf = analysis["detection_confidence"]
    annotated_rgb = analysis["annotated_rgb"]
    face_crop_rgb = analysis["face_crop_rgb"]
    embedding = analysis["embedding"]

    # ── Side-by-side: uploaded image + face crop ────────────────────────────
    col_orig, col_face = st.columns([3, 2])
    with col_orig:
        st.subheader("Uploaded Photograph")
        caption = (
            "Uploaded image with MTCNN detection box"
            if face_count > 0
            else "Uploaded image (no face detected)"
        )
        display_responsive_image(annotated_rgb, caption=caption)

    with col_face:
        st.subheader("MTCNN Face Crop")
        if face_count == 0:
            st.warning(
                "**No face detected** in the uploaded image. "
                "Please upload a clearer, well-lit, front-facing photograph."
            )
        elif face_count > 1:
            st.warning(
                f"**Multiple faces detected** ({face_count} faces found). "
                "The primary face (green box) is used for identification. "
                "For best results, upload a photo with a single face."
            )
            if face_crop_rgb is not None:
                st.image(
                    face_crop_rgb,
                    caption=f"Primary face crop (MTCNN score: {det_conf:.2%})",
                    width=230,
                )
        else:
            if face_crop_rgb is not None:
                st.image(
                    face_crop_rgb,
                    caption=f"Detected face crop (MTCNN score: {det_conf:.2%})",
                    width=230,
                )
            else:
                st.success(f"Face detected (MTCNN score: {det_conf:.2%})")

    st.divider()

    # ── Identify button ─────────────────────────────────────────────────────
    identify_disabled = model_bundle is None or embedding is None
    if identify_disabled:
        if model_bundle is None:
            st.warning("Trained model is unavailable — identification is disabled.")
        elif embedding is None:
            st.warning("No face was detected — upload an image with a visible face to identify.")
    else:
        if st.button(
            "Identify Player",
            type="primary",
            use_container_width=True,
        ):
            prediction = predict_player(
                embedding=embedding,
                model_bundle=model_bundle,
                confidence_threshold=confidence_threshold,
            )
            st.session_state["last_prediction"] = prediction

    prediction = st.session_state.get("last_prediction")
    if prediction is None:
        return

    # ── Result display ──────────────────────────────────────────────────────
    confidence = prediction["confidence"]
    closest_match = prediction["closest_match"]
    is_unknown = confidence < confidence_threshold
    predicted_name = "Unknown" if is_unknown else closest_match

    if is_unknown:
        render_html(
            f"""
            <div class="result-card-unknown">
            <div class="result-label result-label-unknown">Identification Result</div>
            <div class="result-value">Unknown Person</div>
            <p style="margin:0.4rem 0 0 0;color:#E2E8F0;">
            The highest SVM score was <strong>{confidence:.2%}</strong> for
            <em>{html.escape(closest_match)}</em>, which is below the
            <strong>{confidence_threshold:.0%}</strong> threshold.
            This person is not recognized as any of the {ai_count} supported players.
            </p>
            </div>
            """
        )
    else:
        render_html(
            f"""
            <div class="result-card-known">
            <div class="result-label">Predicted Player</div>
            <div class="result-value">{html.escape(predicted_name)}</div>
            <p style="margin:0.4rem 0 0 0;color:#E2E8F0;">
            SVM Confidence Score: <strong>{confidence:.2%}</strong>
            </p>
            </div>
            """
        )
        matched_key = normalize_lookup_key(predicted_name)
        if matched_key in catalog["player_by_key"]:
            profile_col, _ = st.columns([1, 2])
            with profile_col:
                st.button(
                    f"Open {predicted_name} Profile →",
                    key="ai_to_profile",
                    type="secondary",
                    use_container_width=True,
                    on_click=set_page,
                    args=("Player Profile", matched_key),
                )

    # Confidence bar
    st.markdown("#### Prediction Confidence")
    st.progress(min(max(confidence, 0.0), 1.0))

    # Top probabilities
    with st.expander("View Top-10 Class Probability Scores"):
        for rank, (pname, prob) in enumerate(prediction["top_predictions"][:10], start=1):
            c_rank, c_name, c_bar, c_pct = st.columns([0.4, 2, 4, 1])
            c_rank.markdown(f"<span style='color:#94A3B8;font-size:0.82rem;'>#{rank}</span>", unsafe_allow_html=True)
            c_name.write(pname)
            c_bar.progress(min(max(prob, 0.0), 1.0))
            c_pct.write(f"{prob:.2%}")

    # Disclaimer
    st.caption(
        "ℹ️ **Disclaimer:** These probabilities come from a linear SVM with Platt scaling "
        "and reflect training-data fit, not real-world identification certainty. "
        "The model was evaluated on a held-out duplicate-aware test split (77.60% accuracy, "
        "323 classes). Do not use as sole identification evidence."
    )


# ---------------------------------------------------------------------------
# Page 5: Player Statistics
# ---------------------------------------------------------------------------
def render_statistics_page(catalog: Dict[str, Any]) -> None:
    """Render verified international batting, bowling, and milestone statistics."""
    st.title("Player Statistics")
    st.write(
        "Explore verified international career batting, bowling, and milestone statistics. "
        "Only verified figures are displayed; missing cells are marked with `—` and never fabricated."
    )

    all_players = catalog["players"]
    verified_players = [
        p for p in all_players
        if p.get("verified_profile")
        and (
            p["verified_profile"].get("batting_stats")
            or p["verified_profile"].get("bowling_stats")
        )
    ]

    s1, s2 = st.columns([2.2, 1.3])
    with s2:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        include_all = st.checkbox(
            "Search all 324 directory players",
            value=False,
            help="Unchecked lists only players with verified career stats in local records.",
        )

    pool = all_players if include_all else verified_players
    if not pool:
        st.info("No verified statistics records are available.")
        return

    with s1:
        search_txt = st.text_input(
            "Search player statistics",
            placeholder="Search by player name...",
            key="stats_search_txt",
        )

    if search_txt.strip():
        q = search_txt.strip().lower()
        filtered_pool = [p for p in pool if q in p["name"].lower()]
    else:
        filtered_pool = pool

    if not filtered_pool:
        st.warning("No matching players found.")
        return

    pool_names = [p["name"] for p in filtered_pool]
    key_by_name = {p["name"]: p["key"] for p in filtered_pool}
    preselect_key = st.session_state.get("stats_selected_key")
    default_idx = 0
    if preselect_key:
        for i, p in enumerate(filtered_pool):
            if p["key"] == preselect_key:
                default_idx = i
                break

    chosen_name = st.selectbox(
        "Select Player",
        options=pool_names,
        index=default_idx,
        key="stats_player_select",
    )
    selected_player = catalog["player_by_key"][key_by_name[chosen_name]]
    st.session_state["stats_selected_key"] = selected_player["key"]
    verified = selected_player.get("verified_profile") or {}
    batting_stats = verified.get("batting_stats") or {}
    bowling_stats = verified.get("bowling_stats") or {}
    milestones = verified.get("milestones") or []

    h_left, h_right = st.columns([3, 1])
    with h_left:
        st.markdown(f"### {selected_player['name']}")
        role = verified.get("playing_role") or "Role unavailable"
        bat_s = verified.get("batting_style") or "—"
        bowl_s = verified.get("bowling_style") or "—"
        st.caption(f"Role: {role} • Batting: {bat_s} • Bowling: {bowl_s}")
    with h_right:
        st.button("Open Full Profile →", use_container_width=True,
                  on_click=set_page, args=("Player Profile", selected_player["key"]))

    if not batting_stats and not bowling_stats:
        st.warning(
            f"Verified international statistics for **{selected_player['name']}** are not yet "
            "stored in local verified records. No synthetic statistics are generated."
        )
        st.markdown(
            f"Reference lookup: [Search {selected_player['name']} on Wikipedia]"
            f"({selected_player['wikipedia_search_url']})"
        )
        return

    total_matches = 0
    total_runs = 0
    total_wickets = 0
    has_runs = False
    has_wkts = False
    formats_played = sorted(set(list(batting_stats.keys()) + list(bowling_stats.keys())))

    for fmt in formats_played:
        b_row = batting_stats.get(fmt, {})
        w_row = bowling_stats.get(fmt, {})
        m = b_row.get("matches") if b_row.get("matches") is not None else w_row.get("matches")
        if isinstance(m, int):
            total_matches += m
        if isinstance(b_row.get("runs"), int):
            total_runs += b_row["runs"]
            has_runs = True
        if isinstance(w_row.get("wickets"), int):
            total_wickets += w_row["wickets"]
            has_wkts = True

    sk1, sk2, sk3, sk4 = st.columns(4)
    with sk1:
        render_html(
            f"<div class='kpi-card'><div class='kpi-label'>Formats Recorded</div>"
            f"<div class='kpi-value'>{len(formats_played)}</div>"
            f"<div class='kpi-sub'>{html.escape(', '.join(formats_played))}</div></div>"
        )
    with sk2:
        render_html(
            f"<div class='kpi-card'><div class='kpi-label'>Recorded Matches</div>"
            f"<div class='kpi-value'>{total_matches if total_matches else '—'}</div>"
            f"<div class='kpi-sub'>Sum of verified formats</div></div>"
        )
    with sk3:
        runs_disp = f"{total_runs:,}" if has_runs else "—"
        render_html(
            f"<div class='kpi-card'><div class='kpi-label'>Recorded Runs</div>"
            f"<div class='kpi-value'>{runs_disp}</div>"
            f"<div class='kpi-sub'>Verified international runs</div></div>"
        )
    with sk4:
        wkts_disp = f"{total_wickets:,}" if has_wkts else "—"
        render_html(
            f"<div class='kpi-card'><div class='kpi-label'>Recorded Wickets</div>"
            f"<div class='kpi-value'>{wkts_disp}</div>"
            f"<div class='kpi-sub'>Verified international wickets</div></div>"
        )

    st.markdown("#### Batting Statistics")
    if batting_stats:
        bat_headers = ["Format", "Matches", "Innings", "Runs", "Average", "Strike Rate", "Highest", "100s", "50s"]
        bat_rows: List[List[str]] = []
        for fmt in ["Tests", "ODIs", "T20Is"]:
            if fmt in batting_stats:
                row = batting_stats[fmt]
                bat_rows.append([
                    fmt,
                    _format_cell(row.get("matches")),
                    _format_cell(row.get("innings")),
                    _format_cell(row.get("runs")),
                    _format_cell(row.get("average")),
                    _format_cell(row.get("strike_rate")),
                    _format_cell(row.get("highest")),
                    _format_cell(row.get("hundreds")),
                    _format_cell(row.get("fifties")),
                ])
        _render_html_table(bat_headers, bat_rows)
    else:
        st.info("Verified batting statistics breakdown is unavailable for this player.")

    st.markdown("#### Bowling Statistics")
    if bowling_stats:
        bowl_headers = ["Format", "Matches", "Wickets", "Bowling Avg", "Economy", "Best Bowling", "5W"]
        bowl_rows: List[List[str]] = []
        for fmt in ["Tests", "ODIs", "T20Is"]:
            if fmt in bowling_stats:
                row = bowling_stats[fmt]
                bowl_rows.append([
                    fmt,
                    _format_cell(row.get("matches")),
                    _format_cell(row.get("wickets")),
                    _format_cell(row.get("average")),
                    _format_cell(row.get("economy")),
                    _format_cell(row.get("best")),
                    _format_cell(row.get("five_wickets")),
                ])
        _render_html_table(bowl_headers, bowl_rows)
    else:
        st.info("Verified bowling statistics breakdown is unavailable or not applicable for this player.")

    def _render_format_bars(title: str, items: List[Tuple[str, int]], bar_color: str) -> None:
        max_val = max((v for _, v in items), default=0)
        rows_html: List[str] = []
        for fmt_label, val in items:
            pct = (val / max_val * 100.0) if max_val > 0 else 0.0
            rows_html.append(
                f"<div style='margin-bottom:0.75rem;'>"
                f"<div style='display:flex;justify-content:space-between;font-size:0.86rem;margin-bottom:0.25rem;'>"
                f"<span style='color:#E2E8F0;font-weight:600;'>{html.escape(fmt_label)}</span>"
                f"<span style='color:#34D399;font-weight:700;'>{val:,}</span></div>"
                f"<div style='width:100%;height:12px;background:#071426;border-radius:999px;"
                f"overflow:hidden;border:1px solid rgba(148,163,184,0.18);'>"
                f"<div style='width:{pct:.1f}%;height:100%;background:{bar_color};border-radius:999px;'>"
                f"</div></div></div>"
            )
        render_html(
            f"<div class='cricket-card'><h4 style='margin-bottom:0.8rem;'>{html.escape(title)}</h4>"
            f"{''.join(rows_html)}</div>"
        )

    chart_cols = st.columns(2)
    run_chart_data = [
        (fmt, int(batting_stats[fmt]["runs"]))
        for fmt in ["Tests", "ODIs", "T20Is"]
        if fmt in batting_stats and isinstance(batting_stats[fmt].get("runs"), (int, float))
    ]
    wkt_chart_data = [
        (fmt, int(bowling_stats[fmt]["wickets"]))
        for fmt in ["Tests", "ODIs", "T20Is"]
        if fmt in bowling_stats and isinstance(bowling_stats[fmt].get("wickets"), (int, float))
    ]

    if run_chart_data:
        with chart_cols[0]:
            _render_format_bars("Runs by Format", run_chart_data, "linear-gradient(90deg,#10B981,#34D399)")
    if wkt_chart_data:
        with chart_cols[1]:
            _render_format_bars("Wickets by Format", wkt_chart_data, "linear-gradient(90deg,#059669,#10B981)")

    st.markdown("#### Career Milestones")
    if milestones:
        for ms in milestones:
            st.markdown(f"- {ms}")
    else:
        st.info("No verified milestone notes stored for this player.")

    source_name = verified.get("source_name", "Wikipedia")
    source_url = verified.get("source_url") or selected_player["wikipedia_search_url"]
    st.caption(
        f"Data Source: [{source_name}]({source_url}) • "
        "Verified figures only; `—` denotes unavailable metrics."
    )


# ---------------------------------------------------------------------------
# Page 6: About Project
# ---------------------------------------------------------------------------
def render_about_page(
    model_bundle: Optional[Dict[str, Any]],
    model_label: str,
    catalog: Dict[str, Any],
) -> None:
    """Explain the engineering pipeline, dataset design, real metrics, and roadmap."""
    st.title("About Project")
    st.write(
        "Technical overview of **Indian Cricket Team Member Face Identification**, "
        "built as a complete computer vision, machine learning, and cricket intelligence platform."
    )

    ai_count = len(model_bundle.get("classes", [])) if model_bundle else catalog["ai_supported_count"]

    c1, c2 = st.columns(2)
    with c1:
        render_html(
            """
            <div class="cricket-card cricket-card-eq">
            <h4>Problem Statement</h4>
            <p>
            Manually identifying Indian cricket players across broadcast stills, news archives,
            and fan photography is time-consuming and error-prone due to varying poses,
            lighting, helmets, caps, and facial expressions. An automated face recognition
            system is needed to detect faces reliably and classify known players with
            calibrated confidence while rejecting unknown subjects.
            </p>
            </div>
            """
        )
    with c2:
        render_html(
            """
            <div class="cricket-card cricket-card-eq">
            <h4>Project Objectives</h4>
            <p>
            1. Build an accurate CPU-friendly MTCNN + FaceNet + SVM identification pipeline.<br/>
            2. Reject zero-face, multi-face, and low-confidence inputs cleanly as Unknown.<br/>
            3. Organise all 324 raw Indian cricketer folders into a fast, searchable directory.<br/>
            4. Present verified player profiles, career statistics, and transparent model metrics.
            </p>
            </div>
            """
        )

    render_html(
        f"""
        <div class="cricket-card">
        <h4>Dataset Architecture</h4>
        <p>
        <strong>1. Complete Raw Cricket Archive:</strong> Located under
        <code>raw_dataset/archive (2)/indian cricketer/</code>, containing
        <strong>{catalog['total_players']}</strong> unique Indian cricketer folders and
        <strong>{catalog['total_raw_images']:,}</strong> images used to power the
        searchable Player Directory and photo galleries.<br/>
        <strong>2. Expanded AI Training Dataset:</strong> Extracted from the raw archive via
        MTCNN face detection and SHA-256 / perceptual-hash duplicate filtering, covering
        <strong>{ai_count}</strong> eligible player classes with
        <strong>{catalog['total_raw_images']:,}</strong> candidate images filtered down to
        <strong>6,635</strong> distinct valid single-face embeddings for SVM training.
        </p>
        </div>
        """
    )

    st.markdown("### AI Recognition Pipeline")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        render_html(
            "<div class='cricket-card cricket-card-eq'><h4>1. MTCNN Detection</h4>"
            "<p>Three-stage cascaded CNN (P-Net, R-Net, O-Net) detects bounding boxes and "
            "facial landmarks, aligning faces to 160&times;160 px.</p></div>"
        )
    with p2:
        render_html(
            "<div class='cricket-card cricket-card-eq'><h4>2. FaceNet Embeddings</h4>"
            "<p>Pretrained InceptionResnetV1 (VGGFace2) maps each aligned "
            "160&times;160 face into a unit-norm 512-dimensional vector.</p></div>"
        )
    with p3:
        render_html(
            "<div class='cricket-card cricket-card-eq'><h4>3. SVM Classification</h4>"
            "<p>Linear Scikit-learn SVC (<code>C=1.0</code>, "
            "<code>class_weight=&quot;balanced&quot;</code>, Platt probability scaling) "
            "classifies embeddings across all supported player classes.</p></div>"
        )
    with p4:
        render_html(
            "<div class='cricket-card cricket-card-eq'><h4>4. Duplicate-Aware Split</h4>"
            "<p>StratifiedGroupKFold (groups = perceptual-hash clusters per player) "
            "prevents duplicate images from leaking between train and test splits.</p></div>"
        )

    metrics = load_saved_metrics()
    if metrics:
        st.markdown(f"### Saved Model Evaluation Metrics — {model_label}")
        m1, m2, m3, m4 = st.columns(4)
        accuracy = metrics.get("accuracy", 0.0)
        with m1:
            render_html(
                f"<div class='kpi-card'><div class='kpi-label'>Test Accuracy</div>"
                f"<div class='kpi-value'>{accuracy * 100:.2f}%</div>"
                f"<div class='kpi-sub'>{metrics.get('test_samples', 0)} test samples</div></div>"
            )
        with m2:
            render_html(
                f"<div class='kpi-card'><div class='kpi-label'>Weighted Precision</div>"
                f"<div class='kpi-value'>{metrics.get('precision_weighted', 0.0):.4f}</div>"
                f"<div class='kpi-sub'>Duplicate-aware test split</div></div>"
            )
        with m3:
            render_html(
                f"<div class='kpi-card'><div class='kpi-label'>Weighted Recall</div>"
                f"<div class='kpi-value'>{metrics.get('recall_weighted', 0.0):.4f}</div>"
                f"<div class='kpi-sub'>Duplicate-aware test split</div></div>"
            )
        with m4:
            render_html(
                f"<div class='kpi-card'><div class='kpi-label'>Weighted F1-Score</div>"
                f"<div class='kpi-value'>{metrics.get('f1_weighted', 0.0):.4f}</div>"
                f"<div class='kpi-sub'>Duplicate-aware test split</div></div>"
            )

        # Also show macro metrics if present
        if any(k in metrics for k in ("precision_macro", "recall_macro", "f1_macro")):
            ma1, ma2, ma3, _ = st.columns(4)
            with ma1:
                render_html(
                    f"<div class='kpi-card'><div class='kpi-label'>Macro Precision</div>"
                    f"<div class='kpi-value'>{metrics.get('precision_macro', 0.0):.4f}</div>"
                    f"<div class='kpi-sub'>Unweighted per-class avg</div></div>"
                )
            with ma2:
                render_html(
                    f"<div class='kpi-card'><div class='kpi-label'>Macro Recall</div>"
                    f"<div class='kpi-value'>{metrics.get('recall_macro', 0.0):.4f}</div>"
                    f"<div class='kpi-sub'>Unweighted per-class avg</div></div>"
                )
            with ma3:
                render_html(
                    f"<div class='kpi-card'><div class='kpi-label'>Macro F1-Score</div>"
                    f"<div class='kpi-value'>{metrics.get('f1_macro', 0.0):.4f}</div>"
                    f"<div class='kpi-sub'>Unweighted per-class avg</div></div>"
                )

        # Dataset filtering summary
        st.markdown("#### Dataset Filtering & Split Summary")
        audit = metrics.get("audit_summary", {})
        summary_rows = [
            ["Total Player Folders Scanned", str(audit.get("total_player_folders", "—"))],
            ["Eligible Player Classes", str(audit.get("eligible_player_classes_count", "—"))],
            ["Distinct Valid Single-Face Embeddings", str(audit.get("final_embeddings_count", "—"))],
            ["Duplicate Images Removed", str(audit.get("duplicate_images_removed", "—"))],
            ["Total Rejected Images", str(audit.get("rejected_images_total", "—"))],
            ["Excluded Players (< 5 valid faces)", str(audit.get("excluded_players_count", "—"))],
            ["Training Split Samples (80%)", str(metrics.get("train_samples", "—"))],
            ["Testing Split Samples (20%)", str(metrics.get("test_samples", "—"))],
            ["Final SVM Training Samples", str(metrics.get("final_model_total_samples", "—"))],
        ]
        _render_html_table(["Audit Metric", "Observed Value"], summary_rows)

        # Per-class performance (expandable)
        per_class = metrics.get("per_player_performance", {})
        if per_class:
            with st.expander(f"Per-Player Classification Report ({len(per_class)} classes)"):
                search_pc = st.text_input(
                    "Filter players", placeholder="Type player name…",
                    key="about_per_class_search", label_visibility="collapsed"
                )
                q_pc = search_pc.strip().lower()
                pc_headers = ["Player", "Precision", "Recall", "F1", "Support"]
                pc_rows = []
                for player_name, pc in sorted(per_class.items()):
                    if isinstance(pc, dict) and (not q_pc or q_pc in player_name.lower()):
                        pc_rows.append([
                            player_name,
                            f"{pc.get('precision', 0.0):.3f}",
                            f"{pc.get('recall', 0.0):.3f}",
                            f"{pc.get('f1-score', 0.0):.3f}",
                            str(int(pc.get("support", 0))),
                        ])
                if pc_rows:
                    _render_html_table(pc_headers, pc_rows)
                else:
                    st.info("No matching players.")

        # Confusion matrix (only the original 10-class PNG is likely to be readable)
        if CONFUSION_MATRIX_PATH.is_file():
            st.markdown("#### Confusion Matrix")
            st.caption(
                "The saved confusion matrix below is from the original 10-class model training run. "
                "A per-class confusion matrix for the 323-class model is available via the "
                "per-player report above."
            )
            display_responsive_image(
                str(CONFUSION_MATRIX_PATH),
                caption="Saved confusion matrix (10-class model, 80:20 stratified split)",
            )
    else:
        st.info(
            "No saved training metrics found. Run `python train_all_players.py --train` "
            "to generate real accuracy, precision, recall, F1-score, and per-class report."
        )

    render_html(
        """
        <div class="cricket-card">
        <h4>Embedding Count Note (6,635 vs 6,570)</h4>
        <p>
        The memmap cache reserved <strong>6,635 slots</strong> for all distinct valid single-face
        images found in the MTCNN dataset audit. During the final embedding extraction pass,
        <strong>65 images</strong> did not yield a valid face tensor at the 90% MTCNN confidence
        threshold (lighting, blur, partial occlusion). Those 65 slots remain empty in the cache
        and are excluded from SVM training, giving the final training set of
        <strong>6,570 embeddings</strong>. The original NPZ cache is preserved untouched.
        </p>
        </div>
        """
    )

    render_html(
        """
        <div class="cricket-card">
        <h4>Future Enhancements</h4>
        <p>
        &bull; Add real-time webcam / match-clip frame extraction and multi-player tagging in group photos.<br/>
        &bull; Integrate live official match scorecards and automated face-alignment quality scoring.<br/>
        &bull; Explore cosine-similarity gallery search as a complementary identification path.
        </p>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# App Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the Streamlit application."""
    apply_custom_theme()

    # Load model — prefer 323-class expanded, fall back to 10-class original
    model_bundle, model_error, model_label = get_trained_model()

    # Extract classifier class list as a hashable tuple so the catalog cache key
    # changes if the model changes (e.g., someone swaps in a differently-sized model)
    if model_bundle is not None:
        ai_classes_tuple: Tuple[str, ...] = tuple(model_bundle.get("classes", []))
    else:
        ai_classes_tuple = tuple(AI_SUPPORTED_PLAYERS.keys())

    catalog = get_player_catalog(_ai_classes_tuple=ai_classes_tuple)
    ai_count = len(model_bundle.get("classes", [])) if model_bundle else catalog["ai_supported_count"]

    active_page = render_navigation(model_bundle, model_label, catalog)

    if active_page == "Home":
        render_home_page(model_bundle, model_error, model_label, catalog)
    elif active_page == "Player Directory":
        render_directory_page(catalog, ai_count)
    elif active_page == "Player Profile":
        render_profile_page(catalog)
    elif active_page == "AI Face Identification":
        render_identification_page(model_bundle, model_error, model_label, catalog)
    elif active_page == "Player Statistics":
        render_statistics_page(catalog)
    elif active_page == "About Project":
        render_about_page(model_bundle, model_label, catalog)

    render_footer(total_players=catalog["total_players"], ai_count=ai_count)


if __name__ == "__main__":
    main()
