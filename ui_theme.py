"""Custom CSS theme, SVG branding assets, and safe HTML rendering helpers."""

import html
import streamlit as st

BRAND_LOGO_SVG = (
    '<svg width="46" height="46" viewBox="0 0 48 48" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;" aria-label="Cricket Face ID Logo">'
    '<defs><linearGradient id="crestGrad" x1="0" y1="0" x2="48" y2="48" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#10B981"/><stop offset="100%" stop-color="#047857"/>'
    '</linearGradient></defs>'
    '<rect x="2" y="2" width="44" height="44" rx="12" fill="#0B1F3A" stroke="url(#crestGrad)" stroke-width="2.2"/>'
    '<circle cx="24" cy="24" r="13" fill="none" stroke="#34D399" stroke-width="1.6" stroke-dasharray="3 2.5"/>'
    '<circle cx="24" cy="21" r="5" fill="#FFFFFF" fill-opacity="0.94"/>'
    '<path d="M15 33.5C16.8 29.3 20.1 27.5 24 27.5C27.9 27.5 31.2 29.3 33 33.5" '
    'stroke="#10B981" stroke-width="2.4" stroke-linecap="round"/>'
    '<path d="M8 15V10C8 8.9 8.9 8 10 8H15M33 8H38C39.1 8 40 8.9 40 10V15M8 33V38C8 39.1 8.9 40 10 40H15M33 40H38C39.1 40 40 39.1 40 38V33" '
    'stroke="#34D399" stroke-width="1.6" stroke-linecap="round" stroke-opacity="0.75"/>'
    '</svg>'
)

PLACEHOLDER_AVATAR_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' width='320' height='260' viewBox='0 0 320 260'>"
    "<defs><linearGradient id='bg' x1='0' y1='0' x2='1' y2='1'>"
    "<stop offset='0%25' stop-color='%230D2240'/><stop offset='100%25' stop-color='%23071426'/>"
    "</linearGradient></defs>"
    "<rect width='320' height='260' fill='url(%23bg)'/>"
    "<circle cx='160' cy='100' r='42' fill='%23163561' stroke='%2310B981' stroke-width='2'/>"
    "<path d='M92 222 C104 170 216 170 228 222' fill='%23163561' stroke='%2310B981' stroke-width='2'/>"
    "<text x='160' y='246' font-family='sans-serif' font-size='12' fill='%2394A3B8' text-anchor='middle'>"
    "Photo Unavailable</text></svg>"
)


def render_html(html_content: str) -> None:
    """Render HTML cleanly via st.markdown without CommonMark code-block issues.

    Strips leading indentation and blank lines so CommonMark never interprets
    nested <div> or <style> lines as 4-space indented code blocks.
    """
    cleaned = "\n".join(line.strip() for line in html_content.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def apply_custom_theme() -> None:
    """Inject dark navy, emerald green, and white CSS styling safely."""
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    :root {
        --bg-primary: #050E1D;
        --bg-secondary: #0A1A33;
        --bg-card: #0E2344;
        --accent: #10B981;
        --accent-light: #34D399;
        --accent-dark: #059669;
        --text-primary: #FFFFFF;
        --text-secondary: #CBD5E1;
        --text-muted: #94A3B8;
    }
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }
    .stApp {
        background: radial-gradient(circle at top right, #0D294D 0%, #061326 42%, #040B16 100%);
        color: #FFFFFF;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stToolbar"] {right: 1rem;}
    header[data-testid="stHeader"] {
        background: rgba(5, 14, 29, 0.72);
        backdrop-filter: blur(10px);
    }
    .block-container {
        padding-top: 1.25rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 1280px !important;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #061327 0%, #040D1B 100%);
        border-right: 1px solid rgba(16, 185, 129, 0.22);
    }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding-top: 1.25rem;
    }
    [data-testid="stSidebar"] * {
        color: #F1F5F9;
    }
    [data-testid="stSidebar"] .stRadio > div {
        gap: 0.4rem;
    }
    [data-testid="stSidebar"] .stRadio label {
        background: rgba(14, 35, 68, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 10px;
        padding: 0.52rem 0.78rem;
        width: 100%;
        transition: all 0.2s ease;
    }
    [data-testid="stSidebar"] .stRadio label:hover {
        border-color: rgba(16, 185, 129, 0.55);
        background: rgba(16, 185, 129, 0.14);
    }
    h1, h2, h3, h4 {
        color: #FFFFFF !important;
        font-weight: 700 !important;
        letter-spacing: -0.015em;
    }
    p, li, label, .stMarkdown {
        color: #E2E8F0;
    }
    .sidebar-stat-box {
        background: rgba(14, 35, 68, 0.72);
        border: 1px solid rgba(16, 185, 129, 0.24);
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
        margin-bottom: 0.85rem;
        font-size: 0.84rem;
        line-height: 1.65;
    }
    .sidebar-stat-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        color: #CBD5E1;
    }
    .sidebar-stat-val {
        color: #34D399;
        font-weight: 700;
    }
    .brand-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 1rem;
        background: linear-gradient(135deg, rgba(14, 35, 68, 0.94) 0%, rgba(8, 23, 46, 0.98) 100%);
        border: 1px solid rgba(16, 185, 129, 0.32);
        border-radius: 16px;
        padding: 0.95rem 1.4rem;
        margin-bottom: 0.95rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
    }
    .brand-left {
        display: flex;
        align-items: center;
        gap: 0.95rem;
    }
    .brand-title {
        font-size: 1.25rem;
        font-weight: 800;
        color: #FFFFFF;
        line-height: 1.2;
    }
    .brand-sub {
        font-size: 0.83rem;
        color: #94A3B8;
        margin-top: 0.15rem;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.4rem 0.95rem;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.14);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.42);
        white-space: nowrap;
    }
    .status-pill-warn {
        background: rgba(245, 158, 11, 0.15);
        color: #FBBF24;
        border-color: rgba(245, 158, 11, 0.45);
    }
    .stButton > button {
        min-height: 44px !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        transition: transform 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease !important;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #10B981 0%, #059669 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        padding: 0.55rem 1.15rem !important;
        box-shadow: 0 4px 16px rgba(16, 185, 129, 0.28) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
        transform: translateY(-2px);
        box-shadow: 0 8px 22px rgba(16, 185, 129, 0.40) !important;
    }
    .stButton > button[kind="secondary"] {
        background-color: #0E2344 !important;
        color: #F1F5F9 !important;
        border: 1px solid rgba(16, 185, 129, 0.34) !important;
        padding: 0.52rem 0.9rem !important;
    }
    .stButton > button[kind="secondary"]:hover {
        border-color: #34D399 !important;
        background-color: #14325F !important;
        transform: translateY(-1px);
    }
    .hero-box {
        background: linear-gradient(135deg, #0E2850 0%, #091B36 55%, #0A2E2A 100%);
        border: 1px solid rgba(16, 185, 129, 0.38);
        border-radius: 20px;
        padding: 2.15rem 2.1rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 18px 40px rgba(0, 0, 0, 0.34);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(16, 185, 129, 0.16);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.45);
        border-radius: 999px;
        padding: 0.28rem 0.95rem;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.85rem;
    }
    .hero-title {
        font-size: 2.3rem !important;
        font-weight: 800 !important;
        color: #FFFFFF !important;
        margin: 0 0 0.7rem 0 !important;
        line-height: 1.18 !important;
    }
    .hero-subtitle {
        font-size: 1.02rem;
        color: #CBD5E1;
        margin: 0;
        line-height: 1.65;
        max-width: 860px;
    }
    .kpi-card {
        background: linear-gradient(160deg, #0F2547 0%, #0A1931 100%);
        border: 1px solid rgba(16, 185, 129, 0.28);
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        margin-bottom: 0.85rem;
        min-height: 124px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.22);
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        border-color: #10B981;
        box-shadow: 0 12px 28px rgba(16, 185, 129, 0.16);
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.9rem;
        font-weight: 800;
        color: #FFFFFF;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.79rem;
        color: #34D399;
        margin-top: 0.3rem;
        font-weight: 500;
    }
    .cricket-card {
        background: linear-gradient(165deg, #0E2344 0%, #091830 100%);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-left: 4px solid #10B981;
        border-radius: 14px;
        padding: 1.2rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.24);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .cricket-card-eq {
        min-height: 152px;
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
    }
    .cricket-card:hover {
        transform: translateY(-2px);
        border-color: rgba(16, 185, 129, 0.45);
    }
    .cricket-card h4 {
        margin: 0 0 0.45rem 0;
        color: #FFFFFF !important;
        font-size: 1.04rem;
    }
    .cricket-card p {
        margin: 0;
        color: #CBD5E1;
        font-size: 0.91rem;
        line-height: 1.55;
    }
    .dir-card {
        background: linear-gradient(165deg, #0F2548 0%, #091933 100%);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-radius: 14px;
        overflow: hidden;
        margin-bottom: 0.5rem;
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.28);
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    }
    .dir-card:hover {
        transform: translateY(-4px);
        border-color: #10B981;
        box-shadow: 0 14px 30px rgba(16, 185, 129, 0.20);
    }
    .dir-card-img-wrap {
        width: 100%;
        height: 210px;
        background: #071426;
        overflow: hidden;
    }
    .dir-card-img-wrap img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        object-position: top center;
        display: block;
        transition: transform 0.3s ease;
    }
    .dir-card:hover .dir-card-img-wrap img {
        transform: scale(1.04);
    }
    .dir-card-body {
        padding: 0.9rem 1rem 0.95rem 1rem;
    }
    .dir-card-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
        min-height: 24px;
        align-items: center;
        margin-bottom: 0.45rem;
    }
    .badge-ai {
        background: rgba(16, 185, 129, 0.18);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.45);
        font-size: 0.68rem;
        font-weight: 700;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        white-space: nowrap;
    }
    .badge-dir {
        background: rgba(59, 130, 246, 0.16);
        color: #93C5FD;
        border: 1px solid rgba(59, 130, 246, 0.35);
        font-size: 0.68rem;
        font-weight: 700;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        white-space: nowrap;
    }
    .badge-verified {
        background: rgba(255, 255, 255, 0.10);
        color: #E2E8F0;
        border: 1px solid rgba(255, 255, 255, 0.22);
        font-size: 0.68rem;
        font-weight: 600;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        white-space: nowrap;
    }
    .dir-card-name {
        font-size: 1.02rem;
        font-weight: 700;
        color: #FFFFFF;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-bottom: 0.2rem;
    }
    .dir-card-meta {
        font-size: 0.80rem;
        color: #94A3B8;
    }
    .profile-photo-frame {
        width: 100%;
        height: 360px;
        border-radius: 16px;
        overflow: hidden;
        border: 1.5px solid rgba(16, 185, 129, 0.42);
        background: #071426;
        box-shadow: 0 14px 32px rgba(0, 0, 0, 0.34);
    }
    .profile-photo-frame img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        object-position: top center;
        display: block;
    }
    .profile-banner {
        background: linear-gradient(135deg, #0E264B 0%, #091B36 70%, #0A2E2A 100%);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 16px;
        padding: 1.45rem 1.65rem;
        margin-bottom: 0.85rem;
        min-height: 298px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 12px 28px rgba(0, 0, 0, 0.28);
    }
    .profile-meta-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.65rem;
        margin-top: 0.9rem;
    }
    .profile-meta-pill {
        background: rgba(7, 20, 38, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.55rem 0.75rem;
    }
    .profile-meta-lbl {
        font-size: 0.69rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        font-weight: 700;
    }
    .profile-meta-val {
        font-size: 0.90rem;
        color: #FFFFFF;
        font-weight: 600;
        margin-top: 0.12rem;
    }
    .gallery-img-frame {
        width: 100%;
        height: 210px;
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid rgba(148, 163, 184, 0.22);
        background: #071426;
        margin-bottom: 0.35rem;
    }
    .gallery-img-frame img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        object-position: top center;
        display: block;
    }
    .info-tile {
        background: #0D203F;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        margin-bottom: 0.75rem;
        min-height: 82px;
    }
    .info-tile-label {
        font-size: 0.73rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .info-tile-value {
        font-size: 0.96rem;
        color: #FFFFFF;
        font-weight: 600;
        line-height: 1.4;
    }
    .result-card-known {
        background: linear-gradient(135deg, #08332C 0%, #0E2444 100%);
        border: 1.5px solid #10B981;
        border-radius: 16px;
        padding: 1.45rem;
        margin-top: 0.75rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 10px 26px rgba(16, 185, 129, 0.18);
    }
    .result-card-unknown {
        background: linear-gradient(135deg, #2D1E10 0%, #0E2444 100%);
        border: 1.5px solid #F59E0B;
        border-radius: 16px;
        padding: 1.45rem;
        margin-top: 0.75rem;
        margin-bottom: 0.85rem;
    }
    .result-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #34D399;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .result-label-unknown {
        color: #FBBF24;
    }
    .result-value {
        font-size: 1.85rem;
        font-weight: 800;
        color: #FFFFFF;
        margin-bottom: 0.35rem;
    }
    [data-testid="stFileUploader"] {
        background-color: #0D2140;
        border: 1.5px dashed rgba(16, 185, 129, 0.52);
        border-radius: 14px;
        padding: 0.85rem;
    }
    .stTextInput input, .stSelectbox div[data-baseweb="select"] > div {
        background-color: #0B1D39 !important;
        color: #FFFFFF !important;
        border-color: rgba(148, 163, 184, 0.28) !important;
        border-radius: 10px !important;
    }
    .styled-table-wrap {
        overflow-x: auto;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        margin-bottom: 1rem;
    }
    table.cricket-table {
        width: 100%;
        border-collapse: collapse;
        background: #0B1D39;
        font-size: 0.90rem;
    }
    table.cricket-table th {
        background: #10294F;
        color: #34D399;
        font-weight: 700;
        text-align: left;
        padding: 0.72rem 0.9rem;
        border-bottom: 1px solid rgba(16, 185, 129, 0.30);
        white-space: nowrap;
    }
    table.cricket-table td {
        color: #E2E8F0;
        padding: 0.68rem 0.9rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    }
    table.cricket-table tr:hover td {
        background: rgba(16, 185, 129, 0.08);
    }
    .app-footer {
        margin-top: 2.5rem;
        padding: 1.25rem 1.45rem;
        border-top: 1px solid rgba(16, 185, 129, 0.24);
        background: rgba(7, 19, 38, 0.80);
        border-radius: 14px;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        font-size: 0.83rem;
        color: #94A3B8;
    }
    .app-footer strong {
        color: #F1F5F9;
    }
    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.9rem !important;
            padding-right: 0.9rem !important;
        }
        .hero-box {
            padding: 1.4rem 1.15rem;
        }
        .hero-title {
            font-size: 1.6rem !important;
        }
        .hero-subtitle {
            font-size: 0.94rem;
        }
        .brand-header {
            padding: 0.85rem 1rem;
        }
        .profile-photo-frame {
            height: 290px;
        }
        .profile-banner {
            min-height: auto;
        }
        .profile-meta-grid {
            grid-template-columns: 1fr;
        }
        .cricket-card-eq {
            min-height: auto;
        }
        .dir-card-img-wrap {
            height: 190px;
        }
        .kpi-value {
            font-size: 1.6rem;
        }
    }
    </style>
    """
    render_html(css)


def render_brand_header(ai_count: int, total_players: int, model_ready: bool) -> None:
    """Render the persistent platform header bar with logo and model status."""
    pill_class = "status-pill" if model_ready else "status-pill status-pill-warn"
    pill_text = (
        f"Model Ready &bull; {ai_count} AI Players &bull; {total_players} Directory"
        if model_ready
        else "Trained Model Missing"
    )
    render_html(
        f"""
        <div class="brand-header">
            <div class="brand-left">
                {BRAND_LOGO_SVG}
                <div>
                    <div class="brand-title">Indian Cricket Face ID</div>
                    <div class="brand-sub">AI Computer Vision &amp; Player Intelligence</div>
                </div>
            </div>
            <div class="{pill_class}">&#9679; {pill_text}</div>
        </div>
        """
    )


def render_footer(total_players: int, ai_count: int) -> None:
    """Render the persistent professional platform footer."""
    render_html(
        f"""
        <div class="app-footer">
            <div>
                <strong>Indian Cricket Team Member Face Identification</strong> &bull;
                Built with Python, Streamlit, OpenCV, MTCNN, FaceNet &amp; Scikit-learn SVM
            </div>
            <div>
                {total_players} Directory Players &bull; {ai_count} AI-Supported Players &bull; Verified Factual Records Only
            </div>
        </div>
        """
    )
