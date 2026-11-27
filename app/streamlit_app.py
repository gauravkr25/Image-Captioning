from __future__ import annotations

from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

from app.state import init_state
from app.styles import inject_styles
from app.ui.caption_history import render_caption_history
from app.ui.dashboard import render_dashboard
from app.ui.image_studio import render_image_studio
from app.ui.layout import render_sidebar, render_top_nav
from app.ui.model_intelligence import render_model_intelligence


st.set_page_config(
    page_title="VisionLab AI — Image Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    init_state()
    inject_styles(reduced_motion=st.session_state.get("vl_reduced_motion", False))
    render_sidebar()
    render_top_nav()

    page = st.session_state.get("vl_page", "overview")
    if page == "overview":
        render_dashboard()
    elif page == "studio":
        render_image_studio()
    elif page == "history":
        render_caption_history()
    elif page == "intelligence":
        render_model_intelligence()
    else:
        render_dashboard()


if __name__ == "__main__":
    main()
