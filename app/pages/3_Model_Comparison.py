from __future__ import annotations

import streamlit as st

from app.state import init_state
from app.styles import inject_styles
from app.ui.layout import render_sidebar, render_top_nav
from app.ui.model_intelligence import _render_evaluation_tab

st.set_page_config(page_title="VisionLab AI — Model Comparison", page_icon="✦", layout="wide")
init_state()
st.session_state["vl_page"] = "intelligence"
inject_styles(reduced_motion=st.session_state.get("vl_reduced_motion", False))
render_sidebar()
render_top_nav()
_render_evaluation_tab()
