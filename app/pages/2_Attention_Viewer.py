from __future__ import annotations

import streamlit as st

from app.state import init_state
from app.styles import inject_styles
from app.ui.layout import render_sidebar, render_top_nav
from app.ui.model_intelligence import _render_attention_viewer_tab

st.set_page_config(page_title="VisionLab AI — Attention Viewer", page_icon="✦", layout="wide")
init_state()
st.session_state["vl_page"] = "intelligence"
inject_styles(reduced_motion=st.session_state.get("vl_reduced_motion", False))
render_sidebar()
render_top_nav()
_render_attention_viewer_tab(st.session_state.get("vl_run_name", "flickr8k_gru_attn"))
