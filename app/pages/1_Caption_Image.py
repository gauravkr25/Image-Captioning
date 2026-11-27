from __future__ import annotations

import streamlit as st

from app.state import init_state
from app.styles import inject_styles
from app.ui.image_studio import render_image_studio
from app.ui.layout import render_sidebar, render_top_nav

st.set_page_config(page_title="VisionLab AI — Image Studio", page_icon="✦", layout="wide")
init_state()
st.session_state["vl_page"] = "studio"
inject_styles(reduced_motion=st.session_state.get("vl_reduced_motion", False))
render_sidebar()
render_top_nav()
render_image_studio()
