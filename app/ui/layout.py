from __future__ import annotations

import html
import sys

import streamlit as st

from app.components import check_run_availability, get_model_config, get_run_names
from app.state import NAV_PAGES, navigate_to


LOGO_SVG = """
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="12" cy="12" r="3.2" stroke="#39C6F2" stroke-width="1.8"/>
  <path d="M2.5 12C4.8 7.5 8.1 5.5 12 5.5C15.9 5.5 19.2 7.5 21.5 12C19.2 16.5 15.9 18.5 12 18.5C8.1 18.5 4.8 16.5 2.5 12Z" stroke="#A78BFA" stroke-width="1.7" stroke-linejoin="round"/>
  <circle cx="5.2" cy="7.2" r="1.3" fill="#806BFF"/>
  <circle cx="18.8" cy="7.2" r="1.3" fill="#39C6F2"/>
  <circle cx="18.8" cy="16.8" r="1.3" fill="#806BFF"/>
  <circle cx="5.2" cy="16.8" r="1.3" fill="#39C6F2"/>
</svg>
"""


def render_sidebar() -> None:
    """Render the VisionLab AI collapsible sidebar."""
    runs = get_run_names()
    current_run = st.session_state.get("vl_run_name", runs[0])
    if current_run not in runs:
        current_run = runs[0]
        st.session_state["vl_run_name"] = current_run

    availability = check_run_availability(current_run)
    history_count = len(st.session_state.get("vl_history", []))

    with st.sidebar:
        st.markdown(
            f"""
            <div class="vl-brand">
                <div class="vl-brand-logo">{LOGO_SVG}</div>
                <div>
                    <div class="vl-brand-name">VisionLab AI</div>
                    <div class="vl-brand-sub">IMAGE INTELLIGENCE</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="vl-nav-section-label">Navigation</div>', unsafe_allow_html=True)

        active_page = st.session_state.get("vl_page", "overview")
        for item in NAV_PAGES:
            is_active = active_page == item["id"]
            label = f"{item['icon']}  {item['label']}"
            if item["id"] == "history" and history_count > 0:
                label = f"{label} ({history_count})"
            if st.button(
                label,
                key=f"nav_{item['id']}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                navigate_to(item["id"])
                st.rerun()

        st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)
        st.markdown('<div class="vl-nav-section-label">Active Model Run</div>', unsafe_allow_html=True)

        selected_run = st.selectbox(
            "Model checkpoint",
            options=runs,
            index=runs.index(current_run),
            key="sidebar_run_selector",
            label_visibility="collapsed",
        )
        if selected_run != st.session_state.get("vl_run_name"):
            st.session_state["vl_run_name"] = selected_run
            st.rerun()

        status_dot = "vl-dot" if availability["ready"] else "vl-dot vl-dot-warn"
        status_text = availability["label"]
        weights_label = availability["weights_file"] or "No weights found"

        st.markdown(
            f"""
            <div style="
                margin-top: 12px;
                padding: 0.85rem 0.9rem;
                border-radius: 12px;
                background: rgba(255,255,255,0.035);
                border: 1px solid rgba(255,255,255,0.08);
            ">
                <div style="display:flex; align-items:center; gap:8px; margin-bottom:6px;">
                    <span class="{status_dot}"></span>
                    <span style="font-size:0.8rem; font-weight:600; color:#F4F5FA;">{html.escape(status_text)}</span>
                </div>
                <div class="vl-mono" style="font-size:0.68rem; color:#9AA5B8; line-height:1.45;">
                    Run: <span style="color:#A78BFA;">{html.escape(selected_run)}</span><br/>
                    Weights: {html.escape(weights_label)}<br/>
                    Runtime: Python {sys.version_info.major}.{sys.version_info.minor}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)
        with st.expander("Interface Preferences", expanded=False):
            reduced = st.toggle(
                "Reduce motion",
                value=st.session_state.get("vl_reduced_motion", False),
                help="Disables ambient and transition animations.",
                key="pref_reduced_motion",
            )
            if reduced != st.session_state.get("vl_reduced_motion"):
                st.session_state["vl_reduced_motion"] = reduced
                st.rerun()


def render_top_nav() -> None:
    """Render the top contextual header bar with breadcrumbs and live model status."""
    active_page = st.session_state.get("vl_page", "overview")
    meta = next((p for p in NAV_PAGES if p["id"] == active_page), NAV_PAGES[0])
    run_name = st.session_state.get("vl_run_name", "flickr8k_gru_attn")
    availability = check_run_availability(run_name)
    cfg = get_model_config(run_name)
    backbone = cfg.get("encoder", {}).get("backbone", "EfficientNetV2B0")

    pill_cls = "vl-pill vl-pill-success" if availability["ready"] else "vl-pill"
    dot_cls = "vl-dot" if availability["ready"] else "vl-dot vl-dot-warn"

    st.markdown(
        f"""
        <div class="vl-topnav">
            <div>
                <div class="vl-breadcrumb">VisionLab AI / <span>{html.escape(meta['label'])}</span></div>
                <h1 class="vl-page-title">{html.escape(meta['title'])}</h1>
            </div>
            <div class="vl-status-group">
                <div class="{pill_cls}">
                    <span class="{dot_cls}"></span>
                    <span>{html.escape(availability['label'])}</span>
                </div>
                <div class="vl-pill vl-pill-accent">
                    <span>{html.escape(run_name)}</span>
                </div>
                <div class="vl-pill">
                    <span>{html.escape(str(backbone))}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
