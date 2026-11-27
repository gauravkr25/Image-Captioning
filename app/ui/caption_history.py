from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from app.components import render_copy_button
from app.state import (
    clear_history,
    delete_history_entry,
    navigate_to,
    open_history_entry_in_studio,
)


def render_caption_history() -> None:
    """Render the session-only Caption History / Visual Archive page."""
    history = st.session_state.get("vl_history", [])

    st.markdown(
        """
        <div style="display:flex; flex-wrap:wrap; align-items:flex-end; justify-content:space-between; gap:12px; margin-bottom:1.1rem;">
            <div>
                <h2 style="margin:0 0 4px 0; font-size:1.55rem;">Your Visual Archive</h2>
                <div style="font-size:0.9rem; color:#9AA5B8;">
                    Explore previously analyzed images and their generated captions.
                </div>
            </div>
            <div class="vl-pill">
                <span>Session Archive · In-Memory Only</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not history:
        st.markdown(
            """
            <div class="vl-empty-state" style="margin-top:0.8rem;">
                <div style="font-size:2.3rem; margin-bottom:0.6rem; color:#806BFF;">◷</div>
                <div style="font-family:'Space Grotesk',sans-serif; font-size:1.18rem; font-weight:600; color:#F4F5FA; margin-bottom:0.4rem;">
                    Your visual archive is empty
                </div>
                <div style="font-size:0.88rem; color:#9AA5B8; max-width:440px; margin:0 auto 1.2rem auto;">
                    Captions generated in Image Studio are automatically recorded here for the duration of your current browser session.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        _, c_btn, _ = st.columns([1.5, 1.2, 1.5])
        with c_btn:
            if st.button("✦  Analyze Your First Image", type="primary", use_container_width=True, key="hist_empty_cta"):
                navigate_to("studio")
                st.rerun()
        return

    # Search & Filter Controls
    f1, f2, f3 = st.columns([2.2, 1.2, 0.9], vertical_alignment="bottom")
    with f1:
        query = st.text_input(
            "Search captions or filenames",
            placeholder="Filter by caption text or filename…",
            key="history_search_query",
        ).strip().lower()
    with f2:
        available_runs = sorted({item["run_name"] for item in history})
        run_filter = st.selectbox(
            "Filter by model run",
            options=["All runs", *available_runs],
            key="history_run_filter",
        )
    with f3:
        if st.button("Clear Archive", use_container_width=True, key="history_clear_all"):
            clear_history()
            st.rerun()

    filtered = [
        item
        for item in history
        if (run_filter == "All runs" or item["run_name"] == run_filter)
        and (
            not query
            or query in item["caption"].lower()
            or query in item["filename"].lower()
        )
    ]

    st.markdown(
        f"""
        <div class="vl-mono" style="font-size:0.74rem; color:#9AA5B8; margin:0.6rem 0 1.1rem 0;">
            Showing <span style="color:#F4F5FA;">{len(filtered)}</span> of {len(history)} session entries
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not filtered:
        st.info("No session entries match your search criteria.")
        return

    # Responsive 2-column archive card grid
    cols = st.columns(2, gap="large")
    for idx, item in enumerate(filtered):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="vl-card" style="padding:1.15rem; margin-bottom:0.65rem;">
                    <div style="display:flex; gap:14px; align-items:flex-start;">
                        <img src="data:image/jpeg;base64,{item['thumbnail_b64']}"
                             alt="{html.escape(item['filename'])}"
                             style="width:112px; height:96px; object-fit:cover; border-radius:12px; border:1px solid rgba(255,255,255,0.1); flex-shrink:0;"/>
                        <div style="min-width:0; flex:1;">
                            <div style="display:flex; justify-content:space-between; gap:8px; margin-bottom:6px;">
                                <span class="vl-pill vl-pill-accent" style="padding:0.2rem 0.55rem; font-size:0.66rem;">{html.escape(item['run_name'])}</span>
                                <span class="vl-mono" style="font-size:0.68rem; color:#657187;">{html.escape(item['timestamp'])}</span>
                            </div>
                            <div style="font-family:'Space Grotesk',sans-serif; font-weight:600; font-size:1.02rem; color:#F4F5FA; line-height:1.35; margin-bottom:6px;">
                                “{html.escape(item['caption'])}”
                            </div>
                            <div class="vl-mono" style="font-size:0.69rem; color:#9AA5B8;">
                                {html.escape(item['filename'])} · Beam {item['beam_size']} · {item['latency_ms']:.0f} ms
                            </div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            txt_data = (
                f"VisionLab AI — Generated Caption\n"
                f"Image: {item['filename']}\n"
                f"Model Run: {item['run_name']}\n"
                f"Beam Width: {item['beam_size']}\n"
                f"Timestamp: {item['date']} {item['timestamp']}\n\n"
                f"Caption:\n{item['caption']}\n"
            )
            dl_stem = Path(item["filename"]).stem or "caption"

            b1, b2, b3, b4 = st.columns([1.05, 1.15, 0.9, 0.7])
            with b1:
                if st.button("Open", key=f"hist_open_{item['id']}", type="primary", use_container_width=True):
                    open_history_entry_in_studio(item)
                    st.rerun()
            with b2:
                render_copy_button(item["caption"], button_label="Copy", key_suffix=f"hist_{item['id']}")
            with b3:
                st.download_button(
                    "TXT",
                    data=txt_data.encode("utf-8"),
                    file_name=f"{dl_stem}_caption.txt",
                    mime="text/plain",
                    use_container_width=True,
                    key=f"hist_dl_{item['id']}",
                )
            with b4:
                if st.button("✕", key=f"hist_del_{item['id']}", use_container_width=True, help="Remove from session archive"):
                    delete_history_entry(item["id"])
                    st.rerun()

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
