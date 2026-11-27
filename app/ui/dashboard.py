from __future__ import annotations

import html

import streamlit as st

from app.components import get_model_config, get_run_names, get_tokenizer_summary
from app.state import navigate_to, open_history_entry_in_studio


HERO_VISUAL_SVG = """
<svg viewBox="0 0 340 230" fill="none" xmlns="http://www.w3.org/2000/svg" style="width:100%; max-width:340px; height:auto; display:block; margin-left:auto;">
  <defs>
    <linearGradient id="vlGrad1" x1="0" y1="0" x2="340" y2="230" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#806BFF"/>
      <stop offset="55%" stop-color="#5B7CFF"/>
      <stop offset="100%" stop-color="#39C6F2"/>
    </linearGradient>
    <radialGradient id="vlGlow" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#806BFF" stop-opacity="0.35"/>
      <stop offset="100%" stop-color="#080B14" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <circle cx="170" cy="115" r="96" fill="url(#vlGlow)"/>
  <!-- Outer telemetry rings -->
  <circle cx="170" cy="115" r="82" stroke="rgba(255,255,255,0.09)" stroke-width="1" stroke-dasharray="4 6"/>
  <circle cx="170" cy="115" r="58" stroke="url(#vlGrad1)" stroke-width="1.2" stroke-opacity="0.6"/>
  <!-- 7x7 spatial attention grid representation -->
  <g stroke="rgba(167,139,250,0.28)" stroke-width="0.8">
    <rect x="134" y="79" width="72" height="72" rx="10" fill="rgba(18,26,43,0.72)"/>
    <line x1="158" y1="79" x2="158" y2="151"/>
    <line x1="182" y1="79" x2="182" y2="151"/>
    <line x1="134" y1="103" x2="206" y2="103"/>
    <line x1="134" y1="127" x2="206" y2="127"/>
  </g>
  <!-- Highlighted attention focal cells -->
  <rect x="159" y="104" width="22" height="22" rx="4" fill="#806BFF" fill-opacity="0.45"/>
  <rect x="183" y="104" width="22" height="22" rx="4" fill="#39C6F2" fill-opacity="0.32"/>
  <rect x="159" y="80" width="22" height="22" rx="4" fill="#A78BFA" fill-opacity="0.22"/>
  <!-- Neural connection paths -->
  <path d="M52 72 L134 103 M52 115 L134 115 M52 158 L134 127" stroke="url(#vlGrad1)" stroke-width="1.2" stroke-opacity="0.65"/>
  <path d="M206 103 L288 72 M206 115 L288 115 M206 127 L288 158" stroke="url(#vlGrad1)" stroke-width="1.2" stroke-opacity="0.65"/>
  <!-- Input & Decoder nodes -->
  <circle cx="52" cy="72" r="5" fill="#806BFF"/>
  <circle cx="52" cy="115" r="6" fill="#A78BFA"/>
  <circle cx="52" cy="158" r="5" fill="#806BFF"/>
  <circle cx="288" cy="72" r="5" fill="#39C6F2"/>
  <circle cx="288" cy="115" r="6" fill="#36D399"/>
  <circle cx="288" cy="158" r="5" fill="#39C6F2"/>
  <!-- Labels -->
  <text x="24" y="205" fill="#9AA5B8" font-family="JetBrains Mono, monospace" font-size="9.5">CNN 7x7 FEATURES</text>
  <text x="206" y="205" fill="#39C6F2" font-family="JetBrains Mono, monospace" font-size="9.5">GRU ATTENTION</text>
</svg>
"""


def render_dashboard() -> None:
    """Render the Overview / Dashboard page."""
    run_name = st.session_state.get("vl_run_name", "flickr8k_gru_attn")
    runs = get_run_names()
    cfg = get_model_config(run_name)
    tok = get_tokenizer_summary(run_name)
    history = st.session_state.get("vl_history", [])

    backbone = cfg.get("encoder", {}).get("backbone", "EfficientNetV2B0")
    model_type = cfg.get("model", {}).get("type", "gru_attention")
    decoder_label = "GRU + Bahdanau Attention" if model_type == "gru_attention" else "Transformer Decoder"
    beam_default = cfg.get("decode", {}).get("beam_size", 3)
    max_len = cfg.get("data", {}).get("max_len", 22)

    # Hero Section
    st.markdown(
        f"""
        <div class="vl-hero">
            <div class="vl-hero-grid">
                <div style="position:relative; z-index:2;">
                    <div class="vl-hero-badge">✦ Local Neural Vision Laboratory</div>
                    <h1 class="vl-hero-title">See beyond the pixels.</h1>
                    <p class="vl-hero-subtitle">
                        Transform visual information into meaningful language with an attention-based image captioning system powered by
                        <strong style="color:#F4F5FA;">{html.escape(str(backbone))}</strong> and <strong style="color:#F4F5FA;">{html.escape(decoder_label)}</strong>.
                    </p>
                </div>
                <div style="position:relative; z-index:2;">
                    {HERO_VISUAL_SVG}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_col1, cta_col2, cta_spacer = st.columns([1.2, 1.2, 3.6])
    with cta_col1:
        if st.button("✦  Analyze an Image", type="primary", use_container_width=True, key="hero_cta_analyze"):
            navigate_to("studio")
            st.rerun()
    with cta_col2:
        if st.button("❖  Explore Model", type="secondary", use_container_width=True, key="hero_cta_model"):
            navigate_to("intelligence")
            st.rerun()

    st.markdown("<div style='height: 18px'></div>", unsafe_allow_html=True)

    # Real Metrics Strip (no invented historical numbers)
    total_captions = len(history)
    unique_images = len({item["filename"] for item in history})
    vocab_display = f"{tok['vocab_size']:,}" if tok.get("vocab_size") else "N/A"

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f"""
            <div class="vl-metric-card">
                <div class="vl-metric-label">Session Captions</div>
                <div class="vl-metric-value">{total_captions}</div>
                <div class="vl-metric-sub">Generated in this session</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="vl-metric-card">
                <div class="vl-metric-label">Images Analyzed</div>
                <div class="vl-metric-value">{unique_images}</div>
                <div class="vl-metric-sub">Unique inputs processed</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""
            <div class="vl-metric-card">
                <div class="vl-metric-label">Active Architecture</div>
                <div class="vl-metric-value" style="font-size:1.18rem; padding-top:4px;">{html.escape(str(backbone))}</div>
                <div class="vl-metric-sub">{html.escape(decoder_label)} · Beam {beam_default}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f"""
            <div class="vl-metric-card">
                <div class="vl-metric-label">Vocabulary &amp; Runs</div>
                <div class="vl-metric-value">{vocab_display}</div>
                <div class="vl-metric-sub">Tokens · {len(runs)} local model runs · Max len {max_len}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 24px'></div>", unsafe_allow_html=True)

    # Recent Session Activity + Quick Actions
    left_col, right_col = st.columns([1.65, 1.0], gap="large")

    with left_col:
        st.markdown(
            """
            <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:0.75rem;">
                <div>
                    <h3 style="margin:0; font-size:1.15rem;">Recent Activity</h3>
                    <div style="font-size:0.82rem; color:#9AA5B8;">Live session inference log (in-memory)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not history:
            st.markdown(
                """
                <div class="vl-empty-state">
                    <div style="font-size:1.9rem; margin-bottom:0.5rem; color:#A78BFA;">◈</div>
                    <div style="font-family:'Space Grotesk',sans-serif; font-size:1.05rem; font-weight:600; color:#F4F5FA; margin-bottom:0.35rem;">
                        No images analyzed in this session yet
                    </div>
                    <div style="font-size:0.86rem; color:#9AA5B8; max-width:380px; margin:0 auto;">
                        Upload an image in Image Studio to run local TensorFlow inference and populate your session archive.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            for item in history[:4]:
                with st.container():
                    c_img, c_body, c_act = st.columns([0.85, 2.6, 0.95], vertical_alignment="center")
                    with c_img:
                        st.markdown(
                            f'<img src="data:image/jpeg;base64,{item["thumbnail_b64"]}" '
                            f'style="width:100%; height:72px; object-fit:cover; border-radius:10px; border:1px solid rgba(255,255,255,0.1);" '
                            f'alt="{html.escape(item["filename"])}"/>',
                            unsafe_allow_html=True,
                        )
                    with c_body:
                        st.markdown(
                            f"""
                            <div style="font-weight:600; color:#F4F5FA; font-size:0.95rem; margin-bottom:3px;">
                                “{html.escape(item['caption'])}”
                            </div>
                            <div class="vl-mono" style="font-size:0.7rem; color:#9AA5B8;">
                                {html.escape(item['filename'])} · {html.escape(item['run_name'])} · {item['timestamp']} · {item['latency_ms']:.0f} ms
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with c_act:
                        if st.button("Open", key=f"dash_open_{item['id']}", use_container_width=True):
                            open_history_entry_in_studio(item)
                            st.rerun()
                    st.markdown("<hr style='border:none; border-top:1px solid rgba(255,255,255,0.06); margin:0.65rem 0;'/>", unsafe_allow_html=True)

    with right_col:
        st.markdown(
            """
            <div style="margin-bottom:0.75rem;">
                <h3 style="margin:0; font-size:1.15rem;">Quick Actions</h3>
                <div style="font-size:0.82rem; color:#9AA5B8;">Jump directly into lab workflows</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="vl-card" style="padding:1.25rem; margin-bottom:0.85rem;">
                <div class="vl-mono" style="font-size:0.68rem; color:#39C6F2; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:4px;">01 · Inference</div>
                <div style="font-weight:600; color:#F4F5FA; margin-bottom:4px;">Analyze New Image</div>
                <div style="font-size:0.82rem; color:#9AA5B8;">Drop an image or pick a sample to run beam-search captioning and attention inspection.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Launch Image Studio →", type="primary", use_container_width=True, key="qa_studio"):
            navigate_to("studio")
            st.rerun()

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        st.markdown(
            """
            <div class="vl-card" style="padding:1.25rem; margin-bottom:0.85rem;">
                <div class="vl-mono" style="font-size:0.68rem; color:#A78BFA; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:4px;">02 · Archive</div>
                <div style="font-weight:600; color:#F4F5FA; margin-bottom:4px;">View Caption History</div>
                <div style="font-size:0.82rem; color:#9AA5B8;">Search, copy, export, or reopen captions generated during this session.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Visual Archive →", use_container_width=True, key="qa_history"):
            navigate_to("history")
            st.rerun()

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        st.markdown(
            """
            <div class="vl-card" style="padding:1.25rem; margin-bottom:0.85rem;">
                <div class="vl-mono" style="font-size:0.68rem; color:#36D399; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:4px;">03 · Architecture</div>
                <div style="font-weight:600; color:#F4F5FA; margin-bottom:4px;">Explore Model Intelligence</div>
                <div style="font-size:0.82rem; color:#9AA5B8;">Inspect the EfficientNetV2B0 → GRU Attention pipeline, evaluation metrics, and vocabulary.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Inspect Architecture →", use_container_width=True, key="qa_intel"):
            navigate_to("intelligence")
            st.rerun()
