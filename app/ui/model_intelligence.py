from __future__ import annotations

import html
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from app.components import (
    get_bundle,
    get_metrics,
    get_model_config,
    get_run_names,
    get_sample_manifest,
    get_samples,
    get_tokenizer_summary,
    render_styled_table,
)
from src.inference import attention_overlay, caption_image


PIPELINE_STAGES = [
    ("INPUT IMAGE", "RGB image resized to 224 × 224 and preprocessed", "#806BFF"),
    ("EFFICIENTNETV2B0 ENCODER", "Frozen CNN backbone extracts 7 × 7 × 1280 feature grid", "#6D74FF"),
    ("VISUAL FEATURE REPRESENTATION", "49 spatial region vectors projected into decoder space", "#5B7CFF"),
    ("GRU ATTENTION DECODER", "Bahdanau attention weights spatial regions per generated token", "#4BA4F9"),
    ("BEAM SEARCH", "Explores top-k candidate sequences (default beam width: 3)", "#39C6F2"),
    ("GENERATED CAPTION", "Detokenized natural-language image description", "#36D399"),
]


def _render_architecture_tab(run_name: str) -> None:
    cfg = get_model_config(run_name)
    tok = get_tokenizer_summary(run_name)

    backbone = cfg.get("encoder", {}).get("backbone", "EfficientNetV2B0")
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    decode_cfg = cfg.get("decode", {})

    model_type = model_cfg.get("type", "gru_attention")
    gru_units = model_cfg.get("gru_units", 512)
    embed_dim = model_cfg.get("embed_dim", 256)
    image_size = data_cfg.get("image_size", 224)
    max_len = data_cfg.get("max_len", 22)
    min_word_freq = data_cfg.get("min_word_freq", 5)
    beam_size = decode_cfg.get("beam_size", 3)
    vocab_size = tok.get("vocab_size")

    # Visual Architecture Pipeline
    pipe_col, info_col = st.columns([1.05, 1.35], gap="large")

    with pipe_col:
        nodes_html = []
        for idx, (title, desc, accent) in enumerate(PIPELINE_STAGES):
            nodes_html.append(
                f"""
                <div class="vl-pipeline-node" style="border-color: {accent}55;">
                    <div class="vl-mono" style="font-size:0.74rem; font-weight:600; color:{accent}; letter-spacing:0.08em;">
                        {html.escape(title)}
                    </div>
                    <div style="font-size:0.79rem; color:#9AA5B8; margin-top:4px;">
                        {html.escape(desc)}
                    </div>
                </div>
                """
            )
            if idx < len(PIPELINE_STAGES) - 1:
                nodes_html.append(
                    """
                    <div class="vl-pipeline-connector">
                        <div class="vl-pipeline-line"></div>
                    </div>
                    """
                )

        st.markdown(
            f"""
            <div class="vl-pipeline-wrap">
                <div class="vl-mono" style="font-size:0.7rem; color:#39C6F2; text-transform:uppercase; letter-spacing:0.12em; margin-bottom:1.1rem; text-align:center;">
                    Inference Pipeline Architecture
                </div>
                {''.join(nodes_html)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with info_col:
        # 6 Model Information Cards in 2x3 grid
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.markdown(
                f"""
                <div class="vl-card" style="margin-bottom:1rem; min-height:155px;">
                    <div class="vl-mono" style="font-size:0.68rem; color:#806BFF; text-transform:uppercase; letter-spacing:0.1em;">Image Encoder</div>
                    <h4 style="margin:6px 0 6px 0; font-size:1.05rem;">{html.escape(str(backbone))}</h4>
                    <div style="font-size:0.84rem; color:#9AA5B8; line-height:1.55;">
                        Extracts 49 spatial feature maps (<code style="color:#F4F5FA;">7×7×1280</code>) from {image_size}×{image_size} RGB inputs using ImageNet-pretrained weights.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="vl-card" style="margin-bottom:1rem; min-height:155px;">
                    <div class="vl-mono" style="font-size:0.68rem; color:#39C6F2; text-transform:uppercase; letter-spacing:0.1em;">Caption Decoder</div>
                    <h4 style="margin:6px 0 6px 0; font-size:1.05rem;">{"GRU Sequence Decoder" if model_type == "gru_attention" else "Transformer Decoder"}</h4>
                    <div style="font-size:0.84rem; color:#9AA5B8; line-height:1.55;">
                        Autoregressive token decoder configured with <code style="color:#F4F5FA;">embed_dim={embed_dim}</code> and <code style="color:#F4F5FA;">gru_units={gru_units}</code>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div class="vl-card" style="margin-bottom:1rem; min-height:155px;">
                    <div class="vl-mono" style="font-size:0.68rem; color:#36D399; text-transform:uppercase; letter-spacing:0.1em;">Training Dataset</div>
                    <h4 style="margin:6px 0 6px 0; font-size:1.05rem;">Flickr8k</h4>
                    <div style="font-size:0.84rem; color:#9AA5B8; line-height:1.55;">
                        Paired natural photographs and human-authored descriptions used offline to train the decoder weights.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c2:
            st.markdown(
                """
                <div class="vl-card" style="margin-bottom:1rem; min-height:155px;">
                    <div class="vl-mono" style="font-size:0.68rem; color:#A78BFA; text-transform:uppercase; letter-spacing:0.1em;">Attention Mechanism</div>
                    <h4 style="margin:6px 0 6px 0; font-size:1.05rem;">Bahdanau Spatial Attention</h4>
                    <div style="font-size:0.84rem; color:#9AA5B8; line-height:1.55;">
                        Computes dynamic attention weights over the 7×7 spatial grid at each step so the decoder focuses on relevant image regions.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="vl-card" style="margin-bottom:1rem; min-height:155px;">
                    <div class="vl-mono" style="font-size:0.68rem; color:#39C6F2; text-transform:uppercase; letter-spacing:0.1em;">Beam Search Decoding</div>
                    <h4 style="margin:6px 0 6px 0; font-size:1.05rem;">Beam Width: {beam_size}</h4>
                    <div style="font-size:0.84rem; color:#9AA5B8; line-height:1.55;">
                        Maintains the top candidate caption sequences at each decoding step instead of greedy single-token selection.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            vocab_str = f"{vocab_size:,} tokens" if vocab_size else "Unavailable"
            st.markdown(
                f"""
                <div class="vl-card" style="margin-bottom:1rem; min-height:155px;">
                    <div class="vl-mono" style="font-size:0.68rem; color:#A78BFA; text-transform:uppercase; letter-spacing:0.1em;">Run Configuration</div>
                    <h4 style="margin:6px 0 6px 0; font-size:1.05rem;">{html.escape(run_name)}</h4>
                    <div style="font-size:0.84rem; color:#9AA5B8; line-height:1.55;">
                        Max caption length (config): <code style="color:#F4F5FA;">{max_len}</code> · Min word freq: <code style="color:#F4F5FA;">{min_word_freq}</code> · Vocab: <code style="color:#F4F5FA;">{vocab_str}</code>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Training-Time vs Inference-Time Transparency Card
        st.markdown(
            """
            <div class="vl-card-elevated" style="border-color: rgba(57, 198, 242, 0.25);">
                <div class="vl-mono" style="font-size:0.7rem; color:#39C6F2; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.5rem;">
                    Training-Time vs. Inference-Time Boundary
                </div>
                <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap:16px; font-size:0.84rem; color:#9AA5B8; line-height:1.55;">
                    <div>
                        <strong style="color:#F4F5FA;">Training-Time (Offline):</strong><br/>
                        Vocabulary construction, Flickr8k feature caching, teacher-forced decoder optimization, and test-split evaluation were performed offline.
                    </div>
                    <div>
                        <strong style="color:#F4F5FA;">Inference-Time (Live in App):</strong><br/>
                        This application runs strictly frozen forward-pass inference on uploaded images using saved weights. It does not perform real-time training or fine-tuning.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if cfg:
        with st.expander(f"Inspect raw config.yaml ({run_name})", expanded=False):
            st.json(cfg)


def _render_attention_viewer_tab(run_name: str) -> None:
    """Preserve and elevate the full Attention Viewer workflow from 2_Attention_Viewer.py."""
    st.markdown(
        """
        <div style="margin-bottom:0.9rem;">
            <h3 style="margin:0; font-size:1.15rem;">Spatial Attention Viewer</h3>
            <div style="font-size:0.86rem; color:#9AA5B8;">Where was the model looking when it wrote each word?</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ctrl1, ctrl2, ctrl3 = st.columns(3)
    with ctrl1:
        beam_size = st.slider("Beam width", 1, 5, 3, key="attn_tab_beam")
    with ctrl2:
        colormap = st.selectbox("Heatmap colormap", ["viridis", "plasma", "magma", "inferno", "cividis"], key="attn_tab_cmap")
    with ctrl3:
        alpha = st.slider("Heatmap opacity", 0.2, 0.9, 0.55, step=0.05, key="attn_tab_alpha")

    uploaded = st.file_uploader(
        "Upload an image to inspect per-token attention maps",
        type=["jpg", "jpeg", "png", "webp"],
        key="attn_tab_uploader",
    )

    image = None
    if uploaded is not None:
        if uploaded.size > 10 * 1024 * 1024:
            st.error("Uploaded image exceeds 10 MB. Please choose a smaller file.")
            return
        try:
            image = Image.open(BytesIO(uploaded.getvalue())).convert("RGB")
        except Exception:
            st.error("The uploaded file could not be decoded as an image.")
            return

    if image is None:
        st.info("Upload an image above to generate a caption and inspect its per-word 7×7 spatial attention maps.")
        return

    with st.spinner("Computing caption and spatial attention maps…"):
        bundle = get_bundle(run_name)
        result = caption_image(bundle, image, beam_size=beam_size, return_attention=True)

    candidate_caption = result.get("caption", "")
    words = [w for w in candidate_caption.split() if w]
    if not words:
        st.warning("The generated caption is empty, so there are no attention maps to display.")
        return

    token_attention = result.get("token_attention", [])
    max_idx = min(len(words), len(token_attention)) - 1
    if max_idx < 0:
        st.warning("Attention maps were not returned for this model run.")
        return

    word_index = st.slider("Select caption word", 0, max_idx, 0, key="attn_tab_word", disabled=(max_idx == 0))
    attention_map = token_attention[word_index]

    col_orig, col_heat = st.columns(2, gap="large")
    with col_orig:
        st.image(image, caption="Original Input Image", use_column_width=True)
    with col_heat:
        panel = attention_overlay(image, attention_map, alpha=alpha, colormap=colormap)
        st.image(panel, caption=f"Word {word_index + 1}: '{words[word_index]}' ({colormap}, α={alpha:.2f})", use_column_width=True)

    st.markdown(
        f"""
        <div class="vl-card" style="padding:1rem 1.25rem; margin-top:0.5rem;">
            <div class="vl-mono" style="font-size:0.7rem; color:#9AA5B8;">INFERRED CAPTION</div>
            <div style="font-family:'Space Grotesk',sans-serif; font-size:1.15rem; font-weight:600; color:#F4F5FA; margin-top:4px;">
                “{html.escape(candidate_caption)}”
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_evaluation_tab() -> None:
    """Preserve and elevate 3_Model_Comparison.py using only real artifacts/reports files."""
    st.markdown(
        """
        <div style="margin-bottom:0.9rem;">
            <h3 style="margin:0; font-size:1.15rem;">Offline Evaluation &amp; Run Comparison</h3>
            <div style="font-size:0.86rem; color:#9AA5B8;">Displays saved evaluation artifacts from <code>artifacts/reports/&lt;run&gt;/</code>. No metrics are fabricated.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    runs = get_run_names()
    default_sel = [r for r in ["flickr8k_gru_attn", "flickr8k_gpu_full"] if r in runs] or runs[: min(2, len(runs))]
    selected_runs = st.multiselect("Runs to compare", runs, default=default_sel, key="eval_tab_runs")
    if not selected_runs:
        st.info("Select at least one model run to inspect its evaluation report.")
        return

    metric_keys = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L", "CIDEr"]
    rows = []
    for r in selected_runs:
        metrics = get_metrics(r)
        if metrics:
            row = {"run": r}
            for key in metric_keys:
                row[key] = float(metrics.get(key, 0.0))
            rows.append(row)

    if rows:
        metrics_df = pd.DataFrame(rows)
        render_styled_table(metrics_df, float_fmt="{:.4f}")

        # Dark Plotly grouped bar chart
        fig = go.Figure()
        palette = ["#806BFF", "#39C6F2", "#36D399", "#A78BFA", "#FB7185"]
        for i, row in enumerate(rows):
            fig.add_trace(
                go.Bar(
                    name=row["run"],
                    x=metric_keys,
                    y=[row[k] for k in metric_keys],
                    marker_color=palette[i % len(palette)],
                )
            )
        fig.update_layout(
            barmode="group",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(18,26,43,0.45)",
            font=dict(color="#F4F5FA", family="Inter, sans-serif"),
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            yaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
            height=340,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No saved evaluation metrics (`metrics.json`) were found for the selected run(s).")

    for r in selected_runs:
        history_path = Path("artifacts/reports") / r / "history.csv"
        if history_path.exists():
            try:
                history_df = pd.read_csv(history_path)
            except Exception:
                history_df = pd.DataFrame()
            if not history_df.empty and "epoch" in history_df.columns:
                st.markdown(f"#### Training Curve — `{r}`")
                fig_h = go.Figure()
                y_cols = [c for c in history_df.columns if c != "epoch"]
                colors = ["#806BFF", "#39C6F2", "#36D399", "#A78BFA"]
                for idx, col in enumerate(y_cols):
                    fig_h.add_trace(
                        go.Scatter(
                            x=history_df["epoch"],
                            y=history_df[col],
                            mode="lines+markers",
                            name=col,
                            line=dict(color=colors[idx % len(colors)], width=2.4),
                        )
                    )
                fig_h.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(18,26,43,0.45)",
                    font=dict(color="#F4F5FA", family="Inter, sans-serif"),
                    margin=dict(l=20, r=20, t=20, b=20),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
                    xaxis=dict(title="Epoch", gridcolor="rgba(255,255,255,0.05)"),
                    height=280,
                )
                st.plotly_chart(fig_h, use_container_width=True)


def _render_dataset_tab(run_name: str) -> None:
    """Preserve and elevate 4_Dataset_and_Vocab.py."""
    st.markdown(
        """
        <div style="margin-bottom:0.9rem;">
            <h3 style="margin:0; font-size:1.15rem;">Dataset &amp; Vocabulary Summary</h3>
            <div style="font-size:0.86rem; color:#9AA5B8;">Flickr8k vocabulary overview, local sample gallery, and saved evaluation predictions.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tok_summary = get_tokenizer_summary(run_name)
    vocab_size = tok_summary.get("vocab_size")
    if vocab_size:
        st.markdown(
            f"""
            <div class="vl-metric-card" style="max-width:300px; margin-bottom:1.1rem;">
                <div class="vl-metric-label">Tokenizer Vocabulary Size</div>
                <div class="vl-metric-value">{vocab_size:,}</div>
                <div class="vl-metric-sub">Run: {html.escape(run_name)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Tokenizer vocabulary metadata is unavailable for this run.")

    sample_manifest = get_sample_manifest()
    if sample_manifest:
        st.markdown("#### Local Sample Gallery")
        cols = st.columns(3, gap="medium")
        for idx, item in enumerate(sample_manifest[:6]):
            with cols[idx % 3]:
                image_path = Path("artifacts/samples") / item["image"]
                if image_path.exists():
                    st.image(str(image_path), caption=item["scene"].replace("_", " ").title(), use_column_width=True)
                    st.caption(item["caption"])

    samples = get_samples(run_name)
    rows = samples.get("samples", [])
    if rows:
        st.markdown("#### Saved Test-Split Sample Predictions")
        sample_df = pd.DataFrame(rows)
        display_cols = [c for c in ["image_id", "CIDEr", "prediction"] if c in sample_df.columns]
        render_styled_table(sample_df[display_cols] if display_cols else sample_df, max_rows=25, float_fmt="{:.4f}")
    else:
        st.caption("No `samples.json` report is available for this run.")


def render_model_intelligence() -> None:
    """Render the Model Intelligence page."""
    run_name = st.session_state.get("vl_run_name", "flickr8k_gru_attn")

    st.markdown(
        """
        <div style="margin-bottom:1.25rem;">
            <h2 style="margin:0 0 4px 0; font-size:1.55rem;">Inside the Intelligence</h2>
            <div style="font-size:0.92rem; color:#9AA5B8;">
                Explore the architecture behind visual understanding and natural-language generation.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_arch, tab_attn, tab_eval, tab_data = st.tabs(
        [
            "❖ Architecture & Pipeline",
            "◎ Attention Viewer",
            "▤ Evaluation & Runs",
            "☷ Dataset & Vocabulary",
        ]
    )

    with tab_arch:
        _render_architecture_tab(run_name)
    with tab_attn:
        _render_attention_viewer_tab(run_name)
    with tab_eval:
        _render_evaluation_tab()
    with tab_data:
        _render_dataset_tab(run_name)
