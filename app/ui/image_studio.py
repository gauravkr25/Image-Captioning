from __future__ import annotations

from datetime import datetime
import html
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from app.components import (
    check_run_availability,
    format_caption_result,
    get_bundle,
    get_run_names,
    get_sample_manifest,
    image_to_thumbnail_b64,
    render_copy_button,
    render_styled_table,
)
from app.state import add_history_entry
from src.inference import attention_overlay, caption_image


MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB — matches existing backend/app rule
ACCEPTED_TYPES = ["jpg", "jpeg", "png", "webp"]


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _render_scanning_loader(run_name: str, beam_size: int) -> str:
    """Return HTML for the animated laboratory scanning overlay (visual UI stages only)."""
    return f"""
    <div class="vl-scanner-box" role="status" aria-live="polite">
        <div class="vl-scan-beam"></div>
        <div style="display:flex; align-items:center; gap:16px;">
            <div class="vl-spinner-ring"></div>
            <div>
                <div style="font-family:'Space Grotesk',sans-serif; font-size:1.1rem; font-weight:600; color:#F4F5FA;">
                    Running Neural Caption Inference…
                </div>
                <div class="vl-mono" style="font-size:0.74rem; color:#9AA5B8; margin-top:3px;">
                    Model: <span style="color:#A78BFA;">{html.escape(run_name)}</span> · Beam Width: {beam_size} · Local TensorFlow
                </div>
            </div>
        </div>
        <div class="vl-indeterminate-bar">
            <div class="vl-indeterminate-fill"></div>
        </div>
        <div class="vl-stage-pills">
            <span class="vl-stage-pill">01 · Preparing image</span>
            <span class="vl-stage-pill">02 · Extracting visual features</span>
            <span class="vl-stage-pill">03 · Processing attention</span>
            <span class="vl-stage-pill">04 · Generating caption</span>
        </div>
        <div style="font-size:0.72rem; color:#657187; margin-top:0.75rem;">
            Pipeline stages shown for reference while local model inference executes.
        </div>
    </div>
    """


def _clear_studio_image() -> None:
    st.session_state["vl_active_image_bytes"] = None
    st.session_state["vl_active_image_name"] = None
    st.session_state["vl_active_image_meta"] = None
    st.session_state["vl_active_result"] = None
    st.session_state["vl_uploader_key"] = st.session_state.get("vl_uploader_key", 0) + 1


def _run_inference(pil_image: Image.Image, image_bytes: bytes, filename: str, image_meta: dict, run_name: str, beam_size: int) -> None:
    """Execute real local TensorFlow inference via src.inference.caption_image."""
    loader_slot = st.empty()
    loader_slot.markdown(_render_scanning_loader(run_name, beam_size), unsafe_allow_html=True)
    try:
        bundle = get_bundle(run_name)
        result = caption_image(bundle, pil_image, beam_size=beam_size, return_attention=True)
    except Exception as exc:
        loader_slot.empty()
        st.error(f"Inference failed for run '{run_name}': {exc}")
        return
    loader_slot.empty()

    caption_text = format_caption_result(result)
    thumb_b64 = image_to_thumbnail_b64(pil_image)

    entry = add_history_entry(
        caption=caption_text,
        candidates=result.get("candidates", []),
        latency_ms=result.get("latency_ms", 0.0),
        run_name=run_name,
        beam_size=beam_size,
        filename=filename,
        image_bytes=image_bytes,
        thumbnail_b64=thumb_b64,
        image_meta=image_meta,
        token_attention=result.get("token_attention", []),
    )

    st.session_state["vl_active_result"] = {
        "caption": caption_text,
        "candidates": result.get("candidates", []),
        "latency_ms": result.get("latency_ms", 0.0),
        "token_attention": result.get("token_attention", []),
        "run_name": run_name,
        "beam_size": beam_size,
        "timestamp": entry["timestamp"],
        "filename": filename,
    }


def render_image_studio() -> None:
    """Render the two-column Image Studio workspace."""
    runs = get_run_names()
    run_name = st.session_state.get("vl_run_name", runs[0])
    if run_name not in runs:
        run_name = runs[0]
        st.session_state["vl_run_name"] = run_name

    availability = check_run_availability(run_name)
    manifest = get_sample_manifest()

    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    # ------------------------------------------------------------------
    # LEFT COLUMN: Upload Zone, Sample Picker, Image Preview & Metadata
    # ------------------------------------------------------------------
    with left_col:
        st.markdown(
            """
            <div style="margin-bottom:0.75rem;">
                <h3 style="margin:0; font-size:1.15rem;">Visual Input</h3>
                <div style="font-size:0.84rem; color:#9AA5B8;">Upload an image or load a local lab sample for caption generation.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        source_mode = st.radio(
            "Input source",
            options=["Upload Image", "Lab Samples"],
            horizontal=True,
            label_visibility="collapsed",
            key="studio_input_mode",
        )

        upload_error: str | None = None

        if source_mode == "Upload Image":
            if st.session_state.get("vl_active_image_bytes") is None:
                st.markdown(
                    """
                    <div class="vl-dropzone-header">
                        <div style="font-size:2rem; margin-bottom:0.35rem; background:linear-gradient(135deg,#806BFF,#39C6F2); -webkit-background-clip:text; -webkit-text-fill-color:transparent;">⇪</div>
                        <div style="font-family:'Space Grotesk',sans-serif; font-size:1.15rem; font-weight:600; color:#F4F5FA; margin-bottom:0.3rem;">
                            Drop your image into the lab
                        </div>
                        <div style="font-size:0.85rem; color:#9AA5B8; margin-bottom:0.55rem;">
                            Upload an image to generate an intelligent natural-language description.
                        </div>
                        <div class="vl-mono" style="font-size:0.7rem; color:#657187;">
                            Accepted: JPG · JPEG · PNG · WEBP &nbsp;|&nbsp; Max size: 10 MB
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            uploaded = st.file_uploader(
                "Browse or drag an image file",
                type=ACCEPTED_TYPES,
                key=f"vl_uploader_{st.session_state.get('vl_uploader_key', 0)}",
                label_visibility="collapsed",
            )

            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                if len(raw_bytes) > MAX_UPLOAD_BYTES:
                    upload_error = "Uploaded image exceeds 10 MB. Please choose a smaller file."
                else:
                    try:
                        img_check = Image.open(BytesIO(raw_bytes))
                        img_format = img_check.format or Path(uploaded.name).suffix.lstrip(".").upper() or "IMAGE"
                        width, height = img_check.size
                        img_check.convert("RGB")
                        # Only reset previous result if this is a different image
                        if raw_bytes != st.session_state.get("vl_active_image_bytes"):
                            st.session_state["vl_active_image_bytes"] = raw_bytes
                            st.session_state["vl_active_image_name"] = uploaded.name
                            st.session_state["vl_active_image_meta"] = {
                                "width": width,
                                "height": height,
                                "format": img_format,
                                "size_bytes": len(raw_bytes),
                            }
                            st.session_state["vl_active_result"] = None
                    except Exception:
                        upload_error = "The uploaded file could not be decoded as a valid image."
        else:
            if not manifest:
                st.info("No local sample images found in `artifacts/samples/manifest.json`.")
            else:
                sample_names = [item["scene"] for item in manifest]
                chosen_scene = st.selectbox(
                    "Choose a sample scene",
                    options=sample_names,
                    format_func=lambda s: s.replace("_", " ").title(),
                    key="studio_sample_select",
                )
                if st.button("Load Selected Sample", use_container_width=True, key="load_sample_btn"):
                    sample_item = next(item for item in manifest if item["scene"] == chosen_scene)
                    sample_path = Path("artifacts/samples") / sample_item["image"]
                    if sample_path.exists():
                        raw_bytes = sample_path.read_bytes()
                        with Image.open(BytesIO(raw_bytes)) as s_img:
                            width, height = s_img.size
                            img_format = s_img.format or "PNG"
                        st.session_state["vl_active_image_bytes"] = raw_bytes
                        st.session_state["vl_active_image_name"] = sample_item["image"]
                        st.session_state["vl_active_image_meta"] = {
                            "width": width,
                            "height": height,
                            "format": img_format,
                            "size_bytes": len(raw_bytes),
                        }
                        st.session_state["vl_active_result"] = None
                        st.rerun()
                    else:
                        upload_error = f"Sample file not found: {sample_path}"

        if upload_error:
            st.error(upload_error)

        # Image Preview Panel
        active_bytes = st.session_state.get("vl_active_image_bytes")
        active_name = st.session_state.get("vl_active_image_name") or "image"
        active_meta = st.session_state.get("vl_active_image_meta") or {}

        active_pil: Image.Image | None = None
        if active_bytes is not None:
            try:
                active_pil = Image.open(BytesIO(active_bytes)).convert("RGB")
            except Exception:
                st.error("Unable to render image preview.")
                _clear_studio_image()
                active_pil = None

        if active_pil is not None:
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            st.image(active_pil, use_column_width=True)

            dims = f"{active_meta.get('width', active_pil.width)} × {active_meta.get('height', active_pil.height)} px"
            fmt = active_meta.get("format", "RGB")
            size_str = _format_bytes(active_meta.get("size_bytes", len(active_bytes)))

            st.markdown(
                f"""
                <div style="
                    display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px;
                    padding:0.7rem 0.95rem; margin-top:0.4rem; margin-bottom:0.85rem;
                    background:rgba(255,255,255,0.035); border:1px solid rgba(255,255,255,0.08); border-radius:12px;
                ">
                    <div class="vl-mono" style="font-size:0.75rem; color:#F4F5FA; overflow:hidden; text-overflow:ellipsis;">
                        {html.escape(active_name)}
                    </div>
                    <div class="vl-mono" style="font-size:0.71rem; color:#9AA5B8;">
                        {html.escape(dims)} · {html.escape(str(fmt))} · {html.escape(size_str)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            btn_analyze, btn_replace = st.columns([1.6, 1.0])
            with btn_analyze:
                analyze_clicked = st.button(
                    "✦  Analyze Image",
                    type="primary",
                    use_container_width=True,
                    disabled=not availability["ready"],
                    key="studio_analyze_btn",
                )
            with btn_replace:
                if st.button("✕  Remove / Replace", use_container_width=True, key="studio_clear_img"):
                    _clear_studio_image()
                    st.rerun()
        else:
            analyze_clicked = False

    # ------------------------------------------------------------------
    # RIGHT COLUMN: Parameters, Scanning Loader & Editorial Caption Results
    # ------------------------------------------------------------------
    with right_col:
        st.markdown(
            """
            <div style="margin-bottom:0.75rem;">
                <h3 style="margin:0; font-size:1.15rem;">Inference Controls &amp; Output</h3>
                <div style="font-size:0.84rem; color:#9AA5B8;">Configure beam search decoding and inspect the generated caption.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Inference Parameters Card
        p1, p2 = st.columns([1.25, 1.0])
        with p1:
            selected_run = st.selectbox(
                "Model Run",
                options=runs,
                index=runs.index(run_name),
                key="studio_run_select",
            )
            if selected_run != run_name:
                st.session_state["vl_run_name"] = selected_run
                run_name = selected_run
        with p2:
            beam_size = st.slider(
                "Beam Width",
                min_value=1,
                max_value=5,
                value=int(st.session_state.get("vl_beam_size", 3)),
                key="studio_beam_slider",
                help="Number of candidate sequences tracked during beam search.",
            )
            st.session_state["vl_beam_size"] = beam_size

        # Trigger real inference when clicked
        if analyze_clicked and active_pil is not None and active_bytes is not None:
            _run_inference(active_pil, active_bytes, active_name, active_meta, run_name, beam_size)
            st.rerun()

        active_result = st.session_state.get("vl_active_result")

        if active_result is None:
            st.markdown(
                """
                <div class="vl-card" style="margin-top:0.85rem;">
                    <div class="vl-mono" style="font-size:0.7rem; color:#39C6F2; letter-spacing:0.1em; text-transform:uppercase; margin-bottom:0.55rem;">
                        How VisionLab Analyzes Images
                    </div>
                    <div style="font-size:0.88rem; color:#9AA5B8; line-height:1.65;">
                        1. Your image is resized to <code style="color:#F4F5FA;">224×224</code> and normalized for <strong style="color:#F4F5FA;">EfficientNetV2B0</strong>.<br/>
                        2. The encoder extracts <code style="color:#F4F5FA;">7×7×1280</code> spatial visual features.<br/>
                        3. The <strong style="color:#F4F5FA;">GRU Attention Decoder</strong> attends to spatial regions while generating tokens.<br/>
                        4. <strong style="color:#F4F5FA;">Beam Search</strong> selects the highest-scoring natural-language sequence.
                    </div>
                    <div style="margin-top:1rem; padding-top:0.85rem; border-top:1px solid rgba(255,255,255,0.08); font-size:0.8rem; color:#657187;">
                        Select an image on the left and press <strong style="color:#A78BFA;">Analyze Image</strong> to run local inference.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            caption_text = active_result.get("caption", "")
            latency_ms = float(active_result.get("latency_ms", 0.0))
            res_run = active_result.get("run_name", run_name)
            res_beam = active_result.get("beam_size", beam_size)
            res_ts = active_result.get("timestamp", datetime.now().strftime("%H:%M:%S"))
            res_file = active_result.get("filename", active_name)

            # Editorial Result Card
            st.markdown(
                f"""
                <div class="vl-result-shell" style="margin-top:0.85rem;">
                    <div class="vl-result-inner">
                        <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px;">
                            <span class="vl-pill vl-pill-success">
                                <span class="vl-dot"></span>
                                <span>Caption Generated</span>
                            </span>
                            <span class="vl-mono" style="font-size:0.72rem; color:#9AA5B8;">
                                {latency_ms:.0f} ms · {html.escape(res_ts)}
                            </span>
                        </div>
                        <div class="vl-caption-quote">“{html.escape(caption_text)}”</div>
                        <div style="display:flex; flex-wrap:wrap; gap:8px; padding-top:0.75rem; border-top:1px solid rgba(255,255,255,0.08);">
                            <span class="vl-pill">Run: {html.escape(res_run)}</span>
                            <span class="vl-pill">Beam: {res_beam}</span>
                            <span class="vl-pill">Words: {len(caption_text.split())}</span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Interactive Result Actions: Copy, Download TXT, Reanalyze, Clear
            txt_payload = (
                f"VisionLab AI — Generated Caption\n"
                f"Image: {res_file}\n"
                f"Model Run: {res_run}\n"
                f"Beam Width: {res_beam}\n"
                f"Latency: {latency_ms:.1f} ms\n"
                f"Timestamp: {res_ts}\n\n"
                f"Caption:\n{caption_text}\n"
            )
            dl_stem = Path(res_file).stem or "caption"

            act1, act2 = st.columns(2)
            with act1:
                render_copy_button(caption_text, button_label="Copy Caption", key_suffix="studio_result")
            with act2:
                st.download_button(
                    "↓  Download TXT",
                    data=txt_payload.encode("utf-8"),
                    file_name=f"{dl_stem}_caption.txt",
                    mime="text/plain",
                    use_container_width=True,
                    key="studio_download_txt",
                )

            act3, act4 = st.columns(2)
            with act3:
                if st.button("↻  Reanalyze Image", use_container_width=True, disabled=active_pil is None, key="studio_reanalyze"):
                    if active_pil is not None and active_bytes is not None:
                        _run_inference(active_pil, active_bytes, active_name, active_meta, run_name, beam_size)
                        st.rerun()
            with act4:
                if st.button("✦  Analyze Another Image", use_container_width=True, key="studio_another"):
                    _clear_studio_image()
                    st.rerun()

            # Beam Candidates (real output from src.inference.caption_image)
            candidates = active_result.get("candidates", [])
            if candidates:
                with st.expander(f"Beam Search Candidates ({len(candidates)})", expanded=False):
                    cand_rows = [
                        {"Rank": idx + 1, "Caption": cap, "Log-Prob Score": round(float(score), 4)}
                        for idx, (cap, score, *_) in enumerate(candidates[:5])
                    ]
                    render_styled_table(pd.DataFrame(cand_rows))

            # Inline Token Attention Inspector (real 7x7 maps from src.inference)
            token_attention = active_result.get("token_attention", [])
            words = [w for w in caption_text.split() if w]
            if active_pil is not None and token_attention and words:
                with st.expander("Spatial Attention Map Inspector", expanded=False):
                    max_idx = min(len(words), len(token_attention)) - 1
                    if max_idx >= 0:
                        w_col, c_col = st.columns([1.4, 1.0])
                        with w_col:
                            word_idx = st.slider(
                                "Inspect token attention",
                                min_value=0,
                                max_value=max_idx,
                                value=0,
                                key="studio_attn_word",
                                disabled=(max_idx == 0),
                            )
                        with c_col:
                            cmap = st.selectbox(
                                "Colormap",
                                options=["viridis", "plasma", "magma", "inferno", "cividis"],
                                key="studio_attn_cmap",
                            )
                        overlay = attention_overlay(active_pil, token_attention[word_idx], alpha=0.55, colormap=cmap)
                        st.image(
                            overlay,
                            caption=f"Token {word_idx + 1}: '{words[word_idx]}' — spatial attention overlay",
                            use_column_width=True,
                        )
