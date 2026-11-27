from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yaml
from PIL import Image

from src.inference import attention_overlay, load_bundle


@st.cache_resource
def get_run_names():
    model_root = Path("artifacts/models")
    if not model_root.exists():
        return ["smoke"]
    runs = sorted([p.name for p in model_root.iterdir() if p.is_dir()])
    return runs or ["smoke"]


@st.cache_resource
def get_bundle(run_name: str):
    return load_bundle(run_name)


@st.cache_data
def get_model_config(run_name: str) -> dict[str, Any]:
    config_path = Path("artifacts/models") / run_name / "config.yaml"
    if not config_path.exists():
        return {}
    try:
        return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


@st.cache_data
def get_tokenizer_summary(run_name: str) -> dict[str, Any]:
    tok_path = Path("artifacts/models") / run_name / "tokenizer.json"
    if not tok_path.exists():
        return {"exists": False, "vocab_size": None}
    try:
        data = json.loads(tok_path.read_text(encoding="utf-8"))
        word_to_id = data.get("word_to_id", {})
        return {
            "exists": True,
            "vocab_size": len(word_to_id) if isinstance(word_to_id, dict) else None,
        }
    except Exception:
        return {"exists": True, "vocab_size": None}


def check_run_availability(run_name: str) -> dict[str, Any]:
    """Check whether required local model artifacts exist for the given run."""
    model_dir = Path("artifacts/models") / run_name
    if not model_dir.exists():
        return {"ready": False, "label": "Artifacts Missing", "weights_file": None}
    tok_exists = (model_dir / "tokenizer.json").exists()
    weight_candidates = ["best.weights.h5", "weights.weights.h5", "last.weights.h5"]
    found_weight = next((w for w in weight_candidates if (model_dir / w).exists()), None)
    ready = bool(tok_exists and found_weight)
    return {
        "ready": ready,
        "label": "Model Ready" if ready else "Incomplete Weights",
        "weights_file": found_weight,
    }


@st.cache_data
def get_metrics(run_name: str):
    metrics_path = Path("artifacts/reports") / run_name / "metrics.json"
    if not metrics_path.exists():
        return {}
    with metrics_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data
def get_samples(run_name: str):
    samples_path = Path("artifacts/reports") / run_name / "samples.json"
    if not samples_path.exists():
        return {"samples": []}
    with samples_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def app_header():
    st.title("VisionLab AI — Image Intelligence")
    st.caption("Attention-based image captioning powered by EfficientNetV2B0 and a GRU decoder.")


def format_caption_result(result):
    caption = result.get("caption", "")
    return caption if caption else "No caption generated"


def render_attention_for_word(image, attention_map, word_index, word_label, alpha=0.5):
    if attention_map is None:
        return
    overlay = attention_overlay(image, attention_map, alpha=alpha)
    st.image(overlay, caption=f"{word_index + 1}. {word_label}", use_column_width=True)


def preview_top_words(tokenizer, top_n=10):
    if tokenizer is None or not hasattr(tokenizer, "word_to_id"):
        return pd.DataFrame({"word": [], "count": []})
    counts = {word: idx for word, idx in tokenizer.word_to_id.items() if not word.startswith("<")}
    rows = [{"word": word, "count": rank + 1} for word, rank in sorted(counts.items(), key=lambda item: item[1])[:top_n]]
    return pd.DataFrame(rows)


@st.cache_data
def get_sample_manifest():
    manifest_path = Path("artifacts/samples/manifest.json")
    if not manifest_path.exists():
        return []
    with manifest_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data
def get_sample_image(label: str):
    image_path = Path("artifacts/samples") / f"{label}.png"
    if not image_path.exists():
        return None
    with Image.open(image_path) as image:
        return image.copy()


def image_to_thumbnail_b64(pil_image: Image.Image, max_size: tuple[int, int] = (320, 240)) -> str:
    thumb = pil_image.copy().convert("RGB")
    thumb.thumbnail(max_size, Image.Resampling.LANCZOS)
    buf = BytesIO()
    thumb.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_styled_table(df: pd.DataFrame, max_rows: int = 50, float_fmt: str = "{:.4f}") -> None:
    """Render a DataFrame as a sleek dark glass HTML table (avoids pyarrow dependency issues)."""
    import html as _html

    if df is None or df.empty:
        return
    display_df = df.head(max_rows)
    headers = "".join(
        f"<th style='text-align:left; padding:10px 14px; font-family:JetBrains Mono,monospace; font-size:0.72rem; "
        f"text-transform:uppercase; letter-spacing:0.08em; color:#9AA5B8; border-bottom:1px solid rgba(255,255,255,0.1);'>"
        f"{_html.escape(str(col))}</th>"
        for col in display_df.columns
    )
    rows_html = []
    for _, row in display_df.iterrows():
        cells = []
        for val in row:
            if isinstance(val, float):
                cell_txt = float_fmt.format(val)
            else:
                cell_txt = str(val)
            cells.append(
                f"<td style='padding:9px 14px; font-size:0.84rem; color:#F4F5FA; border-bottom:1px solid rgba(255,255,255,0.05);'>"
                f"{_html.escape(cell_txt)}</td>"
            )
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    table_html = (
        "<div style='overflow-x:auto; border-radius:14px; border:1px solid rgba(255,255,255,0.09); "
        "background:rgba(18,26,43,0.65); margin:0.5rem 0 1rem 0;'>"
        "<table style='width:100%; border-collapse:collapse;'>"
        f"<thead><tr style='background:rgba(255,255,255,0.03);'>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render_copy_button(text: str, button_label: str = "Copy Caption", key_suffix: str = "main") -> None:
    """Render a real browser clipboard copy button styled to match VisionLab AI."""
    safe_json = json.dumps(text)
    html_code = f"""
    <div style="margin:0; padding:0;">
      <button id="copy-btn-{key_suffix}" style="
        width: 100%;
        padding: 9px 14px;
        border-radius: 11px;
        border: 1px solid rgba(255,255,255,0.12);
        background: rgba(255,255,255,0.055);
        color: #F4F5FA;
        font-family: 'Inter', -apple-system, sans-serif;
        font-size: 13.5px;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.2s ease;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 7px;
      "
      onmouseover="this.style.borderColor='rgba(57,198,242,0.5)'; this.style.background='rgba(255,255,255,0.09)';"
      onmouseout="this.style.borderColor='rgba(255,255,255,0.12)'; this.style.background='rgba(255,255,255,0.055)';"
      >
        <span id="copy-icon-{key_suffix}">⧉</span>
        <span id="copy-text-{key_suffix}">{button_label}</span>
      </button>
    </div>
    <script>
      const btn = document.getElementById("copy-btn-{key_suffix}");
      const txt = document.getElementById("copy-text-{key_suffix}");
      const icon = document.getElementById("copy-icon-{key_suffix}");
      btn.addEventListener("click", async () => {{
        const payload = {safe_json};
        try {{
          await navigator.clipboard.writeText(payload);
        }} catch (err) {{
          const ta = document.createElement("textarea");
          ta.value = payload;
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
        }}
        icon.textContent = "✓";
        txt.textContent = "Copied!";
        btn.style.borderColor = "rgba(54, 211, 153, 0.65)";
        btn.style.color = "#36D399";
        setTimeout(() => {{
          icon.textContent = "⧉";
          txt.textContent = "{button_label}";
          btn.style.borderColor = "rgba(255,255,255,0.12)";
          btn.style.color = "#F4F5FA";
        }}, 1800);
      }});
    </script>
    """
    components.html(html_code, height=44)
