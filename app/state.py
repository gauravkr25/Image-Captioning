from __future__ import annotations

from datetime import datetime
from typing import Any
import uuid

import streamlit as st

from app.components import get_run_names


NAV_PAGES = [
    {"id": "overview", "label": "Overview", "icon": "◈", "title": "Research Overview", "crumb": "Workspace / Overview"},
    {"id": "studio", "label": "Image Studio", "icon": "✦", "title": "Image Studio", "crumb": "Workspace / Image Studio"},
    {"id": "history", "label": "Caption History", "icon": "◷", "title": "Your Visual Archive", "crumb": "Workspace / Caption History"},
    {"id": "intelligence", "label": "Model Intelligence", "icon": "❖", "title": "Inside the Intelligence", "crumb": "Workspace / Model Intelligence"},
]

DEFAULT_RUN_PREFERENCE = "flickr8k_gru_attn"


def get_default_run() -> str:
    runs = get_run_names()
    if DEFAULT_RUN_PREFERENCE in runs:
        return DEFAULT_RUN_PREFERENCE
    return runs[0] if runs else "smoke"


def init_state() -> None:
    """Initialize all frontend-only session state keys."""
    defaults: dict[str, Any] = {
        "vl_page": "overview",
        "vl_run_name": get_default_run(),
        "vl_beam_size": 3,
        "vl_reduced_motion": False,
        "vl_history": [],  # Session-only archive (in-memory)
        "vl_active_result": None,  # Currently displayed caption result dict
        "vl_active_image_bytes": None,
        "vl_active_image_name": None,
        "vl_active_image_meta": None,
        "vl_uploader_key": 0,
        "vl_studio_source": "upload",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def navigate_to(page_id: str) -> None:
    st.session_state["vl_page"] = page_id


def add_history_entry(
    *,
    caption: str,
    candidates: list[tuple[Any, ...]],
    latency_ms: float,
    run_name: str,
    beam_size: int,
    filename: str,
    image_bytes: bytes,
    thumbnail_b64: str,
    image_meta: dict[str, Any],
    token_attention: list[Any] | None = None,
) -> dict[str, Any]:
    """Append a real inference result to the frontend-only session history."""
    entry = {
        "id": str(uuid.uuid4())[:8],
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "date": datetime.now().strftime("%Y-%m-%d"),
        "caption": caption,
        "candidates": candidates,
        "latency_ms": float(latency_ms),
        "run_name": run_name,
        "beam_size": int(beam_size),
        "filename": filename,
        "image_bytes": image_bytes,
        "thumbnail_b64": thumbnail_b64,
        "image_meta": image_meta,
        "token_attention": token_attention or [],
    }
    st.session_state["vl_history"].insert(0, entry)
    # Cap in-memory session history to 50 items to keep RAM bounded
    if len(st.session_state["vl_history"]) > 50:
        st.session_state["vl_history"] = st.session_state["vl_history"][:50]
    return entry


def delete_history_entry(entry_id: str) -> None:
    st.session_state["vl_history"] = [
        item for item in st.session_state["vl_history"] if item["id"] != entry_id
    ]


def clear_history() -> None:
    st.session_state["vl_history"] = []


def open_history_entry_in_studio(entry: dict[str, Any]) -> None:
    """Restore a session history item into the Image Studio view."""
    st.session_state["vl_active_image_bytes"] = entry["image_bytes"]
    st.session_state["vl_active_image_name"] = entry["filename"]
    st.session_state["vl_active_image_meta"] = entry["image_meta"]
    st.session_state["vl_active_result"] = {
        "caption": entry["caption"],
        "candidates": entry["candidates"],
        "latency_ms": entry["latency_ms"],
        "token_attention": entry.get("token_attention", []),
        "run_name": entry["run_name"],
        "beam_size": entry["beam_size"],
        "timestamp": entry["timestamp"],
        "filename": entry["filename"],
    }
    st.session_state["vl_page"] = "studio"
