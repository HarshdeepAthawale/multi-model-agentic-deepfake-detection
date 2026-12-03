"""Helpers shared by every page."""
import json
import os

import pandas as pd
import streamlit as st

import db
import engine
import persist


def secret(name: str):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name)


@st.cache_resource(show_spinner="Starting SENTINEL...")
def setup():
    """Runs once per server process: restore the database from Cloudflare R2, then open it."""
    persister = persist.Persister(db.DB_PATH, secret("BACKUP_URL"), secret("BACKUP_TOKEN"))
    persister.restore()
    db.init_db()
    db.set_change_hook(persister.request_backup)
    return persister


@st.cache_resource(show_spinner="Loading the model...")
def get_detector():
    return engine.Detector()


def current_user():
    return st.session_state.get("user")


def sees_everything(user) -> bool:
    return user["role"] in ("admin", "analyst")


def scope_user_id(user):
    """None means 'all scans'; operatives only see their own."""
    return None if sees_everything(user) else user["id"]


def verdict_box(verdict: str, text: str):
    {"DEEPFAKE": st.error, "SUSPICIOUS": st.warning, "AUTHENTIC": st.success}[verdict](text)


def render_result(res: dict, key: str = ""):
    verdict_box(res["verdict"], f"### {res['verdict']}  ·  risk {res['risk_score']:.1f}%")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Risk score", f"{res['risk_score']:.1f}%")
    c2.metric("Confidence", f"{res['confidence']:.1f}%")
    c3.metric("Frames analysed", res["detection"]["frames_analyzed"])
    c4.metric("Temporal consistency", f"{res['temporal_consistency']:.0f}%")
    if res["needs_review"]:
        st.info("Flagged for human review: the signal is mixed or the confidence is low.")
    st.markdown("**Why this verdict**")
    for line in res["explanations"]:
        st.markdown(f"- {line}")
    if res["media_type"] == "VIDEO":
        frames = pd.DataFrame({"fake probability": res["detection"]["p_fake_frames"]})
        frames.index.name = "frame"
        st.line_chart(frames)
    t = res["timings"]
    st.caption(
        f"SHA-256 `{res['sha256']}`  ·  {res['size_bytes'] / 1024:.0f} KB  ·  agents: perception {t['perception_ms']} ms, "
        f"detection {t['detection_ms']} ms, compression {t['compression_ms']} ms, cognitive {t['cognitive_ms']} ms"
    )
    st.download_button("Download report (JSON)", json.dumps(res, indent=2), file_name=f"{res['file_name']}.report.json",
                       mime="application/json", key=f"dl_{key or res['sha256']}")
