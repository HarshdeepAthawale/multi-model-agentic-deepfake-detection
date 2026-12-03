import streamlit as st

import agents
import db
import shared

MAX_FILES = 10

user = shared.current_user()
detector = shared.get_detector()

st.title("Scanner")
st.caption("Upload face images or short videos. Each file runs through the four agents: "
           "Perception, Detection, Compression and Cognitive.")

use_face_crop = st.toggle(
    "Crop the face before analysis",
    value=True,
    help="The model was trained on tightly framed face photos, so cropping helps on full-frame photos. "
         "Turn it off for images that are already a face crop.",
)
files = st.file_uploader(
    f"Images (JPG, PNG, WEBP) or videos (MP4, MOV, AVI, WEBM), up to {MAX_FILES} files, 25 MB each",
    type=["jpg", "jpeg", "png", "webp", "bmp", "mp4", "mov", "avi", "webm", "mkv"],
    accept_multiple_files=True,
)

if files and st.button("Run scan", type="primary"):
    batch = files[:MAX_FILES]
    if len(files) > MAX_FILES:
        st.warning(f"Only the first {MAX_FILES} files will be scanned.")
    bar = st.progress(0.0, text="Starting...")
    results, errors = [], []
    for i, f in enumerate(batch):
        bar.progress(i / len(batch), text=f"Analysing {f.name} ({i + 1}/{len(batch)})")
        data = f.getvalue()
        if len(data) > agents.MAX_BYTES:
            errors.append((f.name, "File is larger than 25 MB."))
            continue
        try:
            res = agents.run_pipeline(detector, data, f.name, use_face_crop)
            res["scan_id"] = db.add_scan(user["id"], res, data)
            results.append(res)
        except Exception as e:  # unreadable or unsupported file
            errors.append((f.name, str(e)))
    bar.progress(1.0, text="Done")
    db.audit(user["id"], "scan", f"{len(results)} ok, {len(errors)} failed")
    st.session_state["last_scan"] = {"results": results, "errors": errors}

last = st.session_state.get("last_scan")
if last:
    for name, message in last["errors"]:
        st.error(f"**{name}**: {message}")
    for res in last["results"]:
        with st.expander(f"{res['file_name']}  ·  {res['verdict']}  ·  {res['scan_id']}", expanded=len(last["results"]) == 1):
            shared.render_result(res, key=res["scan_id"])
