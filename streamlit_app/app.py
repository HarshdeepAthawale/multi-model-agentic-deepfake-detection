"""SENTINEL: upload a face image or video and get a deepfake verdict with reasons, metrics and a heatmap."""
import streamlit as st

import agents
import shared

st.set_page_config(page_title="SENTINEL", page_icon="🛡️", layout="wide")

st.title("SENTINEL")
st.caption("Upload a face image or a short video. Four agents (Perception, Detection, Compression, Cognitive) "
           "check whether it is real or AI-generated, and explain why.")

detector = shared.get_detector()

use_face_crop = st.toggle(
    "Crop the face before analysis",
    value=True,
    help="The model was trained on tightly framed face photos. Turn this off if the image is already a face crop.",
)
upload = st.file_uploader(
    "Image (JPG, PNG, WEBP) or video (MP4, MOV, AVI, WEBM), up to 25 MB",
    type=["jpg", "jpeg", "png", "webp", "bmp", "mp4", "mov", "avi", "webm", "mkv"],
)

if upload:
    data = upload.getvalue()
    if len(data) > agents.MAX_BYTES:
        st.error("That file is larger than 25 MB.")
        st.stop()

    with st.spinner("Running the four agents..."):
        try:
            res = agents.run_pipeline(detector, data, upload.name, use_face_crop)
            crop, heat, class_idx = agents.explain(detector, data, upload.name, res)
        except Exception as e:
            st.error(f"Could not analyse this file: {e}")
            st.stop()

    left, right = st.columns([1, 2])
    with left:
        if res["media_type"] == "IMAGE":
            st.image(data, caption="Uploaded image", use_container_width=True)
        else:
            st.video(data)
    with right:
        shared.render_result(res, key=res["sha256"][:12])

    st.subheader("Where the model looked")
    a, b = st.columns(2)
    a.image(crop, caption="Region analysed", use_container_width=True)
    b.image(heat, caption=f"Heatmap for the '{('fake', 'real')[class_idx]}' decision (warm = most influence)",
            use_container_width=True)

with st.expander("About the model"):
    st.markdown(
        "EfficientNet-B0 fine-tuned on the Kaggle *140k Real and Fake Faces* dataset (real Flickr portraits vs "
        "StyleGAN faces). On its 20,000-image test set it scored **99.82%** (19,963 correct, 37 mistakes).\n\n"
        "75%+ fake probability is **Deepfake**, 40-74% is **Suspicious**, below 40% is **Authentic**. "
        "Results only apply to the kind of faces it was trained on. Other generators, heavy filters and "
        "non-face images are outside what it has seen."
    )
