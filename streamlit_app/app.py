"""SENTINEL: deepfake face detector (Streamlit demo)."""
import os

import streamlit as st
from PIL import Image

import detector

st.set_page_config(page_title="SENTINEL | Deepfake Detector", page_icon="🛡️", layout="centered")


def _model_url():
    try:
        return st.secrets["MODEL_URL"]
    except Exception:
        return os.environ.get("MODEL_URL")


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    path = detector.find_weights(_model_url())
    if path is None:
        return None
    return detector.load_model(path)


st.title("SENTINEL")
st.caption("Deepfake face detection with EfficientNet-B0. Upload a face photo to check if it is real or AI-generated.")

with st.sidebar:
    st.header("About the model")
    st.markdown(
        "- **Model:** EfficientNet-B0, fine-tuned from ImageNet weights\n"
        "- **Trained on:** 140k Real and Fake Faces (70k real Flickr photos, 70k StyleGAN faces)\n"
        "- **Test result:** 99.82% accuracy on 20,000 held-out faces (37 mistakes)\n"
        "- **Verdicts:** 75%+ fake probability is Deepfake, 40-74% Suspicious, below 40% Authentic"
    )
    st.info(
        "It was trained on StyleGAN faces vs real portraits. Other generators, heavy filters "
        "and non-face images are outside what it has seen."
    )

model = get_model()
if model is None:
    st.error(
        "Model weights not found. Place `best_deepfake_model.pth` next to `app.py`, "
        "or set a `MODEL_URL` secret that points to the file."
    )
    st.stop()

upload = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png", "webp"])
if upload is None:
    st.stop()

image = Image.open(upload).convert("RGB")
probs = detector.predict(model, image)
p_fake = probs["fake"]
label = detector.verdict(p_fake)

left, right = st.columns(2)
with left:
    st.image(image, caption="Uploaded image", use_container_width=True)
with right:
    if label == "DEEPFAKE":
        st.error(f"## {label}")
    elif label == "SUSPICIOUS":
        st.warning(f"## {label}")
    else:
        st.success(f"## {label}")
    st.metric("Fake probability", f"{p_fake * 100:.1f}%")
    st.progress(min(max(p_fake, 0.0), 1.0))
    st.caption(f"Real probability: {probs['real'] * 100:.1f}%")

if st.checkbox("Show Grad-CAM (where the model looked)"):
    cam = detector.grad_cam(model, image)
    st.image(
        detector.overlay(image, cam),
        caption="Warmer colours = regions that pushed the decision most",
        width=320,
    )
