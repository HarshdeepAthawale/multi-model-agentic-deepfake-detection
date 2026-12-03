import pandas as pd
import streamlit as st

st.title("About SENTINEL")
st.markdown(
    "SENTINEL checks whether a face image or video is real or AI-generated, explains the verdict, "
    "and keeps a tamper-evident record of every file it scans."
)

st.subheader("The four-agent pipeline")
st.graphviz_chart(
    """
    digraph {
      rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fillcolor="#0F1E33", fontcolor="white", color="#4A90E2", fontname="Helvetica"];
      edge [color="#c4fdff"];
      Upload -> Perception -> Detection -> Compression -> Cognitive -> Verdict;
    }
    """
)
st.markdown(
    "- **Perception:** hashes the file, reads its metadata and extracts frames.\n"
    "- **Detection:** crops the face and runs the EfficientNet-B0 classifier on every frame.\n"
    "- **Compression:** lowers confidence for tiny or heavily compressed media, which hides artifacts.\n"
    "- **Cognitive:** turns the scores into a verdict, a confidence and plain-language reasons. "
    "75%+ fake probability is **Deepfake**, 40-74% is **Suspicious**, below 40% is **Authentic**."
)

st.subheader("The model")
st.markdown(
    "EfficientNet-B0, fine-tuned from ImageNet weights on the Kaggle *140k Real and Fake Faces* dataset "
    "(70k real Flickr portraits, 70k StyleGAN faces; 100k train, 20k validation, 20k test)."
)
st.markdown("**Result on the 20,000-image test set**")
matrix = pd.DataFrame(
    [[9981, 19], [18, 9982]],
    index=["Actual fake", "Actual real"],
    columns=["Predicted fake", "Predicted real"],
)
st.dataframe(matrix)
st.caption("19,963 of 20,000 correct: 99.82% accuracy, 37 mistakes.")

st.subheader("Limits")
st.markdown(
    "- The model learned StyleGAN faces versus real portraits. Other generators, heavy filters and "
    "non-face images are outside what it has seen, and the 99.82% only applies to that kind of data.\n"
    "- This deployment uses the EfficientNet-B0 model only. The wider project proposes a three-expert ensemble "
    "(spatial, semantic and frequency) with a fusion layer.\n"
    "- Data is kept in SQLite and snapshotted to Cloudflare R2, so it survives restarts but is not a production database."
)
