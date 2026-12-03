# SENTINEL on Streamlit

Upload a face image or short video and get a deepfake verdict with reasons, metrics and a heatmap.
Inference uses the trained EfficientNet-B0 exported to ONNX, so there is no PyTorch dependency.
No login and no database: nothing is stored.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

share.streamlit.io, New app, this repo, branch `streamlit-demo`, main file `streamlit_app/app.py`. No secrets needed.

## Re-export the model

`python tools/export_onnx.py` converts the PyTorch weights to `models/efficientnet_b0_deepfake.onnx`
and writes `models/cam_weights.json` for the heatmaps.
