# SENTINEL on Streamlit

The full SENTINEL app (login and roles, four-agent scanner for images and video, history,
evidence vault, admin panel) running on one Streamlit service. Inference uses the trained
EfficientNet-B0 exported to ONNX, so there is no PyTorch dependency.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

The first account you create becomes the administrator.

## Deploy on Streamlit Community Cloud

1. share.streamlit.io, New app, pick this repo and the `streamlit-demo` branch.
2. Main file path: `streamlit_app/app.py`.
3. Advanced settings, Secrets:

```toml
BACKUP_URL = "https://<your-backup-worker>.workers.dev"
BACKUP_TOKEN = "<token>"
```

Without these secrets the app still works, but its database resets whenever the app restarts.

## Persistence

The database is one SQLite file. After writes it is snapshotted (debounced, gzip) to a
Cloudflare Worker backed by R2 (`deploy/cloudflare-backup`) and restored at startup.
If a restore fails, uploads stay disabled so a good snapshot is never overwritten by an empty one.

## Re-export the model

`python tools/export_onnx.py` converts the PyTorch weights to `models/efficientnet_b0_deepfake.onnx`
and writes `models/cam_weights.json` for the heatmaps.
