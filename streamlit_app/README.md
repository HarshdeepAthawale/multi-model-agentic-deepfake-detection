# SENTINEL Streamlit demo

Upload a face photo and the trained EfficientNet-B0 says whether it is real or AI-generated,
with a fake probability, a verdict (Authentic / Suspicious / Deepfake) and an optional Grad-CAM heatmap.

## Files
- `app.py` - Streamlit UI
- `detector.py` - model loading, prediction, Grad-CAM
- `requirements.txt` - dependencies (CPU PyTorch)

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
The weights `best_deepfake_model.pth` are looked up next to `app.py`, then in `../ml-service/model/`.
Set `STREAMLIT_MODEL_PATH` to point somewhere else.

## Deploy on Streamlit Community Cloud
The weights are git-ignored (`*.pth`, `ml-service/model/`), so choose one:

**A. Commit the weights (16 MB, fine for GitHub)**
```bash
cp ../ml-service/model/best_deepfake_model.pth .
git add -f best_deepfake_model.pth
git add . && git commit -m "Add Streamlit demo" && git push
```

**B. Host the weights elsewhere** (GitHub Release, Hugging Face, Drive direct link) and add a secret
`MODEL_URL = "https://..."` in the app's Settings > Secrets. The app downloads it on first start.

Then go to https://share.streamlit.io, click **New app**, pick this repo and branch, set the main file
to `streamlit_app/app.py`, and deploy. Streamlit installs `requirements.txt` automatically.

## Notes
- Trained on StyleGAN faces vs real Flickr portraits (140k Real and Fake Faces). Other generators and
  non-face images are outside its training data.
- On Docker running on ARM, set `DISABLE_MKLDNN=1` to avoid an oneDNN crash.
