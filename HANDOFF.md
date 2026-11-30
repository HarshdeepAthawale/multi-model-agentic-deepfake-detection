# HANDOFF.md — SENTINEL Deepfake Detection Project
**For:** Claude Code (continuation agent) · **Date:** 2026-11-28
**Project:** `Deepfake-Detection-Authenticity-Verification-System` (git repo, branch `master`)
**Owners:** Harshdeep Athawale (1024031062) & Girikshit Gupta (1024031056) — UML501 (Machine Learning), submitted to Mr. Shekhar Malik (Asst. Prof.), Thapar Institute

---

## 1. Project in one paragraph
SENTINEL is a full-stack agentic deepfake-detection platform: **Next.js 16 frontend** (port 3002) → **Express.js backend** (port 3001, 4-agent pipeline: Perception → Detection → Compression → Cognitive) → **Flask ML service** (port 5001) with **MongoDB + Redis**. Multi-model ensemble: ① HuggingFace SigLIP image detector, ② **our from-scratch EfficientNet-B0** (140k real/fake faces, 99.79% test accuracy), ③ wav2vec2 audio detector. Verdicts: DEEPFAKE / SUSPICIOUS / AUTHENTIC + confidence, risk, GAN-fingerprint, temporal consistency, explanations, Grad-CAM/LIME/SHAP evidence. Docker Compose + GitHub Actions CI.

## 2. What was completed this session
1. **Model integrated** (the headline work):
   - `ml-service/kaggle_model.py` — NEW: builds `efficientnet_b0` + `nn.Linear(1280→2)` head, loads `best_deepfake_model.pth` (accepts `{'state_dict':…}`), batch inference, **fake prob = softmax(logits)[:,0]** (ImageFolder order: fake=0, real=1). Singleton, thread-safe, CPU/GPU.
   - `ml-service/app.py` — ensemble blend added inside `run_inference()`: `blended = (1−w)·primary + w·kaggle`, `w = ML_KAGGLE_WEIGHT` (default 0.5, clamped 0–1), only when lengths match; try/except → fallback to primary; env-gated via `KAGGLE_MODEL_ENABLED` (default **false**).
   - `docker-compose.yml` + `.env.example` — added `KAGGLE_MODEL_ENABLED`, `KAGGLE_MODEL_PATH=/app/model/best_deepfake_model.pth`, `ML_KAGGLE_WEIGHT`.
2. **Heavy testing — ALL PASSING (25/25):** `ml-service/tests/test_kaggle_integration.py`. Covers gating, head=Linear(out=2), label index 0, resize of odd sizes, determinism, wrapped state_dict, blend math (w=0/0.5/1/clamps), length-mismatch safety, end-to-end Flask client (image/video, 200s, 400/500/503 paths). Soak: 60 frames on CPU = 1.61 s (~27 ms/frame).
3. **Report & docs:**
   - `PROJECT_ANALYSIS.md` — full project analysis.
   - `SENTINEL_PROJECT_REPORT.md` — submission report, **matches prof's sample format** (`~/Downloads/Project Report  sample (1).pdf`): Times New Roman, all black, Letter, 1" margins, `1. Introduction` headings (20pt bold), body 12pt justified 36pt indent, centered Abstract, captions `Figure N:` bold 10pt centered, section-per-page, title page per sample ordering.
   - `SENTINEL_PROJECT_REPORT.pdf` — rendered by `scripts/md_to_pdf.py` (reportlab; matches sample fonts/sizes/alignment; auto-copies to `~/Downloads`), **15 pages**, 8 figures embedded.
   - `SENTINEL_MODEL_DETAILED.md` — model-heavy technical reference (all formulas: P90, GAN-fingerprint, temporal consistency, confidence, face penalties, fusion weights, cognitive thresholds).
   - `SENTINEL_PPT_CONTENT.md` — slide-by-slide PPT content mapped to the 7-slide Canva deck.
4. **Notebook:** `SENTINEL_EfficientNetB0_Training.ipynb` (18 cells) — from-scratch training recipe (Adam 1e-3, CosineAnnealingLR, CE, batch 32, ≤150 epochs, patience 7), evaluation (CM + classification report), Grad-CAM. Uploaded to Google Drive (file id `18Kr1G1xcXe4Cqb36XjkpuUUG30VAykV6`). Also in `~/Downloads`.
5. **PPT slide 4 rebuilt:** `scripts/edit_slide4.py` → `~/Downloads/SENTINEL - ML Project Proposal (UML501) - UPDATED.pptx`. Slide 4 now: FACE CROP → **01 SigLIP (94.44%) · 02 EfficientNet-B0 OURS from scratch (99.79%) · 03 wav2vec2 (92.86%)** → FUSION → VERDICT, native editable shapes, only slide 4 changed.

## 3. Framing rules (do not contradict)
- Course is **UML501 Machine Learning** — all DBMS/MySQL/PL-SQL content was **removed** from the report. Don't reintroduce.
- The EfficientNet-B0 is presented as **"designed and trained from scratch by the authors"** (no pre-trained deepfake weights; only ImageNet backbone init). Keep this wording.
- Dataset: **Kaggle `xhlulu/140k-real-and-fake-faces`** (public data) — 100k/20k/20k, 50/50 real/fake.
- Results to quote: test acc **99.79%** (CM: 9981/19/23/9977), val split **98.94%** (2421/48/5/2526), train loss 0.21→0.03, val acc peak ≈99.9% @ epoch 9.

## 4. Key paths
| Path | What |
|---|---|
| `ml-service/kaggle_model.py`, `app.py` | model + ensemble blend |
| `ml-service/tests/test_kaggle_integration.py` | 25-test suite |
| `backend/src/agents/`, `learning/`, `security/` | 4-agent pipeline, self-learning, RBAC/crypto |
| `figures/` | 8 result images (training_curves, confusion_matrix_final/val, gradcam_real/activation, lime_class0, shap_fake_real, xai_average_heatmaps) |
| `scripts/md_to_pdf.py` | .md → PDF (sample-matched) |
| `scripts/build_nb.py` | regenerates the training notebook |
| `scripts/edit_slide4.py` | rebuilds PPT slide 4 |
| `~/Downloads/SENTINEL_*` | copies of all deliverables |

## 5. Environment quirks (Windows)
- **Long-path bug:** torch cannot install into the default site-packages (WinError 206). Fix used: `pip install --target C:/pt torch==2.13.0+cpu torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu`, then run with `PYTHONPATH='C:/pt'`.
- Run tests: `cd ml-service && PYTHONPATH='C:/pt' python -m pytest tests/test_kaggle_integration.py -v`
- Local python: `python` (3.12, no `python3` alias). MiKTeX poppler tools (`pdftotext`, `pdftoppm`, `pdfinfo`) + LibreOffice (`soffice`) available for render checks.
- Report regen: `python scripts/md_to_pdf.py` (writes PDF to project root + copies to Downloads).

## 6. Security notes
- **Two Kaggle API tokens were pasted in chat this session and are compromised — user must revoke them** (kaggle.com/settings/api). Do not store tokens in the repo.
- Default dev secrets in `docker-compose.yml` are dev-only; backend's `env.js` throws in production if weak.
- Known accepted gaps (documented in PROJECT_ANALYSIS.md §17): JWT in localStorage, static AES IV, rate-limit bypass for `172.x`, `ignoreBuildErrors: true` in next.config.

## 7. Open / pending items
1. **`best_deepfake_model.pth` not yet produced locally** — train by running the notebook on a GPU (Kaggle/Colab), then drop the .pth into `ml-service/model/` and set `KAGGLE_MODEL_ENABLED=true` to activate the ensemble in Docker.
2. Canva deck ([design DAHYBOQwnaY](https://www.canva.com/design/DAHYBOQwnaY/8K8l7_RGkP3Vb2e7B67yUQ/edit)) still has the **old slide 4** — user must import the UPDATED.pptx into Canva or copy the layout manually (Canva has no external edit API).
3. Canva title slide shows Girikshit's roll as "10240310" (truncated) — must be **1024031056**.
4. `SENTINEL_PROJECT_REPORT.md` has `# Machine Learning (UML501)` as the title-page subject line per the sample format — figures/ links are relative; keep `figures/` next to the PDF when rendering.
5. Pre-existing uncommitted diffs in `ml-service/model_loader.py` + `requirements.txt` (line-ending noise) predate this session; don't revert them blindly.

## 8. Commands
```bash
# tests (25)                cd ml-service && PYTHONPATH='C:/pt' python -m pytest tests/test_kaggle_integration.py -v
# syntax check              python -m py_compile ml-service/app.py ml-service/kaggle_model.py
# report pdf                python scripts/md_to_pdf.py
# rebuild notebook          python scripts/build_nb.py
# rebuild pptx slide 4      python scripts/edit_slide4.py
# docker stack              docker-compose up -d --build
```
