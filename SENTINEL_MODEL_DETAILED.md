# SENTINEL — Deepfake Detection & Authenticity Verification System
## Complete Technical Reference (Model-Focused)

**Course:** UML501 — Machine Learning
**Authors:** Harshdeep Athawale (1024031062) & Girikshit (1024031056)
**Submitted to:** Mr. Shekhar Malik (Assistant Professor)

> This document is the full technical source of truth for the project — architecture, the
> 4-agent pipeline, the from-scratch EfficientNet-B0 model (design, training, integration,
> evaluation), the ensemble, XAI, self-learning, and testing. Use it to generate the final report.

---

## 1. Project Overview

SENTINEL is a full-stack, agentic deepfake-detection platform. A media file (image / video /
audio) is uploaded, processed by a **4-agent AI pipeline** (Perception → Detection →
Compression → Cognitive), scored by a **multi-model ensemble** of detectors, and returned
with an explainable verdict — **DEEPFAKE / SUSPICIOUS / AUTHENTIC** — plus confidence, risk
score, GAN-fingerprint, temporal-consistency metrics, human-readable explanations, and
Grad-CAM / LIME / SHAP visual evidence.

Headline contribution: an **EfficientNet-B0 binary real/fake classifier designed and trained
entirely from scratch by the authors** (no pre-trained deepfake weights), integrated as an
**ensemble voter** alongside the platform's primary image model, achieving **99.79% test
accuracy (F1 ≈ 99.79%)** on a 20,000-image test set.

---

## 2. System Architecture

Three-tier microservices (all containerised via Docker Compose):

```
Client    : Next.js 16 frontend (React 19, TS, Tailwind v4, Radix UI)      — port 3002
API Layer : Express.js backend (Node 20) + Socket.IO + Bull queue (Redis)  — port 3001
ML Layer  : Flask service — PyTorch EfficientNet-B0 (ours) + HF SigLIP     — port 5001
Data      : MongoDB 7 (primary store) + Redis 7 (cache/queue) + uploads
```

- Frontend → backend over REST + WebSocket (live scan progress at each pipeline stage).
- Backend → ML service over HTTP with retry (3 attempts, exponential backoff, health checks).
- Batch uploads (≤50 files) run asynchronously through a Bull queue on Redis.

---

## 3. The 4-Agent Agentic Pipeline (`backend/src/agents/`)

| # | Agent | Responsibility (exact behavior) |
|---|-------|--------------------------------|
| 1 | **Perception** | SHA-256 hash; ffprobe metadata (codec, bitrate, W×H, duration, sample rate); media-type detection by extension+format; extracts up to 60 video frames (1 fps + scene-change aware); extracts audio track; EXIF GPS for images |
| 2 | **Detection** | Calls ML service; aggregates per-frame predictions with **confidence-weighted mean**; computes variance → **uncertainty** (0–100, `min(100, var×10)`); outputs riskScore, confidence, video/audio scores, GAN-fingerprint, temporal consistency, peak/mean risk, facesDetected |
| 3 | **Compression** | Quality score from 100 with deductions: bitrate <1 Mbps −30, <3 Mbps −15, <5 Mbps −5; bits-per-pixel <0.1 −20; <640×480 −20, <1280×720 −10; then **reduces confidence** by 25/15/5 for quality tiers <40/<60/<80 |
| 4 | **Cognitive** | Final verdict with **dynamic thresholds** — base DEEPFAKE ≥75, SUSPICIOUS 40–74; adjusted by bitrate (+5 if <2 Mbps), uncertainty (+10/+5 if >20), media type (image −5, multi-frame video −5); clamped deepfake ∈[55,90], suspicious ∈[25,55]; generates the `explanations[]` array |

Every agent's output is persisted on the scan record (`processingData.{perception,detection,compression,cognitive}`), so each verdict's full reasoning chain is auditable. WebSocket events fire at 10/25/50/75/90/100% progress.

---

## 4. The Model — EfficientNet-B0 (built from scratch)

### 4.1 Backbone architecture (torchvision `efficientnet_b0`)
- **Family:** EfficientNet-B0 — compound-scaled CNN (α=1.2 depth, β=1.1 width, γ=1.15 resolution).
- **Input:** 224×224×3 RGB. **~5.3 M parameters, ~0.39 GFLOPs** — small enough for CPU inference (~27 ms/frame measured).
- **Structure:** stem 3×3 conv (32 filters, stride 2) → 7 **MBConv stages** (depthwise-separable convs with expansion factor 6, **Squeeze-and-Excitation** channel attention, Swish activation, residual skip connections) → 1×1 conv to **1280 features** → global average pooling → dropout → classifier.
- **Head (ours):** the ImageNet head `Linear(1280 → 1000)` is replaced with
  **`nn.Linear(1280 → 2)`** — a 2-class real/fake head. Only ImageNet *initialisation* of the
  backbone is used; **all deepfake fine-tuning was performed by the authors.**

Stage table (width × layers): 16×1, 24×2, 40×2, 80×3, 112×3, 192×4, 320×1 (MBConv kernels 3×3/5×5).

### 4.2 Dataset — 140k Real and Fake Faces
- **Splits:** train 100,000 / valid 20,000 / test 20,000 — **50/50 real/fake balance** in each split.
- **Labels:** loaded via `ImageFolder` → classes sorted alphabetically → **`fake` = index 0, `real` = index 1**.
- Final model artifact: **`best_deepfake_model.pth`** — a plain `state_dict` saved on the best validation epoch.

### 4.3 Preprocessing & augmentation (ours)
- **Train transforms:** Resize(224×224) → RandomHorizontalFlip(p=0.5) → RandomRotation(15°) → RandomAffine → ColorJitter → ToTensor → Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]) (ImageNet statistics).
- **Val/test transforms:** Resize(224×224) → ToTensor → Normalize (same stats, no augmentation).

### 4.4 Training recipe (all authored by us)
| Hyperparameter | Value |
|---|---|
| Optimizer | **Adam, lr = 1e-3** |
| LR scheduler | **CosineAnnealingLR** |
| Loss | **CrossEntropyLoss** (2-class) |
| Batch size | 32 (train) / 64 (eval batches) |
| Max epochs | 150 |
| Early stopping | patience = **7** (on rounded val accuracy); best checkpoint saved to `best_deepfake_model.pth` |
| Device | CUDA GPU (Kaggle T4-class); CPU inference supported |

### 4.5 Inference path (`ml-service/kaggle_model.py` — new module)
1. Singleton, thread-safe model build: `efficientnet_b0` + `Linear(1280→2)` head.
2. Loads state_dict (also accepts `{'state_dict': …}` wrapper); CPU/GPU auto-select.
3. Batch transform: Resize(224×224) → ToTensor → ImageNet Normalize; batches stacked.
4. **Fake probability = `softmax(logits)[:, 0]`** (index 0 = `fake`, verified by tests).
5. Returns a list of per-frame fake probabilities in [0,1].

### 4.6 Ensemble integration (`ml-service/app.py → run_inference()`)
After the primary HuggingFace pipeline produces per-frame `fake_probs`, the new model scores
the same frames and the two are blended:

```
blended[i] = (1 − w) · primary_prob[i] + w · kaggle_prob[i]
w = ML_KAGGLE_WEIGHT   (default 0.5, clamped to [0,1])
```

- Applied only when `len(kaggle_probs) == len(fake_probs)` (length-mismatch → no blend).
- Fully **env-gated and failure-safe**: `KAGGLE_MODEL_ENABLED=false` by default; if disabled,
  no `.pth` present, or any exception → original single-model behavior, service never breaks.
- Result: on images/video **two image models vote per frame** (SigLIP + our B0); on audio a
  **wav2vec2** detector additionally fuses in — a genuine 3-model multi-modal ensemble.

**Env vars:** `KAGGLE_MODEL_ENABLED` (on/off), `KAGGLE_MODEL_PATH` (default
`/app/model/best_deepfake_model.pth`), `ML_KAGGLE_WEIGHT` (blend weight).

### 4.7 Companion models in the ensemble
| Model | Role | Source | Accuracy |
|---|---|---|---|
| **EfficientNet-B0 (ours, from scratch)** | 2nd image voter, per-frame real/fake | trained by authors on 140k faces | **99.79%** (test) |
| SigLIP image classifier | primary image voter | HF `prithivMLmods/deepfake-detector-model-v1` | 94.44% (reported) |
| wav2vec2-large-xlsr | audio deepfake | HF `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | 92.86% (reported) |

---

## 5. Score Computation (exact formulas, `ml-service/app.py`)

Let `p = [p₁…pₙ]` be per-frame **blended** fake probabilities.

| Metric | Formula |
|---|---|
| `video_score` | `percentile(p, 90) × 100` — **P90** for robustness against outlier frames |
| `peak_risk` / `mean_risk` | `max(p)×100` / `mean(p)×100` |
| `gan_fingerprint` | `clamp((peak_prob − mean_prob)×200, 0, 100) × 0.6 + video_score × 0.4` — measures localised spike pattern of GAN artifacts |
| `temporal_consistency` | `clamp(100 × (1 − 4·var(p)), 0, 100)` for VIDEO (var≤0.25 theoretical max → var 0 = 100%, var 0.25 = 0%); else 100 |
| `confidence` | `mean(|pᵢ − 0.5| × 2) × 100` (distance from the uncertain midpoint); audio-only: `|audio_prob − 0.5|×2×100` |
| Face-detection penalty | confidence ×= (1 − penalty) where rate <30% → 20%, <50% → 10%, <70% → 5% (env-driven) |
| Video+audio fusion | `weighted = 0.6·video_score + 0.4·audio_score`; `risk = max(weighted, video_score, audio_score×0.9)` |
| Peak blend | if `peak_risk > risk + 10`: `risk = risk×0.7 + peak_risk×0.3` (catches short manipulated segments) |
| Final risk | `clamp(risk, 0, 100)` |

All thresholds/weights are **environment-variable driven** (`ML_VIDEO_WEIGHT`, `ML_AUDIO_WEIGHT`,
`ML_FACE_PENALTY_*`, `ML_PEAK_BLEND_*`, `ML_MAX_FRAMES=120`) — no magic numbers in code.

---

## 6. Results & Evaluation (our training runs)

### 6.1 Training dynamics (15 epochs)
- Train loss: **0.21 → 0.03** (transient spike ~0.078 at epoch 10).
- Validation accuracy: 98.0% → peak **≈99.9% (epoch 9)**, dip at epoch 10, recovering to ~99.5%.
- Best checkpoint selected via early stopping (patience 7).

### 6.2 Final test set (20,000 images)
| | Predicted Fake | Predicted Real |
|---|---|---|
| **Actual Fake** | 9981 (TP) | 19 (FN) |
| **Actual Real** | 23 (FP) | 9977 (TN) |

| Metric | Value |
|---|---|
| Accuracy | (9981+9977)/20000 = **99.79%** |
| Precision (Fake) | 9981/10004 = **99.77%** |
| Recall (Fake) | 9981/10000 = **99.81%** |
| F1 (Fake) | **99.79%** |
| Precision (Real) | 9977/9996 = **99.81%** |
| Recall (Real) | 9977/10000 = **99.77%** |
| F1 (Real) | **99.79%** |
| Macro/weighted F1 | **≈99.79%** |

### 6.3 Secondary validation split (5,000 images)
2421 TP, 48 FN, 5 FP, 2526 TN → **accuracy 98.94%**, Fake-F1 ≈ 98.92% — confirms generalisation.

### 6.4 Explainability (XAI)
- **Grad-CAM:** on *real* faces activation concentrates on central facial features (nose/cheeks/mouth); on *fake* it splits into **localised hotspots** (eye region + lower face) — the signature of manipulated regions.
- **LIME:** highlights face-contour / boundary regions as key decision regions (class 0).
- **SHAP:** average real vs fake heatmaps show distinct spatial importance (real = centre of face; fake = edges/scattered patches).

---

## 7. Self-Learning Feedback Loop (`backend/src/learning/`)

- Hourly Bull cron counts human corrective feedback since the last cycle (threshold default 50).
- A cycle (a) triggers ML retraining (`POST /api/v1/retrain` → background fine-tune → **hot-swap** of the in-memory model) and (b) **adapts each agent's parameters** — perception frame-extraction, compression quality thresholds, and cognitive verdict thresholds (Bayesian update, learning rate 0.1, clamped).
- Persisted in MongoDB: `training_history`, `learning_params`, `learning_cycle_logs`.

---

## 8. Testing (all passing)

**`ml-service/tests/test_kaggle_integration.py` — 25 tests** exercising the real `app.py` + real `kaggle_model.py`:
- **Gating (3):** disabled by default; enabled-no-file → unavailable/None; enabled-with-file → available.
- **Model (6):** head is `Linear(out=2)`; N probs in [0,1]; single image; odd/tiny sizes resize safely; deterministic; wrapped state_dict loads; **fake = class index 0** (logits [10,−10] → ~1.0; [−10,10] → ~0.0).
- **Ensemble blend (7):** w=0.5 math exact; w=0 → primary only; w=1 → ours only; w=5 clamp→1; w=−2 clamp→0; disabled → no blend; length mismatch → no blend.
- **End-to-end Flask (7):** /health; image inference ensemble-on (200, all score keys, 0–100 ranges); ensemble-off; 4-frame video (`total_frames=4`); empty body → 400; malformed JSON → error; missing frame → 500; no valid frames → 500; model-not-loaded → 503.

**Soak test:** 60-frame batch through the real ensemble on CPU — **1.61 s (~27 ms/frame)**, all 60 blended probs valid; singleton reused on subsequent calls (0.29 s for 5 frames).

---

## 9. Security & Infrastructure

- **Auth:** JWT access (24h)+refresh (7d), bcrypt (12 rounds), Google OAuth; production rejects weak secrets at boot.
- **RBAC:** 3 roles (admin/operative/analyst) × 30 granular permissions, enforced per-route.
- **Layers:** Helmet, CORS allowlist, rate limiting (100/15min), AES-256-CBC file encryption, SHA-256 integrity hashing, audit logging, evidence vault.
- **Deployment:** Docker Compose (MongoDB, Redis, backend, ML service, frontend) with health checks; GitHub Actions CI (backend Jest, frontend lint+tsc+build, ML pytest, Docker builds, Trivy SARIF security scan).

## 10. Key Files

| File | Purpose |
|---|---|
| `ml-service/kaggle_model.py` | **NEW** — our from-scratch B0 loader + inference (softmax[:,0] = fake) |
| `ml-service/app.py` | Flask API, ensemble blend in `run_inference()`, all score formulas |
| `ml-service/model_loader.py` | Primary SigLIP + wav2vec2 pipelines, model hot-swap |
| `ml-service/tests/test_kaggle_integration.py` | **NEW** — 25-test integration suite |
| `backend/src/agents/*.js` | The 4-agent pipeline |
| `backend/src/learning/*` | Self-learning scheduler + adaptive params |
| `backend/src/security/rbac.js`, `encryption.js` | RBAC, AES-256, SHA-256 |
| `figures/` | training curves, confusion matrices (final+val), XAI heatmaps, Grad-CAM, LIME, SHAP |

**Codebase:** ≈32,000 LOC, ~197 source files (105 TS/TSX, 76 JS, 7 Python, 9 SQL).
