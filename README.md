# SENTINEL — Multi-Model Agentic Deepfake Detection

A full-stack AI-powered platform for detecting deepfake media using a **3-model ensemble** and agentic AI orchestration. Detects AI-generated or manipulated content in images, videos, and audio with confidence scores, forensic analysis, and XAI explanations (Grad-CAM, LIME, SHAP).

> **UML501 Machine Learning** — Thapar Institute of Engineering & Technology  
> Harshdeep Athawale (1024031062) · Girikshit Gupta (1024031056)

## ML Ensemble

Three complementary models are fused to produce every verdict:

| # | Model | Modality | Accuracy |
|---|-------|----------|----------|
| 01 | HuggingFace SigLIP (`prithivMLmods/deepfake-detector-model-v1`) | Image | 94.44% |
| 02 | **EfficientNet-B0 — designed & trained from scratch** | Image | **99.79%** |
| 03 | wav2vec2 audio detector | Audio | 92.86% |

### EfficientNet-B0 (our model)
- **Dataset**: Kaggle `xhlulu/140k-real-and-fake-faces` — 140k StyleGAN vs real faces, 50/50 balanced, 100k/20k/20k splits
- **Architecture**: MBConv blocks with Squeeze-and-Excitation attention + custom `Linear(1280→2)` head
- **Training**: Adam 1e-3, CosineAnnealingLR, CrossEntropyLoss, batch 32, early stopping (patience 7)
- **Test accuracy**: 99.79% (CM: 9981 TN / 9977 TP / 23 FP / 19 FN on 20k held-out test set)
- **Ensemble blend**: `score = (1−w)·SigLIP + w·EfficientNet`, `w = ML_KAGGLE_WEIGHT` (default 0.5, env-configurable)

## Features

- **4-Agent AI Pipeline**: Perception → Detection → Compression → Cognitive agents
- **3-Model Ensemble**: SigLIP + EfficientNet-B0 (from scratch) + wav2vec2
- **XAI Evidence**: Grad-CAM, LIME, and SHAP explanations per inference
- **Multi-Modal**: Images (JPEG, PNG), videos (MP4, AVI, MOV, WebM), audio (MP3, WAV)
- **Batch Processing**: Analyze up to 50 files simultaneously
- **Real-time Updates**: WebSocket-based progress tracking
- **GPU Support**: Optional CUDA for 10-50x faster inference
- **RBAC Authentication**: Admin, Operative, and Analyst roles
- **Evidence Vault**: Secure storage with integrity verification
- **Export Options**: PDF, JSON, and CSV export formats

## Technology Stack

| Layer | Tech |
|-------|------|
| **Frontend** | Next.js 16, React 19, TypeScript, Tailwind CSS |
| **Backend** | Node.js, Express.js, MongoDB, JWT, FFmpeg |
| **ML Service** | Python 3.10+, Flask, HuggingFace Transformers, PyTorch |
| **Infrastructure** | Docker, Docker Compose, Redis, Nginx |

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Client Layer                         │
│        Next.js Frontend (Port 3002)                     │
└─────────────────────────────────────────────────────────┘
                          │ HTTP/WebSocket
┌─────────────────────────────────────────────────────────┐
│                     API Layer                           │
│   Express.js Backend (Port 3001) + 4-Agent Pipeline     │
│   ┌──────────┬──────────┬───────────┬──────────┐        │
│   │Perception│Detection │Compression│Cognitive │        │
│   │  Agent   │  Agent   │   Agent   │  Agent   │        │
│   └──────────┴──────────┴───────────┴──────────┘        │
└─────────────────────────────────────────────────────────┘
                          │ HTTP REST
┌─────────────────────────────────────────────────────────┐
│                     ML Layer                            │
│   Flask ML Service (Port 5001)                          │
│   ┌─────────────┬────────────────────┬──────────┐       │
│   │   SigLIP    │  EfficientNet-B0   │ wav2vec2 │       │
│   │  (HuggingF) │  (from scratch)    │ (audio)  │       │
│   └─────────────┴────────────────────┴──────────┘       │
│              Ensemble Blend → Verdict                   │
└─────────────────────────────────────────────────────────┘
                          │
┌─────────────────────────────────────────────────────────┐
│                    Data Layer                           │
│  MongoDB (27017) | Redis (6379) | File Storage          │
└─────────────────────────────────────────────────────────┘
```

## Quick Start

### Docker (Recommended)
```bash
git clone https://github.com/HarshdeepAthawale/multi-model-agentic-deepfake-detection.git
cd multi-model-agentic-deepfake-detection

cp .env.example .env   # edit secrets before running
docker-compose up -d

# Frontend: http://localhost:3002
# Backend:  http://localhost:3001
# ML:       http://localhost:5001
```

### Enable EfficientNet-B0 Ensemble
1. Train the model using `SENTINEL_EfficientNetB0_Training.ipynb` (Kaggle/Colab GPU recommended)
2. Place the output `best_deepfake_model.pth` in `ml-service/model/`
3. Set `KAGGLE_MODEL_ENABLED=true` and `ML_KAGGLE_WEIGHT=0.5` in your `.env`

### Manual Setup

**Prerequisites**: Node.js 18+, Python 3.10+, MongoDB 7.0+, Redis 7+, FFmpeg

```bash
# Frontend
npm install && npm run dev

# Backend
cd backend && npm install && npm run dev

# ML Service
cd ml-service
pip install -r requirements.txt && python app.py
```

## Verdict Thresholds

| Verdict | Score | Description |
|---------|-------|-------------|
| **DEEPFAKE** | ≥75% | High probability of manipulation |
| **SUSPICIOUS** | 40-74% | Moderate indicators |
| **AUTHENTIC** | <40% | Likely genuine |

## Project Structure

```
├── app/                          # Next.js pages
├── backend/src/                  # Express backend + 4-agent pipeline
├── ml-service/
│   ├── app.py                    # Ensemble inference endpoint
│   ├── kaggle_model.py           # EfficientNet-B0 loader
│   ├── model_loader.py           # SigLIP loader
│   ├── model/                    # Place best_deepfake_model.pth here
│   └── tests/                    # 25-test integration suite
├── figures/                      # Training curves, CMs, Grad-CAM, LIME, SHAP
├── scripts/                      # PDF/notebook/PPT regeneration scripts
├── SENTINEL_EfficientNetB0_Training.ipynb
├── SENTINEL_PROJECT_REPORT.md
└── SENTINEL_MODEL_DATASET_REFERENCE.md
```

## License

Proprietary. All rights reserved. See LICENSE for details.

## Support

- **Issues**: [GitHub Issues](https://github.com/HarshdeepAthawale/multi-model-agentic-deepfake-detection/issues)
- **Documentation**: [docs/](docs/)
