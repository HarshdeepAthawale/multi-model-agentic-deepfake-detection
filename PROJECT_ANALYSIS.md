# SENTINEL — Deepfake Detection & Authenticity Verification System
## In-Depth Project Analysis

**Generated:** 2026-02-14
**Codebase Size:** ~32,000 lines of code across 197 source files (105 TS/TSX, 76 JS, 7 Python, 9 SQL)
**Architecture:** 3-tier full-stack microservices (Frontend → Backend → ML Service) + dual database layer (MongoDB runtime + MySQL academic deliverable)

---

## 1. Executive Summary

SENTINEL is a full-stack AI-powered platform for detecting deepfake and AI-manipulated media (images, videos, audio). It combines a **4-agent agentic AI pipeline** (Perception → Detection → Compression → Cognitive) with a **self-learning feedback loop** that continuously adapts detection thresholds and triggers model retraining. The system ships with a modern Next.js 16 frontend, an Express.js backend orchestrating the agent pipeline, a Python/Flask ML inference service running HuggingFace models, and a complete MySQL/PL-SQL layer as a DBMS course deliverable. Everything is containerized via Docker Compose with CI/CD through GitHub Actions.

---

## 2. Technology Stack

| Layer | Technologies |
|-------|-------------|
| **Frontend** | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4, Radix UI (60+ shadcn/ui components), Socket.IO client, Recharts, React Hook Form + Zod, next-themes |
| **Backend** | Node.js 20, Express.js 4, MongoDB 7 + Mongoose 8, Redis (ioredis), Bull queue, Socket.IO, JWT (jsonwebtoken), bcryptjs, Helmet, CORS, express-rate-limit, Multer, fluent-ffmpeg, exifr, PDFKit, Nodemailer, Winston logger, Joi |
| **ML Service** | Python 3.9, Flask, Flask-CORS, PyTorch, HuggingFace Transformers (pipeline API), Pillow, OpenCV, wav2vec2 (audio), librosa |
| **Dual DB Layer** | MongoDB (runtime, Mongoose schemas) + MySQL 8 (DBMS course: DDL/DML/DQL/PL-SQL triggers, procedures, cursors, transactions, 3NF/BCNF) |
| **Infrastructure** | Docker, Docker Compose (4 services + named volumes + bridge network), GitHub Actions CI (backend tests, frontend lint/typecheck/build, ML pytest, Docker build, Trivy SARIF scan) |
| **Auth** | JWT (access + refresh tokens), Google OAuth 2.0 (GIS), bcrypt password hashing (12 rounds), RBAC (3 roles × granular permissions) |

---

## 3. System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│  CLIENT LAYER                                                 │
│  Next.js 16 Frontend (port 3002) — React 19, TypeScript      │
│  Landing page → Login → Dashboard / Scanner / Vault / Admin  │
└──────────────┬───────────────────────────────────────────────┘
               │ HTTP REST + WebSocket (Socket.IO)
┌──────────────▼───────────────────────────────────────────────┐
│  API LAYER                                                    │
│  Express.js Backend (port 3001)                               │
│  ┌──────────┐ ┌──────────┐ ┌───────────┐ ┌──────────┐       │
│  │Perception│→│Detection │→│Compression│→│Cognitive │       │
│  │  Agent  │ │  Agent   │ │   Agent   │ │  Agent   │       │
│  └──────────┘ └────┬─────┘ └───────────┘ └──────────┘       │
│       │             │                                         │
│       │    ┌────────▼────────┐    ┌──────────────┐           │
│       └───→│  ML Service     │    │  Bull Queue   │           │
│            │  (Flask, :5001) │    │  (Redis-backed)│          │
│            └─────────────────┘    └──────────────┘           │
└──────────────┬───────────────────────────────────────────────┘
               │
┌──────────────▼───────────────────────────────────────────────┐
│  DATA LAYER                                                   │
│  MongoDB (:27019)  │  Redis (:6380)  │  File Storage (uploads)│
│  MySQL (sentinel_db — course deliverable, separate)          │
└──────────────────────────────────────────────────────────────┘
```

### Ports
| Service | Port | Purpose |
|---------|------|---------|
| Frontend (Next.js) | 3002 | Web UI |
| Backend (Express) | 3001 | REST API + WebSocket |
| ML Service (Flask) | 5001 (→5000) | Model inference |
| MongoDB | 27019 (→27017) | Primary datastore |
| Redis | 6380 (→6379) | Cache + Bull queue |

---

## 4. The 4-Agent AI Pipeline

The core innovation is a sequential agentic pipeline in `backend/src/agents/`:

### 4.1 Perception Agent (`perception.agent.js`)
- Hashes the uploaded file (SHA-256) for integrity/dedup
- Uses **FFmpeg/ffprobe** to extract metadata (codec, bitrate, resolution, duration, sample rate, channels)
- Detects media type (VIDEO / AUDIO / IMAGE) via extension + format name
- Extracts video frames (up to 60 at 1 fps, scene-change-aware), extracts audio track, normalizes media
- Extracts **GPS coordinates from image EXIF** data (via `exifr`)
- Output: `perceptionData` with hash, mediaType, metadata, extractedFrames[], extractedAudio

### 4.2 Detection Agent (`detection.agent.js`)
- Calls the ML service via HTTP (`ml-client.js`) with retry logic (3 attempts, exponential backoff)
- Aggregates per-frame predictions using **confidence-weighted mean**
- Computes statistical metrics: variance, standard deviation, uncertainty (scaled 0–100)
- Returns: riskScore, confidence, videoScore, audioScore, ganFingerprint, temporalConsistency, peakRisk, meanRisk, facesDetected

### 4.3 Compression Agent (`compression.agent.js`)
- Assesses media quality: bitrate tiers (very low / low / moderate Mbps), bits-per-pixel ratio, resolution tiers
- Deducts from a 100-point quality score based on compression artifacts
- Reduces confidence for low-quality media (tiered reductions at thresholds 40/60/80)
- Adjusts risk scores based on quality — low-quality media gets uncertainty penalties

### 4.4 Cognitive Agent (`cognitive.agent.js`)
- Converts raw scores into a final **verdict** (DEEPFAKE / SUSPICIOUS / AUTHENTIC)
- Uses **dynamic, context-aware thresholds** (default: DEEPFAKE ≥75%, SUSPICIOUS 40–74%, AUTHENTIC <40%)
- Adjusts thresholds based on: bitrate (low bitrate → higher threshold), uncertainty (>20 → higher), media type (images → lower threshold, multi-frame video → lower)
- Thresholds are clamped: deepfake [55–90], suspicious [25–55]
- Generates human-readable explanations array

### Pipeline Flow (in `scan.service.js → processScan`)
```
Upload → Perception (25%) → Detection (50%) → Compression (75%) → Cognitive (90%) → COMPLETED
   │                                                                              │
   └────────────── WebSocket progress events at each stage ◄──────────────────────┘
```

---

## 5. ML Service (Python/Flask)

**Location:** `ml-service/` (7 Python files)

### Models
| Model | Type | Accuracy | Source |
|-------|------|----------|--------|
| `deepfake-detector-model-v1` | Image classification (SigLIP-based) | 94.44% | HuggingFace: `prithivMLmods/deepfake-detector-model-v1` |
| `wav2vec2-large-xlsr-deepfake-audio-classification` | Audio classification | 92.86% | HuggingFace: `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` |

### Key modules
- **`model_loader.py`** — Singleton pipeline loader, CPU/GPU auto-detection (CUDA), **hot-swap** support for replacing the model after retraining without restart
- **`preprocessing.py`** — Image loading, EXIF rotation, RGB conversion, face detection & cropping (OpenCV Haar cascades)
- **`audio_preprocessing.py`** — Audio loading, resampling to 16kHz, normalization for wav2vec2
- **`face_detection.py`** — Face detection and cropping before inference
- **`trainer.py`** — Background-thread fine-tuning with HuggingFace Trainer, checkpoint saving, callback to backend on completion
- **`dataset_builder.py`** — Builds train/val splits from labeled uploads (real vs fake)
- **`app.py`** — Flask API with endpoints: `/api/v1/detect` (inference), `/api/v1/retrain`, `/api/v1/training/status`, `/health`

### Inference logic
- All thresholds are **environment-variable driven** (no magic numbers): `ML_MAX_FRAMES`, `ML_VIDEO_WEIGHT` (0.60), `ML_AUDIO_WEIGHT` (0.40), face-penalty tiers, peak-blend fraction
- Video + audio fusion: `risk = video_weight × video_score + audio_weight × audio_score`
- Face-detection-rate penalties: <30% → −20, <50% → −10, <70% → −5 confidence
- Peak-risk blending: if peak risk exceeds mean by >10 points, blend 30% of peak into final score

### Training dataset
- `dataset_preview.csv` shows 140,000 total samples (100k train / 20k val / 20k test, 50/50 real/fake split)

---

## 6. Self-Learning / Adaptive System

**Location:** `backend/src/learning/`

The system continuously improves from human feedback (corrective verdicts on scans):

- **`learning.scheduler.js`** — Bull repeatable cron job (hourly, `0 * * * *`) that checks if feedback count since last cycle ≥ threshold (default 50) → triggers a learning cycle
- **`learning.service.js`** — Orchestrates a full cycle across all 4 agents:
  1. **Detection** → calls ML service `/api/v1/retrain` to fine-tune the model
  2. **Perception** → adapts frame extraction parameters (`adaptive-perception.js`)
  3. **Compression** → adapts quality thresholds (`adaptive-compression.js`)
  4. **Cognitive** → Bayesian threshold adaptation from FP/FN analysis (`adaptive-cognitive.js`, learning rate 0.1)
- **`learning.model.js`** — 3 MongoDB collections: `training_history`, `learning_params`, `learning_cycle_logs`
- Learned params are loaded at runtime by each agent with fallback to defaults

---

## 7. Backend API Surface

**Base:** `http://localhost:3001/api`

| Router | Prefix | Key Endpoints | Permissions |
|--------|--------|---------------|-------------|
| Auth | `/api/auth` | `POST /register`, `POST /login`, `POST /google`, `GET /me`, `PATCH /me`, `PATCH /me/password`, password reset | Public / JWT |
| Scans | `/api/scans` | `POST /upload`, `POST /batch` (max 50 files), `GET /history`, `GET /:id`, `PATCH /:id/tags`, `DELETE /:id`, `POST /:id/share`, `POST /:id/comments`, `POST /:id/assign`, `POST /:id/feedback` | `scan:*` |
| Users | `/api/users` | Profile CRUD, activity | `user:*` |
| Admin | `/api/admin` | `GET /stats`, `GET /ml/health`, `GET /ml/config`, analytics (overview/trends/users/scans), user management, sessions, audit, ML config | `system:admin` |
| Learning | `/api/admin/learning` | Trigger cycle, get params, training-complete callback | admin |
| Audit | `/api/admin/audit` | Audit log queries | `audit:view` |
| Notifications | `/api/notifications` | List, mark read, preferences | JWT |
| Cases | `/api/cases` | Case management for investigations | `case:*` |
| Reports | `/api/reports` | PDF/JSON/CSV export | `report:generate` |

### Security middleware stack
Helmet (security headers) → CORS (origin allowlist, dev localhost bypass) → Rate limiting (100 req/15min, skips localhost + Docker 172.x) → JWT auth → RBAC permission check → Multer upload → error handler

### WebSocket (Socket.IO)
Real-time scan progress: `scan:progress`, `scan:complete`, `scan:failed`, per-user targeted events. Frontend subscribes per scanId via `lib/socket.ts`.

---

## 8. Authentication & Authorization (RBAC)

### Auth methods
- **Email/password** — bcrypt hash (12 rounds), JWT access (24h) + refresh (7d) tokens
- **Google OAuth** — GIS ID token verification, auto user creation/linking
- Tokens stored in localStorage (frontend), sent as `Bearer` header

### Roles & Permissions (`security/rbac.js`)
| Role | Key Permissions |
|------|-----------------|
| **admin** | Everything: user CRUD, system config, all scans, audit, sessions, analytics, evidence manage, export all |
| **operative** | `scan:upload`, `scan:view` (own), `scan:export` |
| **analyst** | `scan:view:all`, `scan:edit`, `scan:export`, `scan:assign`, `scan:annotate`, case CRUD, reports, evidence view, audit view, analytics |

30 granular permissions defined (scan:*, user:*, case:*, report:*, evidence:*, audit:*, session:*, system:*, view:analytics).

---

## 9. Frontend (Next.js 16)

### Pages (`app/`)
| Route | Description |
|-------|-------------|
| `/` | Landing page (hero, stats, features, how-it-works, CTA) — dark tactical/military theme |
| `/login` | Login + Google sign-in, scanline animation, grid background |
| `/dashboard` | Mission control: stats cards, recent scans, quick actions |
| `/scanner` | Media scanner: single + batch upload (drag-drop), live WebSocket progress, verdict display with explanations, GPS display |
| `/vault` | Evidence vault: secure file listing with SHA-256 integrity verification |
| `/analytics` | Charts dashboard (Recharts): trends, user activity, scan distribution |
| `/audit` | Audit log viewer with filters + CSV export |
| `/profile` | Profile info, change password, notification preferences |
| `/admin` | Admin panel: user stats, ML health, links to sub-pages |
| `/admin/users` | User management (list, create, edit, roles) |
| `/admin/ml` | ML service health, model config, training trigger |
| `/admin/audit` | Admin-level audit log |
| `/admin/sessions` | Active session management |
| `/admin/config` | System configuration |

### Key components
- **`tactical-shell.tsx`** — App shell with sidebar nav (role-conditional items), GPS readout, user info, logout
- **`media-scanner.tsx`** — Core scanner: file select, batch mode, XHR upload with progress, Socket.IO subscription, result rendering
- **`evidence-vault.tsx`** — Evidence listing with integrity check
- **`login-form.tsx`** — Email/password + Google OAuth forms
- **60+ shadcn/ui components** in `components/ui/` (accordion, dialog, dropdown, table, chart, sidebar, toast, etc.)
- Route guards: `protected-route.tsx`, `admin-protected-route.tsx`, `analytics-protected-route.tsx`

### State management
- **Auth Context** (`contexts/auth-context.tsx`) — user, token, login/signup/Google login/logout, localStorage persistence
- **API layer** (`lib/api.ts`) — typed fetch wrapper with auth header injection, XHR upload with progress callback
- **Socket layer** (`lib/socket.ts`) — Socket.IO client singleton, scan event subscription

### Styling
Tailwind CSS v4, dark theme by default (`<html className="dark">`), monospace font (Geist Mono), tactical/military aesthetic (uppercase, tracking-wider, scanlines, corner brackets, primary green accent).

---

## 10. Databases

### 10.1 MongoDB (Runtime — Mongoose schemas)
| Collection | Model | Purpose |
|------------|-------|---------|
| `users` | `user.model.js` | Accounts, roles, Google ID, metadata, notification prefs |
| `scans` | `scan.model.js` | Scan records: file info, hash, status, result (verdict/confidence/riskScore/explanations), processingData (all 4 agent outputs), GPS, tags, batchId, sharedWith, comments, feedback |
| `auditlogs` | `audit.model.js` | Action audit trail |
| `notifications` | `notification.model.js` | In-app notifications |
| `cases` | `case.model.js` | Investigation cases |
| `training_history` | `learning.model.js` | Model fine-tuning runs |
| `learning_params` | `learning.model.js` | Learned agent parameters |
| `learning_cycle_logs` | `learning.model.js` | Learning cycle executions |

### 10.2 MySQL (DBMS Course Deliverable — `database/`)
A complete relational implementation for the UCS310 DBMS course:

| File | Concepts |
|------|----------|
| `01_schema.sql` | DDL: 6 tables (VerdictTypes, Users, Scans, AuditLogs, Notifications, EvidenceVault), PK/FK/UNIQUE/CHECK constraints, indexes, 3NF/BCNF normalization (VerdictTypes lookup eliminates transitive dependency) |
| `02_seed.sql` | DML: realistic seed data for all tables |
| `03_queries.sql` | DQL: JOINs, GROUP BY, HAVING, subqueries, EXISTS, correlated subqueries, CREATE VIEW |
| `04_procedures.sql` | Stored procedures with TRANSACTION, SAVEPOINT, COMMIT, ROLLBACK, exception handlers |
| `05_functions.sql` | User-defined functions (DETERMINISTIC, READS SQL DATA) |
| `06_triggers.sql` | BEFORE/AFTER triggers: duplicate prevention (file hash), auto-audit, auto-notification, auto-verdict |
| `07_cursors.sql` | Explicit cursors, FETCH loops, parameterized cursors, temp tables for reports |
| `08_transactions.sql` | Transaction control, SAVEPOINT, isolation levels |
| `09_er_diagram.md` | ER diagram, cardinalities, normalization proof (1NF → BCNF) |

**Note:** The MySQL layer is an academic parallel implementation; the production runtime uses MongoDB.

---

## 11. File Processing & Media Handling

- **Upload:** Multer, max 500MB, allowed types: MP4/AVI/MOV/WebM, MP3/WAV/MPEG, JPEG/PNG
- **FFmpeg wrapper** (`utils/ffmpeg.js`): frame extraction (fps-based + scene-change), audio extraction, metadata via ffprobe, media normalization
- **EXIF** (`exifr`): GPS extraction from images
- **Encryption** (`security/encryption.js`): AES-256-CBC for file storage, SHA-256 for integrity hashing
- **Queue** (`utils/queue.js`): Bull queue on Redis for async batch processing (3 attempts, exponential backoff, 24h completed retention)
- **Cache** (`utils/cache.js`): Redis-backed caching with invalidation on scan completion

---

## 12. Notifications & Reports

- **Notifications:** In-app + email (Nodemailer/SMTP). Types: scan_complete, scan_failed, deepfake_detected, user_mention, comment, share, system. Priority levels (critical for deepfakes). User-configurable preferences (email on deepfake / on all / in-app).
- **Reports/Export:** PDF (PDFKit), JSON, CSV export of scan results. `scans/export.service.js`.

---

## 13. DevOps & Deployment

### Docker Compose (`docker-compose.yml`)
4 services on a bridge network with health checks and named volumes:
- `mongodb` (mongo:7.0) — ports 27019:27017, volume `mongo-data`
- `redis` (redis:7-alpine, AOF persistence) — ports 6380:6379, volume `redis-data`
- `backend` (Node.js, built from `backend/Dockerfile`) — port 3001, depends on mongodb/redis/ml-service, shared `uploads` volume
- `ml-service` (python:3.9-slim) — port 5001:5000, shared `uploads` + `ml-checkpoints` volumes, model mounted at `/app/model`
- `frontend` (node:20-alpine, multi-stage build) — port 3002:3000, standalone output
- Optional GPU service commented out (NVIDIA runtime)

### CI/CD (`.github/workflows/ci.yml`)
4 jobs on push/PR to main/develop:
1. **backend-test** — MongoDB service container, `npm ci`, lint, Jest tests, codecov
2. **frontend-test** — `npm ci`, ESLint, `tsc --noEmit`, `next build`
3. **ml-service-test** — Python 3.10, pytest with coverage
4. **docker-build** — Buildx builds for all 3 images (no push)
5. **security-scan** — Trivy FS scan → SARIF → GitHub Security (CodeQL upload)

### Scripts
- `start.sh` / `stop.sh` — service lifecycle
- `docker-start.sh` / `docker-start.bat` — Docker convenience wrappers
- `scripts/verify-learning.sh` / `docker-verify-learning.sh` — learning system verification
- Backend scripts: seed users, set admin, kill ports, setup roles

---

## 14. Key Design Decisions & Notable Patterns

1. **Agentic pipeline over monolithic inference** — each agent has a single responsibility and passes structured data forward; enables independent tuning/learning per agent
2. **Env-driven inference config** — all ML thresholds are env vars, no magic numbers in inference logic
3. **Graceful degradation** — Redis, email, ML service, and learning scheduler are all optional at startup (try/catch with warnings); system works without them
4. **Self-learning loop** — human corrective feedback drives both parameter adaptation (fast, per-agent) and model retraining (slow, ML service); scheduled hourly via Bull cron
5. **Hot-swappable model** — ML service can replace the inference model at runtime after retraining without restart
6. **Dual database** — MongoDB for production flexibility (nested scan processing data), MySQL/PL-SQL for academic rigor (normalization, triggers, transactions)
7. **Security-first defaults** — production env validation throws on weak JWT_SECRET/ENCRYPTION_KEY; Helmet + rate limiting + RBAC; SHA-256 integrity; AES-256-CBC encryption
8. **Real-time UX** — Socket.IO pushes progress at each pipeline stage so users see live updates during long video scans
9. **Batch processing** — up to 50 files per batch via Bull queue, not blocking the HTTP request

---

## 15. Codebase Statistics

| Metric | Count |
|--------|-------|
| Total source LOC (TS/TSX/JS/PY/SQL) | ~32,000 |
| TypeScript/TSX files | 105 |
| JavaScript files (backend) | 76 |
| Python files (ML service) | 7 |
| SQL files (DBMS layer) | 9 |
| Markdown docs | 32 |
| UI components (shadcn/Radix) | 60+ |
| Backend API routers | 9 |
| Frontend pages | 13 |
| Agent modules | 4 |
| Mongoose models | 8 collections |
| MySQL tables | 6 |
| RBAC permissions | 30 |
| Docker services | 4 (+1 optional GPU) |

---

## 16. Strengths

- **Well-structured agent pipeline** with clear data flow and per-stage WebSocket progress
- **Self-learning capability** is genuinely differentiated — most deepfake tools are static
- **Dual DB layer** elegantly satisfies both production needs and academic requirements
- **Comprehensive security**: Helmet, rate limiting, JWT, RBAC, bcrypt, AES-256, SHA-256, production env validation, Trivy in CI
- **Modern frontend** with polished tactical UI, real-time updates, batch upload, rich analytics
- **Fully containerized** with health checks, shared volumes, and CI/CD
- **Extensive documentation**: README, ARCHITECTURE, API, DEPLOYMENT, synopsis, DBMS explanation, Docker guides, presentation decks

## 17. Potential Gaps / Areas for Improvement

- **JWT in localStorage** is vulnerable to XSS token theft — httpOnly cookies would be more secure (noted in `middleware.ts` comments)
- **Rate limiting bypass** for all localhost/Docker IPs — fine for dev, but the `172.x` wildcard is broad
- **Default secrets** in `docker-compose.yml` (`sentinel-deepfake-jwt-secret-key-dev-32chars`) — safe for dev only, env validation catches this in production
- **`ignoreBuildErrors: true`** in `next.config.mjs` — TypeScript errors won't fail the build
- **ARCHITECTURE.md** mentions EfficientNet-B0 while README/ML service use SigLIP — doc drift
- **No input sanitization layer** visible beyond express-validator/Joi on some routes — worth auditing all controllers
- **Single ML service instance** — no horizontal scaling of the CPU/GPU-intensive inference layer in the default compose (GPU variant is commented out)
- **AES-256-CBC with static IV** — IV is derived from env and reused; GCM or per-file random IV would be stronger
