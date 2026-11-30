# SENTINEL — Proposal Deck (Final Content + Design + Diagrams)

**Team:** Harshdeep Athawale (1024031062) · Girikshit Gupta (roll no.)
**Format:** 6 slides, 16:9 (1920×1080), about 8–10 minutes plus questions
**Goal:** pitch SENTINEL as a strong, working, multi-model deepfake detection platform and get the proposal approved.

---

## Part A — Visual Design (matching the Canva "ML Project" deck)

Reference deck: Canva "ML Project" (`DAHYBFC7_zE`). Reuse the same background style on every slide.

### Background
- Solid **black** base (`#000000`).
- Large, heavily **blurred gradient orbs** in blue (`#1E5BC6` → `#4A90E2`) with a faint warm orange/peach edge (`#E8A87C` at low opacity).
- Place the orb differently on each slide so the deck feels alive:
  - Title: soft blue wave across the top-left and bottom-right.
  - Content slides: one big orb on the right **or** left, with text on the other side.
  - Diagram slides: orb pushed to a corner and dimmed (about 40% opacity) so the diagram stays readable.
- **Easiest way in Canva:** duplicate the "ML Project" deck, delete its text, and keep the background elements. Every slide keeps the exact same look.

### Fonts (standard and clean)
Replace the condensed display font and the techy body font with standard ones:

| Use | Font | Size | Style |
|---|---|---|---|
| Slide titles | **Montserrat** ExtraBold | 96–120 pt | UPPERCASE, pale cyan |
| Section labels | **Montserrat** Bold | 28 pt | UPPERCASE, white, letter-spacing +5% |
| Body text | **Open Sans** (or Inter) Regular | 24–28 pt | white, left-aligned (not justified) |
| Diagram labels | **Open Sans** SemiBold | 18–22 pt | white or dark on light boxes |

Fallback if a font is missing in PowerPoint: Arial Black for titles, Arial for body.

### Colors
| Role | Hex |
|---|---|
| Background | `#000000` |
| Title / accent (pale cyan, same as reference deck) | `#D4F7FF` |
| Body text | `#FFFFFF` |
| Secondary text | `#B8C4D6` |
| Diagram boxes | `#0F1E33` fill, `#4A90E2` 2px border |
| Highlight (verdict: deepfake) | `#FF5C5C` |
| Highlight (verdict: authentic) | `#3DDC97` |
| Highlight (verdict: suspicious) | `#FFC857` |

### Recurring elements (copied from the reference deck)
- Small pale-cyan **chips** bottom-left on the title slide: `UML501 · TIET` and `GROUP OF TWO`.
- **↘ arrow** icon in the bottom-right corner of every slide.
- Institute logo top-left on the title slide.

---

## Part B — Slide Content

### Slide 1 — Title

**Big title:** SENTINEL
**Subtitle:** Multi-Model Deepfake Detection & Authenticity Verification
**Names line:** Harshdeep Athawale 1024031062 · Girikshit Gupta (roll no.)
**Chips:** UML501 · TIET | GROUP OF TWO

*Speaker opener:* "Anyone can now make a convincing fake video in minutes. We built SENTINEL to tell what is real from what is not, and to explain why."

---

### Slide 2 — Introduction & Motivation

**Title:** THE PROBLEM
**Label:** WHY DEEPFAKES NEED A NEW KIND OF DETECTOR

**Left column — the threat**
- Face-swap apps, diffusion models and voice cloning make realistic fakes free and instant.
- They are already used for fraud, impersonation, misinformation and fake evidence.
- Each generator leaves a **different fingerprint**: blending seams, lighting errors, hidden frequency patterns.

**Right column — the gap**
- Most detectors rely on **one model**, which looks for **one kind** of fingerprint.
- They return a single score with no explanation, so people cannot trust or act on the result.
- New generation methods appear faster than single models can keep up.

**Bottom strip (one line, large):** *One model sees one kind of evidence. SENTINEL looks at three.*

**Visual (optional):** real face vs. AI-generated face side by side, labeled "Which one is fake?"

---

### Slide 3 — Our Solution

**Title:** OUR SOLUTION
**Label:** THREE EXPERT MODELS, ONE CONFIDENT VERDICT

| Model | What it catches | Backbone |
|---|---|---|
| **Spatial Expert** | Blending seams, skin texture, warping around the face | EfficientNet-B4 trained with self-blended images |
| **Semantic Expert** | Wrong lighting, geometry and context: "does this look right?" | CLIP ViT-L / DINOv2 fine-tuned with LoRA |
| **Frequency Expert** | GAN and diffusion fingerprints invisible to the eye | FFT / DCT spectrum CNN |
| **Fusion Layer** | Combines all three scores and their agreement | Stacking meta-learner (logistic regression / LightGBM) |

**What the user gets**
- A clear verdict: **AUTHENTIC / SUSPICIOUS / DEEPFAKE**
- A **per-model breakdown** ("3 of 3 experts flagged manipulation")
- **Heatmaps** showing exactly where the manipulation is
- A **"needs human review"** flag when the experts disagree

**Visual:** Diagram 2 (Ensemble Pipeline).

*Speaker line:* "Each expert covers the blind spots of the others, the way a panel of specialists beats a single doctor."

---

### Slide 4 — System Architecture

**Title:** ARCHITECTURE
**Label:** A PRODUCTION-READY, AGENTIC PIPELINE

**Visual (main):** Diagram 1 (System Architecture), taking up about 70% of the slide.

**Side notes (3 bullets):**
- **4 intelligent agents**: Perception → Detection → Compression → Cognitive
- **Real-time** progress over WebSockets, batch uploads of up to 50 files
- **Fully containerized** with Docker, GPU-ready

*Speaker line:* "Upload a file and four agents take over: one prepares the media, one runs the experts, one corrects for compression, and one writes the final report."

---

### Slide 5 — How It's Built

**Title:** HOW IT'S BUILT
**Label:** MODERN, SCALABLE, SECURE

Three columns, matching the "How It's Built" layout of the reference deck:

**The Application**
Next.js and TypeScript frontend with a live dashboard, scanner, evidence vault and admin panel. Express.js backend running the 4-agent pipeline, with JWT authentication and role-based access (Admin, Operative, Analyst).

**The Intelligence**
PyTorch, HuggingFace Transformers and timm power the three expert models. OpenCV face detection crops faces before analysis. FastAPI serves the ensemble, returning per-model scores, the fused verdict and heatmaps.

**The Data & Deployment**
PostgreSQL stores users, scans, per-model results and audit logs with full integrity. Redis handles the job queue and caching. Everything runs in Docker Compose with GPU support.

**Visual (small, bottom):** Diagram 9 (Deployment) or a row of tech logos.

---

### Slide 6 — Roadmap, Evaluation & Impact

**Title:** ROADMAP & IMPACT
**Label:** FROM PROPOSAL TO DEPLOYMENT

**Roadmap (Diagram 10 as a horizontal timeline)**
Week 1 Data & face pipeline → Week 2 Spatial + Semantic experts → Week 3 Frequency expert → Week 4 Fusion + calibration → Week 5 Integration + heatmaps → Week 6 Evaluation + demo

**How we will measure success**
- Accuracy, Precision, Recall, F1 and **AUC-ROC** for each expert and for the ensemble
- **Cross-dataset testing**: trained on FaceForensics++, tested on Celeb-DF v2
- **Robustness** against compression, resizing and blur
- **Ablation study** proving each expert adds value

**Impact**
- **Journalism & media**: verify footage before it goes live
- **Legal & forensics**: authenticate digital evidence
- **Banking & KYC**: stop face-swap identity fraud
- **Social platforms**: flag manipulated content at upload

**Closing line (large):** *SENTINEL doesn't just say "fake". It shows why.*

Then: **THANK YOU · QUESTIONS?**

---

## Part C — Diagram Brainstorm

All diagrams below are written in **Mermaid**. Paste each into https://mermaid.live, export as SVG/PNG, and drop it into Canva. Use the colors from Part A, or recolor in Canva after import.

**Where each diagram goes:**

| # | Diagram | Use on | Why it impresses |
|---|---|---|---|
| 1 | System Architecture | Slide 4 (main) | Shows a complete, real system |
| 2 | Multi-Model Ensemble Pipeline | Slide 3 (main) | The core ML idea in one picture |
| 3 | 4-Agent Sequence Diagram | Backup / Q&A | Shows the agentic design in detail |
| 4 | Use Case Diagram | Backup | Who uses it and how |
| 5 | DFD Level 0 & Level 1 | Backup | Standard SE diagram, clear data movement |
| 6 | ER Diagram (PostgreSQL) | Backup | Strong database design |
| 7 | Scan Lifecycle State Diagram | Backup | Robust status handling |
| 8 | Activity Diagram (scan flow) | Backup | Decision logic, including the human-review path |
| 9 | Deployment Diagram | Slide 5 (small) | Production readiness |
| 10 | Gantt Roadmap | Slide 6 | Clear, achievable plan |
| 11 | Model Training Pipeline | Backup | Shows ML rigor |

Keep diagrams 3–11 in a hidden **appendix** after the Thank You slide. If the professor asks "how does X work?", jump straight to it.

---

### Diagram 1 — System Architecture

```mermaid
flowchart TB
    subgraph CLIENT["CLIENT LAYER"]
        UI["Next.js Frontend<br/>Dashboard · Scanner · Evidence Vault · Admin"]
    end

    subgraph API["API LAYER — Express.js"]
        AUTH["Auth & RBAC<br/>JWT · Admin / Operative / Analyst"]
        subgraph AGENTS["4-Agent Pipeline"]
            P["Perception Agent<br/>frames · audio · metadata"]
            D["Detection Agent<br/>calls ML ensemble"]
            C["Compression Agent<br/>quality & re-encoding correction"]
            G["Cognitive Agent<br/>verdict · explanation · report"]
            P --> D --> C --> G
        end
        WS["WebSocket<br/>live progress"]
    end

    subgraph ML["ML LAYER — FastAPI Ensemble Service"]
        FACE["Face Detection & Crop"]
        S["Spatial Expert"]
        SE["Semantic Expert"]
        F["Frequency Expert"]
        FU["Fusion Meta-Learner"]
        FACE --> S & SE & F --> FU
    end

    subgraph DATA["DATA LAYER"]
        PG[("PostgreSQL<br/>users · scans · results · audit")]
        RD[("Redis<br/>queue · cache")]
        FS[("Secure File Storage<br/>encrypted evidence")]
    end

    UI -- "HTTPS / REST" --> AUTH --> P
    G -- "result" --> WS -- "real-time updates" --> UI
    D -- "REST" --> FACE
    FU -- "per-model + fused scores" --> D
    AGENTS --- PG
    AGENTS --- RD
    P --- FS
```

---

### Diagram 2 — Multi-Model Ensemble Pipeline

```mermaid
flowchart LR
    IN["Input<br/>Image / Video"] --> FR["Frame Sampling<br/>16–32 frames"]
    FR --> FD["Face Detection<br/>& Alignment"]

    FD --> S["Spatial Expert<br/>EfficientNet-B4 + SBI<br/><i>blending seams, texture</i>"]
    FD --> SE["Semantic Expert<br/>CLIP ViT-L + LoRA<br/><i>lighting, geometry</i>"]
    FD --> FFT["FFT / DCT Transform"] --> F["Frequency Expert<br/>Spectrum CNN<br/><i>GAN fingerprints</i>"]

    S --> FU
    SE --> FU
    F --> FU

    FU["Fusion Meta-Learner<br/>scores + agreement"] --> CAL["Calibration"]
    CAL --> AGG["Video-level<br/>Aggregation"]
    AGG --> V{"Verdict"}

    V -->|"≥ 75%"| DF["DEEPFAKE"]
    V -->|"40–74%"| SU["SUSPICIOUS"]
    V -->|"< 40%"| AU["AUTHENTIC"]
    V -.->|"experts disagree"| HR["NEEDS HUMAN REVIEW"]

    S -.-> HM["Grad-CAM Heatmaps"]
    SE -.-> HM
```

---

### Diagram 3 — 4-Agent Sequence Diagram

```mermaid
sequenceDiagram
    actor U as User
    participant FE as Frontend
    participant BE as Backend API
    participant PA as Perception Agent
    participant DA as Detection Agent
    participant ML as ML Ensemble
    participant CA as Compression Agent
    participant CG as Cognitive Agent
    participant DB as PostgreSQL

    U->>FE: Upload media
    FE->>BE: POST /api/scans/upload (JWT)
    BE->>DB: Create scan (PENDING)
    BE-->>FE: scanId
    BE->>PA: Process file
    PA->>PA: Hash, extract frames/audio, read metadata
    PA->>DA: Frames + metadata
    DA->>ML: POST /predict (frames)
    ML-->>DA: Spatial, semantic, frequency + fused scores
    DA->>CA: Detection results
    CA->>CA: Adjust for compression & quality
    CA->>CG: Adjusted scores
    CG->>CG: Verdict, explanation, uncertainty
    CG->>DB: Save results (COMPLETED)
    BE-->>FE: WebSocket: progress + final result
    FE-->>U: Verdict, per-model breakdown, heatmap
```

---

### Diagram 4 — Use Case Diagram

```mermaid
flowchart LR
    OP(["Operative"])
    AN(["Analyst"])
    AD(["Admin"])

    subgraph SYS["SENTINEL"]
        UC1(("Log in / Register"))
        UC2(("Upload media for scan"))
        UC3(("Batch scan up to 50 files"))
        UC4(("View verdict & per-model breakdown"))
        UC5(("View heatmaps"))
        UC6(("Store in Evidence Vault"))
        UC7(("Export report PDF / JSON / CSV"))
        UC8(("View analytics dashboard"))
        UC9(("Review flagged / uncertain scans"))
        UC10(("Manage users & roles"))
        UC11(("Monitor ML service health"))
        UC12(("View audit logs"))
    end

    OP --- UC1 & UC2 & UC3 & UC4 & UC5 & UC6 & UC7
    AN --- UC1 & UC4 & UC8 & UC9 & UC7
    AD --- UC1 & UC10 & UC11 & UC12 & UC8
```

---

### Diagram 5 — Data Flow Diagrams

**Level 0 (Context)**

```mermaid
flowchart LR
    U["User<br/>(Operative / Analyst)"] -- "media file, credentials" --> S(("SENTINEL<br/>System"))
    S -- "verdict, report, heatmap" --> U
    A["Admin"] -- "user & config changes" --> S
    S -- "health, audit logs, analytics" --> A
    S -- "frames" --> M["ML Ensemble Service"]
    M -- "scores" --> S
```

**Level 1**

```mermaid
flowchart LR
    U["User"] -->|credentials| P1(("1.0<br/>Authenticate"))
    P1 -->|token| U
    P1 <--> D1[("D1 Users")]

    U -->|media file| P2(("2.0<br/>Ingest & Pre-process"))
    P2 --> D2[("D2 Evidence Storage")]
    P2 -->|frames, metadata| P3(("3.0<br/>Multi-Model Detection"))
    P3 <-->|frames / scores| ML["ML Ensemble"]
    P3 -->|raw scores| P4(("4.0<br/>Compression Adjustment"))
    P4 -->|adjusted scores| P5(("5.0<br/>Verdict & Report"))
    P5 --> D3[("D3 Scans & Results")]
    P5 -->|verdict, report| U
    P1 & P2 & P5 --> D4[("D4 Audit Log")]
```

---

### Diagram 6 — ER Diagram (PostgreSQL)

```mermaid
erDiagram
    USERS ||--o{ SCANS : uploads
    USERS ||--o{ AUDIT_LOGS : performs
    USERS ||--o{ CASES : owns
    CASES ||--o{ SCANS : groups
    SCANS ||--|{ MODEL_RESULTS : has
    SCANS ||--o| REPORTS : produces
    SCANS ||--o{ FEEDBACK : receives
    USERS ||--o{ NOTIFICATIONS : receives

    USERS {
        uuid id PK
        string email UK
        string password_hash
        string operative_id UK
        enum role "ADMIN | OPERATIVE | ANALYST"
        boolean is_active
        timestamp created_at
    }
    SCANS {
        uuid id PK
        uuid user_id FK
        uuid case_id FK
        string file_name
        string sha256_hash UK
        enum media_type "IMAGE | VIDEO | AUDIO"
        enum status "PENDING | PROCESSING | COMPLETED | FAILED"
        enum verdict "AUTHENTIC | SUSPICIOUS | DEEPFAKE"
        float fused_score
        float agreement_rate
        boolean needs_review
        timestamp created_at
    }
    MODEL_RESULTS {
        uuid id PK
        uuid scan_id FK
        enum model "SPATIAL | SEMANTIC | FREQUENCY | FUSION"
        float score
        float confidence
        jsonb raw_output
        int latency_ms
    }
    CASES {
        uuid id PK
        uuid owner_id FK
        string title
        enum status
    }
    REPORTS {
        uuid id PK
        uuid scan_id FK
        enum format "PDF | JSON | CSV"
        string file_path
    }
    FEEDBACK {
        uuid id PK
        uuid scan_id FK
        uuid user_id FK
        enum label "CORRECT | INCORRECT"
    }
    AUDIT_LOGS {
        uuid id PK
        uuid user_id FK
        string action
        jsonb details
        string ip_address
        timestamp created_at
    }
    NOTIFICATIONS {
        uuid id PK
        uuid user_id FK
        string message
        boolean is_read
    }
```

---

### Diagram 7 — Scan Lifecycle (State Diagram)

```mermaid
stateDiagram-v2
    [*] --> PENDING : file uploaded
    PENDING --> PROCESSING : picked from queue
    PROCESSING --> PERCEPTION
    state PROCESSING {
        PERCEPTION --> DETECTION
        DETECTION --> COMPRESSION
        COMPRESSION --> COGNITIVE
    }
    PROCESSING --> COMPLETED : verdict ready
    PROCESSING --> NEEDS_REVIEW : experts disagree
    PROCESSING --> FAILED : error
    NEEDS_REVIEW --> COMPLETED : analyst decision
    FAILED --> PENDING : retry
    COMPLETED --> [*]
```

---

### Diagram 8 — Activity Diagram (Scan Flow)

```mermaid
flowchart TD
    A([Start]) --> B[User uploads media]
    B --> C{Valid type & size?}
    C -- No --> X[Show error] --> Z([End])
    C -- Yes --> D[Compute SHA-256 hash]
    D --> E{Already scanned?}
    E -- Yes --> R[Return cached result] --> Z
    E -- No --> F[Extract frames / audio]
    F --> G{Face found?}
    G -- Yes --> H[Crop & align face]
    G -- No --> I[Use full frame]
    H --> J[Run 3 experts in parallel]
    I --> J
    J --> K[Fuse scores + measure agreement]
    K --> L[Adjust for compression]
    L --> M{Experts agree?}
    M -- Yes --> N[Assign verdict]
    M -- No --> O[Flag for human review]
    N --> P[Generate report + heatmap]
    O --> P
    P --> Q[Save to PostgreSQL & notify user]
    Q --> Z
```

---

### Diagram 9 — Deployment Diagram

```mermaid
flowchart LR
    subgraph HOST["Docker Host (GPU-ready)"]
        subgraph NET["deepfake-network"]
            FE["frontend<br/>Next.js :3002"]
            BE["backend<br/>Express :3001"]
            ML["ml-service<br/>FastAPI + PyTorch :5001"]
            PG[("postgres<br/>:5432")]
            RD[("redis<br/>:6379")]
        end
        V1[["volume: uploads"]]
        V2[["volume: model weights"]]
        V3[["volume: pg-data"]]
    end

    USER["Browser"] -->|HTTPS| FE
    FE -->|REST + WebSocket| BE
    BE -->|REST| ML
    BE --> PG
    BE --> RD
    BE --- V1
    ML --- V1
    ML --- V2
    PG --- V3
```

---

### Diagram 10 — Roadmap (Gantt)

```mermaid
gantt
    title SENTINEL Roadmap (6 Weeks)
    dateFormat  YYYY-MM-DD
    axisFormat  Week %W

    section Data
    Dataset prep & face pipeline        :a1, 2026-10-19, 7d
    section Models
    Spatial expert                      :a2, after a1, 7d
    Semantic expert (CLIP + LoRA)       :a3, after a1, 7d
    Frequency expert                    :a4, after a2, 7d
    Fusion + calibration                :a5, after a4, 7d
    section Product
    PostgreSQL + FastAPI integration    :a6, after a4, 7d
    Per-model UI + heatmaps             :a7, after a5, 7d
    section Delivery
    Evaluation & ablation               :a8, after a5, 7d
    Final demo & report                 :a9, after a7, 5d
```

---

### Diagram 11 — Model Training Pipeline

```mermaid
flowchart LR
    DS["Datasets<br/>FaceForensics++ · Celeb-DF v2"] --> PRE["Frame Extraction<br/>Face Crop & Align"]
    PRE --> SPLIT["Video-level Split<br/>train / val / test"]
    SPLIT --> AUG["Augmentation<br/>JPEG · blur · resize · SBI"]
    AUG --> T1["Train Spatial"]
    AUG --> T2["Fine-tune Semantic (LoRA)"]
    AUG --> T3["Train Frequency"]
    T1 & T2 & T3 --> OOF["Out-of-fold Predictions"]
    OOF --> META["Train Fusion Meta-Learner"]
    META --> EVAL["Evaluate<br/>AUC · F1 · Cross-dataset"]
    EVAL --> REG["Model Registry<br/>W&B / MLflow"]
    REG --> SERVE["Deploy to FastAPI"]
```

---

## Part D — Q&A Preparation (confident answers)

| Question | Answer |
|---|---|
| Why three models instead of one bigger model? | Each generator leaves a different fingerprint. Spatial, semantic and frequency experts each catch what the others miss, so together they are far harder to fool. |
| What makes this better than existing detectors? | A complete working platform, not just a model: multi-model detection, explainable heatmaps, a human-review flag, an agentic pipeline, and secure evidence handling. |
| How will you prove the ensemble works? | Cross-dataset testing (FaceForensics++ → Celeb-DF) and an ablation study comparing every expert alone against the full ensemble. |
| Why PostgreSQL? | The data is relational (users → scans → per-model results → audit logs). Postgres gives integrity and transactions, and JSONB still stores raw model outputs. |
| How do you handle compressed social-media videos? | A dedicated Compression Agent corrects for re-encoding, and all experts are trained with compression augmentation. |
| Can it run in real time? | Models are loaded once at startup and frames are processed in batches. With a GPU, results arrive in seconds. |
| Is it secure? | JWT authentication, role-based access, encrypted evidence storage, SHA-256 integrity hashes and a full audit trail. |
| Where would this be used? | Newsrooms, forensic labs, banks (KYC), and social media moderation. |

---

## Part E — Pre-Presentation Checklist

- [ ] Duplicate the Canva "ML Project" deck and keep only its backgrounds.
- [ ] Switch fonts to Montserrat (titles) and Open Sans (body).
- [ ] Add Girikshit Gupta's roll number on slide 1.
- [ ] Render Diagrams 1, 2, 9 and 10 from Mermaid and place them on slides 3–6.
- [ ] Add Diagrams 3–8 and 11 as hidden appendix slides for Q&A.
- [ ] Take one screenshot of the live SENTINEL dashboard for slide 4 or 5.
- [ ] Rehearse once: about 1.5 minutes per slide.
