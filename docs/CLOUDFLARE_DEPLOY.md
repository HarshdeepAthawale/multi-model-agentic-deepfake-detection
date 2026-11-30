# Cloudflare Deployment Guide — SENTINEL

## Architecture

| Service | Cloudflare Product | URL |
|---|---|---|
| Next.js Frontend | Cloudflare Pages | `sentinel-frontend.pages.dev` |
| Express.js Backend | Cloudflare Containers (Worker) | `sentinel-backend.YOUR_SUBDOMAIN.workers.dev` |
| Flask ML Service | Cloudflare Containers (Worker) | `sentinel-ml.YOUR_SUBDOMAIN.workers.dev` |
| Database | MongoDB Atlas (free) | External — connect via MONGODB_URI |
| Cache/Sessions | Cloudflare KV (optional) | — |

> **Containers is in beta.** If your account doesn't have access, request it at https://developers.cloudflare.com/containers/

---

## Prerequisites

```powershell
# Set your API token (run in PowerShell — no ! prefix)
$env:CLOUDFLARE_API_TOKEN = "cfut_..."

# Install wrangler globally if not present
npm install -g wrangler

# Verify auth
npx wrangler whoami
```

---

## Step 1 — Frontend (Cloudflare Pages)

```powershell
# From project root
cd "C:\Users\Harshdeep Athawale\OneDrive\Documents\Projects\Deepfake-Detection-Authenticity-Verification-System"

# Build Next.js
npm run build

# Create Pages project and deploy
npx wrangler pages project create sentinel-frontend
npx wrangler pages deploy .next --project-name=sentinel-frontend
```

**Or connect GitHub (auto-deploy on push):**
1. Go to https://dash.cloudflare.com → Workers & Pages → Create → Connect to Git
2. Select repo: `HarshdeepAthawale/multi-model-agentic-deepfake-detection`
3. Build command: `npm run build`
4. Build output directory: `.next`
5. Add env vars (see Step 4)

---

## Step 2 — Backend (Cloudflare Containers)

```powershell
cd backend

# Deploy the Worker + Container
npx wrangler deploy

# Set required secrets (run each line separately)
npx wrangler secret put MONGODB_URI
npx wrangler secret put JWT_SECRET
npx wrangler secret put JWT_REFRESH_SECRET
npx wrangler secret put SESSION_SECRET
npx wrangler secret put GOOGLE_CLIENT_ID
npx wrangler secret put GOOGLE_CLIENT_SECRET
npx wrangler secret put FRONTEND_URL   # https://sentinel-frontend.pages.dev
npx wrangler secret put ML_SERVICE_URL # https://sentinel-ml.YOUR_SUBDOMAIN.workers.dev
```

---

## Step 3 — ML Service (Cloudflare Containers)

```powershell
cd ml-service

# Deploy the Worker + Container
npx wrangler deploy
```

No secrets needed for ML service. All config is in `wrangler.jsonc` vars.

---

## Step 4 — MongoDB Atlas Setup

1. Create free cluster at https://cloud.mongodb.com
2. Create database: `sentinel`
3. Create user + get connection string
4. Whitelist Cloudflare IPs (or use 0.0.0.0/0 for open access)
5. Set `MONGODB_URI` secret in Step 2

---

## Step 5 — Update Frontend API URLs

After backend and ML are deployed, set env vars in Pages:
```
NEXT_PUBLIC_API_URL=https://sentinel-backend.YOUR_SUBDOMAIN.workers.dev
NEXT_PUBLIC_WS_URL=wss://sentinel-backend.YOUR_SUBDOMAIN.workers.dev
```

Set via dashboard: Workers & Pages → sentinel-frontend → Settings → Environment Variables

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `containers not supported` | Request beta access at CF dashboard |
| Cold start timeout (~30s) | Increase client timeout; ML container pings `/health` on startup |
| MongoDB connection refused | Whitelist `0.0.0.0/0` in Atlas network access |
| `wrangler: command not found` | Run `npm install -g wrangler` |
| Token invalid | Re-create token at https://dash.cloudflare.com/profile/api-tokens |
