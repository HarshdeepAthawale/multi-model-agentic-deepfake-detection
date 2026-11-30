# SENTINEL — Cloudflare Full Deploy Script
# Run from project root after: npx wrangler login
# Usage: .\deploy-cloudflare.ps1

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot

Write-Host "`n=== SENTINEL Cloudflare Deployment ===" -ForegroundColor Cyan
Write-Host "Account: $(npx wrangler whoami 2>&1 | Select-String 'Account Name' | Select-Object -First 1)"

# ─── 1. FRONTEND — Cloudflare Pages ───────────────────────────────────────────
Write-Host "`n[1/3] Frontend — Cloudflare Pages" -ForegroundColor Yellow
Set-Location $ProjectRoot

Write-Host "  Building Next.js..."
npm run build

Write-Host "  Creating Pages project (skip if already exists)..."
npx wrangler pages project create sentinel-frontend 2>&1 | Out-Null

Write-Host "  Deploying to Pages..."
npx wrangler pages deploy .next --project-name=sentinel-frontend --branch=main
Write-Host "  Frontend deployed!" -ForegroundColor Green

# ─── 2. BACKEND — Cloudflare Containers ───────────────────────────────────────
Write-Host "`n[2/3] Backend — Cloudflare Containers" -ForegroundColor Yellow
Set-Location "$ProjectRoot\backend"

Write-Host "  Deploying backend container worker..."
npx wrangler deploy

Write-Host "  Setting required secrets (you will be prompted for each value)..."
$secrets = @("MONGODB_URI", "JWT_SECRET", "JWT_REFRESH_SECRET", "SESSION_SECRET",
             "GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET")
foreach ($secret in $secrets) {
    $val = Read-Host "  Enter value for $secret"
    $val | npx wrangler secret put $secret
}

$frontendUrl = "https://sentinel-frontend.pages.dev"
$frontendUrl | npx wrangler secret put FRONTEND_URL
Write-Host "  Backend deployed!" -ForegroundColor Green

# ─── 3. ML SERVICE — Cloudflare Containers ────────────────────────────────────
Write-Host "`n[3/3] ML Service — Cloudflare Containers" -ForegroundColor Yellow
Set-Location "$ProjectRoot\ml-service"

Write-Host "  Deploying ML container worker..."
npx wrangler deploy
Write-Host "  ML service deployed!" -ForegroundColor Green

# ─── Post-deploy summary ──────────────────────────────────────────────────────
Set-Location $ProjectRoot
Write-Host "`n=== Deployment Complete ===" -ForegroundColor Green
Write-Host "Frontend : https://sentinel-frontend.pages.dev"
Write-Host "Backend  : https://sentinel-backend.athawaleharshdeep.workers.dev"
Write-Host "ML       : https://sentinel-ml.athawaleharshdeep.workers.dev"
Write-Host "`nNext steps:"
Write-Host "  1. Set NEXT_PUBLIC_API_URL in Pages env vars (CF dashboard)"
Write-Host "  2. Set MONGODB_URI secret for backend if skipped above"
Write-Host "  3. See docs/CLOUDFLARE_DEPLOY.md for MongoDB Atlas setup"
