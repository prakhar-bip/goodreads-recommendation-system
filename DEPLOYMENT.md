# Deployment Guide (Render + Optional Vercel Frontend)

This project is pre-configured for **zero-effort live cloud deployment**. All compact serving assets (`artifacts/`, ~18.7 MB total) are included in the repository, and the production Docker container uses **ONNX Runtime + pure-NumPy User Tower + FAISS** (~129 MB RAM RSS) so it runs comfortably within **Render's 512 MB Free Tier**.

---

## Option 1: Deploy Live Full-Stack on Render (Recommended)

Render hosts both the **Interactive Web Dashboard (`/`)** and the **FastAPI Neural Retrieval API (`/api/*`, `/docs`)** from a single live URL (`https://<your-service>.onrender.com`).

### Steps
1. **Commit and push** your latest changes (including `artifacts/`, `Dockerfile`, `render.yaml`, and `requirements-deploy.txt`) to GitHub (`main` branch).
2. Log in to [Render](https://render.com) and click **New + -> Blueprint** (or **New + -> Web Service**).
3. Connect your GitHub repository `goodreads-recommendation-system`.
   - Render automatically detects [`render.yaml`](render.yaml) and [`Dockerfile`](Dockerfile).
   - Health check path is pre-configured to `/health`.
4. Click **Apply** / **Create Web Service**.
   - Docker build installs [`requirements-deploy.txt`](requirements-deploy.txt), copies `src/api` and `artifacts/`, and pre-caches `all-MiniLM-L6-v2` ONNX weights inside the image.
5. Once live, verify:
   - Dashboard: `https://<your-service>.onrender.com/`
   - Swagger API Docs: `https://<your-service>.onrender.com/docs`
   - Health Check: `https://<your-service>.onrender.com/health`

> **Note on Render Free Tier:** Free instances spin down after 15 minutes of inactivity. Thanks to pre-cached ONNX weights and compact `artifacts/`, cold wake-up completes in a few seconds.

---

## Option 2: Vercel Frontend + Render API (Split Architecture)

Vercel serverless functions have a 250 MB bundle cap and cannot run native `faiss-cpu` + `onnxruntime` + 10k vector indexes comfortably. If you want a **Vercel** URL for your portfolio:
1. Deploy the FastAPI backend on **Render** (Option 1 above). `CORS` is already enabled (`ALLOWED_ORIGINS=*`).
2. Host a static copy of `src/api/templates/index.html` on **Vercel** with `const API_BASE = "https://<your-service>.onrender.com";` (replacing `{{ api_base_url }}`).

---

## Option 3: Local Docker / VPS

```bash
docker compose up --build
```
Then open `http://localhost:8000`.
