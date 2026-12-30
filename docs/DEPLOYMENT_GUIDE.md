# Deployment Guide — ChurnInsight AI

## 1. Local Development (SQLite)

### Prerequisites
- Python 3.11+
- Node.js 20+ (tested with v24) & npm

### One-Command ML Bootstrap
```bash
python scripts/bootstrap.py --mode standard --include-optional
```

### Start Backend
```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
- API Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/api/health`

### Start Frontend
```bash
cd frontend
npm install
npm run dev
```
- App URL: `http://localhost:5173`

## 2. Production Deployment (Docker Compose + PostgreSQL)

1. Copy `.env.example` to `.env` and set strong random values for `JWT_SECRET_KEY`, `POSTGRES_PASSWORD`, and seeded admin credentials (or clear `SEED_*` values in production).
2. Ensure datasets and trained artifacts exist under `data/` and `artifacts/` (or run `python scripts/bootstrap.py` in a container).
3. Start the stack:
```bash
docker compose up --build -d
```
- Frontend (Nginx): `http://localhost:3000`
- Backend (FastAPI): `http://localhost:8000`
- Database: PostgreSQL 16 (`pgdata` named volume)

## 3. Cloud Hosting Options
- **Frontend**: Vercel, Netlify, or Cloudflare Pages (`npm run build` in `frontend/`, set `VITE_API_BASE_URL` to backend HTTPS URL).
- **Backend & Worker**: Render, Railway, Fly.io, AWS ECS, or Google Cloud Run using the root `Dockerfile` with managed PostgreSQL and persistent volume storage for `artifacts/` and `data/`.
- **Security Checklist**: Always override `JWT_SECRET_KEY`, restrict `CORS_ORIGINS` to production HTTPS origins, disable auto-seeded default passwords, and enforce TLS termination at the ingress/load balancer.
