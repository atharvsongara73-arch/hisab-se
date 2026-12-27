# HISAB SE — Frontend

Single-page React + Vite + TypeScript frontend for **HISAB SE**, an AI influencer-marketing budget planner (ENCODE × Live2.ai challenge).

The backend is the single source of truth (`docs/API_CONTRACT.md`). The frontend never calculates, estimates, or invents numbers — it formats and displays exact values returned by the API.

## Environment Variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `VITE_API_BASE_URL` | `http://localhost:8000` | Base URL of the FastAPI backend |
| `VITE_USE_MOCK` | `false` | When `true`, serves contract example JSON from `docs/API_CONTRACT.md` with a loud **MOCK DATA** banner |

## Local Development

```bash
cd frontend
npm install
npm run dev
```

On Windows PowerShell (if script execution policy blocks `npm.ps1`), use `npm.cmd`:

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:5173`.

## Production Build

```bash
npm run build
npm run preview
```

`npm run build` runs strict TypeScript checking (`tsc -b`) followed by `vite build` into `dist/`.

## Deploy to Vercel (CLI)

1. Install the Vercel CLI (if needed):
   ```bash
   npm install -g vercel
   ```
2. From the `frontend/` directory, deploy:
   ```bash
   vercel
   ```
3. Set environment variables in Vercel (or via CLI):
   ```bash
   vercel env add VITE_API_BASE_URL
   vercel env add VITE_USE_MOCK
   ```
   Set `VITE_USE_MOCK` to `false` and `VITE_API_BASE_URL` to your deployed backend URL.
4. Deploy to production:
   ```bash
   vercel --prod
   ```

`vercel.json` includes an SPA rewrite rule redirecting all routes to `/index.html`.
