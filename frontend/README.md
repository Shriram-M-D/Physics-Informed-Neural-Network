# frontend/: Web Dashboard

**Owner:** frontend teammate. Only the frontend owner edits this folder. Data comes from the backend through [`docs/api/API_CONTRACT.md`](../docs/api/API_CONTRACT.md).

## Recommended stack

The frontend owner can change any of this; record the change in `IMPLEMENTATION_PLAN.md`.

| Concern | Choice | Why |
|---|---|---|
| Build / framework | Vite + React + TypeScript | Fast dev server, typed API models |
| Maps | MapLibre GL JS (with `react-map-gl`) | Free, no API token, WebGL handles grid layers |
| Charts | Plotly.js or Recharts | Time series with uncertainty bands, metric bars |
| Data fetching | TanStack Query | Caching, loading and error states |
| Mocks | MSW (Mock Service Worker) serving `../docs/api/examples/*.json` | Develop with no backend |
| Global state | Zustand (or React context) | Selected region / date / model / variable |
| Styling | Tailwind CSS or CSS Modules | Pick one, stay consistent |
| Tests | Vitest + React Testing Library; Playwright for one smoke flow | — |

## Setup

```bash
cd frontend
npm create vite@latest . -- --template react-ts   # first time only
npm install
cp .env.example .env.local
npm run dev                                         # http://localhost:5173
```

- `VITE_USE_MOCKS=true`: the app runs entirely on the example JSON, with no backend.
- `VITE_USE_MOCKS=false` and `VITE_API_BASE_URL=http://localhost:8000/api/v1`: the app uses the live backend.

## Rules

- Only edit files inside `frontend/`. To change the API shape, open a `contract/*` PR (see the contract).
- Read mocks from `../docs/api/examples/`. Don't copy them into `frontend/`, so there is one source of truth.
- Never compute metrics in the UI. Display what `/metrics` returns.

See [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) for the step-by-step plan.
