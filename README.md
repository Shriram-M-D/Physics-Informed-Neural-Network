# Physics-Informed Neural Networks for Regional Aquifer & Drought Forecasting

A physics-informed ML system that combines GRACE/GRACE-FO satellite gravimetry, ERA5-Land forcing, soil-moisture products and borehole water levels to estimate groundwater storage, infer unmetered pumping, and issue probabilistic drought warnings. Results are served to an interactive web dashboard.

## Repository layout

```
.
├── backend/            # OWNER: Shriram — data pipeline, PINN models, training, evaluation, REST API
├── frontend/           # OWNER: frontend teammate — web dashboard
├── docs/
│   ├── PRD.md                          # Product Requirements Document (both read; Shriram maintains)
│   ├── api/
│   │   ├── API_CONTRACT.md             # THE interface between backend and frontend (versioned)
│   │   └── examples/                   # Example JSON responses — frontend mocks are built from these
│   └── knowledge-base/                 # Technical KB + literature review / research gaps
├── .github/CODEOWNERS
├── .gitattributes                      # LF line endings, binary rules (prevents phantom conflicts)
└── .gitignore                          # OS/editor noise only; each subfolder has its own
```

| Who | Owns | Implementation plan |
|---|---|---|
| Shriram | `backend/`, `docs/` | [`backend/IMPLEMENTATION_PLAN.md`](backend/IMPLEMENTATION_PLAN.md) |
| Frontend teammate | `frontend/` | [`frontend/IMPLEMENTATION_PLAN.md`](frontend/IMPLEMENTATION_PLAN.md) |

Start with [`docs/PRD.md`](docs/PRD.md), then [`docs/api/API_CONTRACT.md`](docs/api/API_CONTRACT.md).

## Rules that keep us merge-conflict-free

1. **Stay in your folder.** Backend work touches only `backend/` (and `docs/`). Frontend work touches only `frontend/`. Nothing at the repo root changes after initial setup without a heads-up.
2. **No shared dependency files.** Python deps live in `backend/pyproject.toml`; JS deps in `frontend/package.json`. Each folder has its own `.gitignore`, `.env.example`, and lockfile.
3. **The API contract is the only shared surface.** Changes to `docs/api/` go in a dedicated PR (`contract/<change>` branch), bump the contract version, update the example JSON, and need approval from both people. Never change the contract inside a feature PR.
4. **Branch per task, short-lived.** Name branches `be/<task>` or `fe/<task>` (e.g. `be/grace-loader`, `fe/well-timeseries-chart`). Rebase on `main` before opening a PR. Keep PRs small.
5. **`main` is protected.** Merge via PR only; squash-merge.
6. **No data or model weights in git.** Raw/processed data and checkpoints are gitignored; see `backend/README.md` for where they live.

## Quick start

- Backend: see [`backend/README.md`](backend/README.md)
- Frontend: see [`frontend/README.md`](frontend/README.md)

During development the frontend runs against **mock data** (built from `docs/api/examples/`), so neither side blocks the other. Switch to the live backend by setting `VITE_API_BASE_URL`.
