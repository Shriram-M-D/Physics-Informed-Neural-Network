# backend/: Data, Models, Training, Evaluation & API

**Owner:** Shriram. Only the backend owner edits this folder; the frontend consumes it through `docs/api/API_CONTRACT.md`.

## Layout

```
backend/
├── src/aquifer_pinn/
│   ├── data/          # downloaders + preprocessing (GRACE, ERA5-Land, soil moisture, wells, boundaries)
│   ├── physics/       # PDE residuals (Burgers, Richards, Boussinesq), GRACE observation operator, mass-balance metrics
│   ├── models/        # MLP / Fourier features / PirateNet / SPINN backbones, inverse heads (pumping, S_y), baselines
│   ├── training/      # loss assembly, loss balancing, samplers (LHS, RAR-D), optimisers, run tracking
│   ├── evaluation/    # NSE, KGE, RMSE, skill scores, e_loc/e_glob, CRPS, GGDI, event scores
│   └── api/           # FastAPI app serving precomputed results per docs/api/API_CONTRACT.md
├── configs/           # one YAML per experiment (versioned; every reported number maps to a config + run id)
├── scripts/           # CLI entry points: download, preprocess, train, evaluate, export
├── notebooks/         # exploration only — nothing the pipeline depends on
├── tests/             # pytest: physics residuals, operators, metrics, API contract conformance
├── pyproject.toml
└── .env.example
```

## Setup

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # add Earthdata + CDS credentials
```

Install the PyTorch build that matches your GPU/CUDA from pytorch.org before running `pip install -e .`, if you need GPU support.

## Run the API (once implemented)

```bash
uvicorn aquifer_pinn.api.main:app --reload --port 8000
```

## Data & artefacts

Raw data, processed data, results and checkpoints live in `backend/data/`, `backend/results/` and `backend/runs/`, all **gitignored**. Share large files through a Drive/OneDrive folder, and record download steps in `scripts/` so anyone can regenerate them.

See [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) for the step-by-step plan.
