# Frontend Implementation Plan (Web Dashboard)

**Owner:** frontend teammate · **Branch prefix:** `fe/` · **Reference:** [PRD](../docs/PRD.md) §5.2, [API contract](../docs/api/API_CONTRACT.md), [example responses](../docs/api/examples/)

The frontend is built **mock-first**: every screen is finished against `docs/api/examples/*.json` before the backend endpoint exists, then switched to live data at the 🔗 integration points (PRD §10). Each step has a **deliverable** and a **done-when** check.

---

## Phase 0: Setup & contract (Week 1)

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 0.1 | Scaffold Vite + React + TS in `frontend/`; add ESLint + Prettier | Running app | `npm run dev` shows a page; `npm run lint` is clean |
| 0.2 | 🔗 Walk through `docs/api/examples/` with the backend owner; freeze **contract v0.1** | Shared understanding | Both approve |
| 0.3 | `src/api/types.ts`: TypeScript types for every response in the contract | Typed models | Each example JSON type-checks when imported |
| 0.4 | `src/api/client.ts`: fetch wrapper using `VITE_API_BASE_URL`, standard error shape `{error:{code,message}}` | API client | Throws typed errors |
| 0.5 | MSW handlers that serve `../docs/api/examples/*.json` for each endpoint when `VITE_USE_MOCKS=true` | Mock layer | App runs with the backend off. Import the JSON with a path alias (e.g. `@contract` → `../docs/api/examples`), and add `server.fs.allow: ['..']` in `vite.config.ts` so Vite can read outside `frontend/` |
| 0.6 | TanStack Query hooks: `useMeta`, `useWells`, `useWellTimeseries`, `useGrid`, `useMascons`, `useMetrics`, `useBenchmarks`, `useForecast`, `useDroughtAlerts`, `useRunLosses` | Hooks | Each hook renders mock data in a scratch page |

## Phase 1: App shell (Weeks 2–3) · PRD F1

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 1.1 | Routing: `/` (story), `/map`, `/wells/:id`, `/compare`, `/diagnostics`, `/forecast`, `/benchmarks`, `/runs` | Router | All routes reachable from the nav |
| 1.2 | Layout: header, side nav, content area; responsive down to tablet | Shell | Works at 1280 px and 768 px |
| 1.3 | Global state store: `region`, `date` (YYYY-MM), `model`, `variable`, initialised from `/meta` | Store | Selectors in the header update the store; URL query params stay in sync (shareable links) |
| 1.4 | Shared components: `Loading`, `ErrorState`, `EmptyState`, `UnitsBadge`, `ModelBadge` | Components | Used on every page |
| 1.5 | Light/dark theme; **colour-blind-safe palettes**: sequential for magnitudes (pumping, S_y, error), diverging centred on 0 for anomalies (head, GWS, GGDI) | Theme + palette util | Palette picked from `meta.variables[].palette` |

## Phase 2: Map explorer (Weeks 2–5) · PRD F2

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 2.1 | MapLibre base map, fitted to `meta.region.bbox` | Map | Loads centred on the basin |
| 2.2 | Grid layer: turn the `/grid` JSON (bbox, nx, ny, row-major north→south values) into an image or canvas source, or a GeoJSON cell layer; `null` = transparent | `GridLayer` | Mock 3×3 grid draws in the right place (check corner orientation) |
| 2.3 | Legend with units and colour scale; symmetric limits for diverging variables | `Legend` | Matches the grid colours |
| 2.4 | Variable switcher (head anomaly, GWS anomaly, pumping, S_y, GGDI, mass-balance error) | Switcher | Layer and legend update |
| 2.5 | Time slider over `meta.time_range` with play/pause; prefetch adjacent months | `TimeSlider` | Smooth scrubbing on mocks |
| 2.6 | Well markers from `/wells`, styled by `split` (train/val/test); click → `/wells/:id` | Well layer | Popups show name, aquifer type, record length |
| 2.7 | GRACE mascon overlay from `/mascons`: outline + tooltip with obs, pred and σ | Mascon layer | Toggleable; makes the ~300 km footprint visible |
| 2.8 | Hover readout: value + units at the cursor | Tooltip | Correct cell value |

## Phase 3: Well detail & model comparison (Weeks 4–5) · PRD F3, F4

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 3.1 | Well page: observed points plus one predicted line per model, with a shaded 90% band when `uncertainty` is not null | `TimeseriesChart` | Handles `uncertainty: null` (LSTM) without a band |
| 3.2 | Model multi-select on the well page | Selector | Adds/removes series |
| 3.3 | Per-well metrics card (NSE, KGE, RMSE) from the response's `metrics` | Card | Values shown with units |
| 3.4 | Compare page: table from `/metrics` with sortable columns and best-in-column highlight; `null` shown as "–" | `MetricsTable` | Sorting works; nulls handled |
| 3.5 | Compare charts: grouped bars for NSE/KGE; skill vs persistence by lead time (line chart, 0 reference line) | Charts | Negative skill clearly visible below 0 |

## Phase 4: Benchmarks page (Week 6) · PRD F7 · 🔗 first live integration

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 4.1 | Card per replication (R0–R6): name, metric, published value, our value, pass criterion, status chip (pending/pass/fail) | `BenchmarkCard` | Renders the mock with `null`s as "pending" |
| 4.2 | 🔗 Set `VITE_USE_MOCKS=false`; check `/meta` + `/benchmarks` against the live backend | Live integration | Real R0/R1/R4 values show up |
| 4.3 | Note any contract mismatch → open a `contract/*` PR or an issue, **never** patch around it silently | — | Zero unexplained mismatches |

## Phase 5: Mass-balance diagnostics (Weeks 7–8) · PRD F5

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 5.1 | Diagnostics page: `mass_balance_error` grid map (reuses `GridLayer`) | Map | Works per model |
| 5.2 | Side-by-side model comparison of e_loc / e_glob (bars from `/metrics`), PINN variants vs baselines | Chart | Shows the G2 result clearly |
| 5.3 | Explainer panel: what local and global mass-balance error mean (2–3 sentences + formula) | Content | Reviewed by the backend owner |

## Phase 6: Live maps & polish (Weeks 9–11) · 🔗 live maps & wells

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 6.1 | 🔗 Switch map, wells, mascons and metrics to live endpoints | Live data | All P0 screens on real results |
| 6.2 | Performance: memoise grid-to-image conversion, cache by (variable, date, model), lazy-load Plotly | Optimisations | Layer switch < 1 s (PRD §7) |
| 6.3 | Empty/error states for months with no data and for unavailable models | — | No blank screens |
| 6.4 | Accessibility pass: keyboard navigation for selectors + slider, focus rings, alt text, WCAG AA contrast | — | Lighthouse accessibility ≥ 90 |

## Phase 7: Forecast & drought alerts (Weeks 12–13) · PRD F6 · 🔗 live forecasts

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 7.1 | Forecast page: issue-date picker, lead selector (1/2/3 months), forecast map | Page | Uses `/forecast` mock |
| 7.2 | Toggle between forecast value, uncertainty width (`upper − lower`) and **exceedance probability** (sequential 0–1 scale) | Toggle | Handles `null` arrays before backend B11 exists |
| 7.3 | Drought alerts list from `/drought/alerts`: ranked by lead-1 probability, level chip, mini sparkline across leads | `AlertList` | Click → zooms the map to the region |
| 7.4 | 🔗 Switch to live `/forecast` + `/drought/alerts` | Live | Real forecasts shown |

## Phase 8: Story page, training runs, demo (Weeks 14–15) · PRD F8, F9, F10

| Step | Task | Done when |
|---|---|---|
| 8.1 | Story / landing page: problem → data → physics → results, with one interactive figure per section and links into the app | Explains the project in < 2 min |
| 8.2 | Guided tour (3–5 steps) for the demo | Can be run start to finish in < 3 min |
| 8.3 | (P2) Training-runs page: per-term loss curves (log y-axis) and loss-weight curves from `/runs/{id}/losses` | Renders the mock |
| 8.4 | (P2) Export: chart → PNG, table/time series → CSV | Files download correctly |
| 8.5 | Production build (`npm run build`), static deploy if decided (PRD open question 3) | Build served and tested against the API |
| 8.6 | Playwright smoke test: load map → change variable → open a well → open compare | Green |

---

## Working agreements

- One branch per step or small group of steps (`fe/grid-layer`, `fe/metrics-table`). PR into `main`, squash-merge.
- Never edit `backend/` or `docs/`. Need a new field or endpoint? Open an issue or a `contract/*` PR, and keep building against the mock you proposed.
- Keep the app working with `VITE_USE_MOCKS=true` at all times, so a demo never depends on the backend being up.
