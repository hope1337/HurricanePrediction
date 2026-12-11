# Hurricane Track Visualization Demo — Implementation Plan

> **For agentic workers:** implement task-by-task (native execution). Steps use checkbox (`- [ ]`) syntax.

**Goal:** An offline, single-page React app that visualises observed + forecast hurricane tracks for 6 test storms, comparing 7 config-C models.

**Architecture:** Python `export_demo_data.py` runs inference with 7 checkpoints and writes `demo/data/storms.json`. A Vite + React + TypeScript app (`demo/`) renders it with MapLibre GL JS + deck.gl layers, ECharts error charts, Tailwind, Zustand state, and Framer Motion.

**Tech Stack:** Python (torch, numpy, h5py), Vite, React 18, TypeScript, MapLibre GL JS, deck.gl, ECharts, Tailwind CSS, Zustand, Framer Motion.

**Spec:** the approved design (chat) — see also `README.md`, `docs/models.md`.

## Global Constraints

- 100% offline: no CDN, no online tiles. Natural Earth GeoJSON (coastlines, land, borders) bundled in `demo/public/geo/`. Build → `npm run build`, serve → `npm run preview`.
- Labels in Vietnamese; dark theme; responsive.
- 7 models (config C): rnn/gru/lstm × direct/recursive + transformer_direct_C. Ablation A/B checkpoints excluded.
- Cone radius = P90 error by lead time, per model, over the full test split.
- Intensity = USA_WIND (knots) / USA_PRES (mb); two legends (Saffir–Simpson + typhoon TD/TS/STS/TY/Super TY).
- Comparison table = 6h / 24h / 48h (no 72h — max horizon is 48h).
- Forecast horizon: 8 steps × 6h (6h…48h); input 5 steps × 4 features.

## Review Focus

- Lon convention 0–360 → −180…180 for MapLibre (all 6 storms stay within 100–180°E, no antimeridian crossing, but convert defensively).
- Missing wind/pressure → `null`, frontend must render grey and skip category without crashing.
- Recursive vs direct decode paths produce identical shapes `[N,8,2]` (already verified via `predict_split`).
- JSON size: all init times for a long storm (~139 windows) × 7 models ≈ a few MB total — acceptable locally.
- No network at view time: the app must fail gracefully (no tile fetches; everything local).

---

## Task 1: Export demo data

**Files:**
- Create: `scripts/export_demo_data.py`
- Create (generated): `demo/data/storms.json`

**Interfaces:**
- Produces: `demo/data/storms.json` with schema `{meta, models[], storms[], error_by_lead, model_table}`.

- [ ] **Step 1:** Write `export_demo_data.py` (uses `predict_split` + h5py raw read; 6 storms; errors via `pairwise_errors_km`; P90/median per lead time).
- [ ] **Step 2:** Run `python scripts/export_demo_data.py`, confirm `demo/data/storms.json` written and valid (no NaN in forecast points; each storm has ≥1 forecast; `model_table` ADE≈245–250 km).
- [ ] **Step 3:** Commit.

## Task 2: Scaffold Vite + React + TS app

**Files:**
- Create: `demo/` — `package.json`, `vite.config.ts`, `tsconfig.json`, `index.html`, `src/main.tsx`, `src/App.tsx`, Tailwind + PostCSS config.

- [ ] **Step 1:** Scaffold `demo/` and install deps (maplibre-gl, deck.gl, echarts, echarts-for-react, zustand, framer-motion, tailwindcss).
- [ ] **Step 2:** Download Natural Earth GeoJSON into `demo/public/geo/` (ne_110m land, coastline, admin_0 boundary lines, lakes) and preprocess to a compact `.json`/`.geojson`.
- [ ] **Step 3:** `npm run build` succeeds.

## Task 3: Data types + Zustand store

**Files:** `src/types.ts`, `src/store.ts`, `src/data.ts` (fetch + category helpers).

- [ ] **Step 1:** Define `StormsData`, `Storm`, `Forecast`, `ModelInfo`, `ObservedPoint`, `Category` types matching `storms.json`.
- [ ] **Step 2:** Zustand store: selected storm, enabled models (Set), init time, current time (idx), playing, hovered lead time.
- [ ] **Step 3:** Wind→category/colour helpers (Saffir–Simpson + typhoon scale). Build passes.

## Task 4: Base map (offline)

**Files:** `src/components/BaseMap.tsx`, `src/components/MapView.tsx`.

- [ ] **Step 1:** MapLibre with Natural Earth GeoJSON sources (land fill, coastline lines, borders), dark theme, no external tiles.
- [ ] **Step 2:** Fit bounds to the selected storm's observed track; auto-zoom.

## Task 5: Track + forecast + cone layers (deck.gl)

**Files:** `src/components/layers.ts`, `src/components/MapView.tsx`.

- [ ] **Step 1:** Observed track as PathLayer coloured by wind (Saffir–Simpson), solid; forecast tracks per model as dashed PathLayer (one colour per model); ScatterplotLayer for storm/forecast points; cone as PolygonLayer (P90 buffer around forecast).
- [ ] **Step 2:** Model on/off legend toggles (Zustand) re-render layers.

## Task 6: Time slider + play/pause + TripsLayer

**Files:** `src/components/TimeControls.tsx`, `src/components/MapView.tsx`.

- [ ] **Step 1:** Slider + play/pause (Framer Motion for smoothness); current-time marker moves along observed track (TripsLayer with fading trail).
- [ ] **Step 2:** Info card (wind, pressure, category) at current time; dropdown of init times.

## Task 7: Sidebar + ECharts error chart + comparison table

**Files:** `src/components/Sidebar.tsx`, `src/components/ErrorChart.tsx`, `src/components/ModelTable.tsx`, `src/components/Legend.tsx`.

- [ ] **Step 1:** Sidebar: storm select, model toggles, info card, two legends (Saffir–Simpson + typhoon categories).
- [ ] **Step 2:** ECharts error-vs-lead-time per model; hover/click a point → map draws the forecast→observed connector line.
- [ ] **Step 3:** Model comparison table (ADE, FDE, MTE 6h/24h/48h).

## Task 8: Polish + verify

- [ ] **Step 1:** `npm run build` clean; `npm run preview`; check browser console for errors; fix.
- [ ] **Step 2:** `README` section for running export + demo. Commit.

## Self-review notes

- Task 4–7 all consume the store/types from Task 3; layer helper signatures named in Task 5 are reused by Task 6.
- "hover/click → connect forecast to actual" (Task 7) uses `targets` points from `storms.json` plus the selected model's forecast point at the same lead time.
