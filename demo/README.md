# Hurricane Track Demo — Track visualisation (offline)

A single-page web app (Vite + React + TypeScript) that visualises observed tracks
and forecasts from 7 config-C models for 6 test-set storms (2021–2024).

Stack: MapLibre GL JS (local Natural Earth vector basemap, no online tiles) +
deck.gl (Path/Trips/Scatterplot/Polygon) + ECharts + Tailwind CSS + Zustand + Framer Motion.

## 1. Generate data (required before opening)

From the repository root:

```bash
python scripts/export_demo_data.py
```

Creates `demo/public/data/storms.json` (~535 KB): observed track + wind/pressure
(USA_WIND/USA_PRES) + forecasts from 7 models for each init time + error by lead time.

## 2. Install and run (Node ≥ 18)

```bash
cd demo
npm install
npm run dev        # dev server (http://localhost:5173)
```

Or build a static bundle and preview it (no CDN dependency):

```bash
cd demo
npm run build
npm run preview    # http://localhost:5173 (same port as dev — run only one)
```

Everything runs offline: the data (`public/data/storms.json`) and basemap
(`public/geo/*.geojson` from Natural Earth 110m) live in the project; no CDN or online tiles.

### 2b. Running behind a reverse proxy (e.g. code-server `/proxy/<port>/`)

`vite.config.ts` already sets `host: '0.0.0.0'` (listen on all IPv4 interfaces),
`allowedHosts: true` (bypass the proxy's Host header check), and `base: './'`.

For a path proxy such as `/proxy/5173/`, **use the static build (`preview`), not `dev`**:

```bash
cd demo
npm run build
npm run preview        # listens on 0.0.0.0:5173
```

Then open `https://<server>/proxy/5173/` (the port preview is running on).
`preview.port` is set to 5173 to match the existing `/proxy/5173/` URL; if you change the
port, change it in the URL too (e.g. preview on port 4173 → `/proxy/4173/`).

Why not `npm run dev` behind this proxy: code-server's `/proxy/<port>/` route **strips**
the `/proxy/<port>` prefix before forwarding, while Vite's dev server emits **absolute**
paths (`/@vite/client`, `/src/main.tsx`) → the browser requests them at the domain root,
the proxy does not route them → 404. The static build uses **relative** paths
(`./assets/...`, `./data/...`), so it works under any sub-path.
Dev (`npm run dev`, port 5173) still works when opened directly on the machine:
`http://localhost:5173`.

## 3. Features

- Dark basemap that auto-zooms to the selected storm.
- Observed track (solid line, coloured by 1-minute wind, Saffir–Simpson scale).
- Forecasts from each model (dashed lines, distinct colours) + P90 uncertainty cone by lead time.
- Time slider + play/pause (TripsLayer with a fading trail).
- Forecast init time picker (dropdown).
- Sidebar: storm selector, model toggles, wind/pressure/category card.
- Error chart (ECharts) — click a point to link forecast ↔ observed positions on the map.
- Model comparison table (ADE/FDE/+6h/+24h/+48h), two intensity legends.

## 4. Notes

- Maximum forecast horizon is 48h (8 steps × 6h) — there is no 72h.
- Wind/pressure come from JTWC (`USA_WIND`/`USA_PRES`); best coverage in the Western North Pacific.
- A/B ablation checkpoints are not included in the default demo.
