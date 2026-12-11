import { PathLayer, ScatterplotLayer } from '@deck.gl/layers'
import { TripsLayer } from '@deck.gl/geo-layers'
import type { StormsData, Storm } from './types'
import { MODEL_COLORS, DEFAULT_MODEL_COLOR } from './constants'
import { saffirColor, rgba, hexToRgb } from './categories'
import { ll, tms, findObservedAt } from './utils'

const TRAIL_MS = 24 * 3600 * 1000

export interface LayerContext {
  data: StormsData
  storm: Storm
  enabledModels: string[]
  initTime: string
  timeIndex: number
  linkedModel: string | null
  linkedLead: number | null
}

export function buildLayers(ctx: LayerContext) {
  const { data, storm, enabledModels, initTime, timeIndex, linkedModel, linkedLead } = ctx
  const layers: any[] = []
  const observed = storm.observed
  if (observed.length === 0) return layers

  const obsPath: [number, number][] = observed.map((o) => ll(o.lat, o.lon))
  const obsTimes = observed.map((o) => tms(o.time))
  const obsColors = new Uint8ClampedArray(observed.length * 4)
  observed.forEach((o, i) => {
    const [r, g, b] = hexToRgb(saffirColor(o.wind))
    obsColors[i * 4] = r
    obsColors[i * 4 + 1] = g
    obsColors[i * 4 + 2] = b
    obsColors[i * 4 + 3] = 150
  })

  const fc = storm.forecasts.find((f) => f.init === initTime) ?? storm.forecasts[0]
  const initPos = fc ? findObservedAt(storm, fc.init) : null
  const start: [number, number] = initPos ? ll(initPos.lat, initPos.lon) : obsPath[0]

  // 1. Observed full track, per-vertex colour by wind (dimmed).
  layers.push(
    new PathLayer({
      id: 'observed-track',
      data: [{ path: obsPath }],
      getPath: (d: any) => d.path,
      getColor: () => obsColors as any,
      getWidth: 3,
      widthUnits: 'pixels',
      jointRounded: true,
      capRounded: true,
      opacity: 0.6,
      pickable: false,
    }),
  )

  // 2. Forecast points (pickable for tooltips).
  if (fc) {
    for (const modelId of enabledModels) {
      const m = fc.models[modelId]
      if (!m) continue
      const color = MODEL_COLORS[modelId] ?? DEFAULT_MODEL_COLOR
      const fpts = m.points.map(([la, lo], i) => ({
        position: ll(la, lo),
        model: modelId,
        lead: i,
        hours: data.meta.horizons_hours[i],
        error: m.errors[i],
      }))
      layers.push(
        new ScatterplotLayer({
          id: `forecast-points-${modelId}`,
          data: fpts,
          getPosition: (d: any) => d.position,
          getFillColor: rgba(color, 235),
          getRadius: 3.5,
          radiusUnits: 'pixels',
          pickable: true,
          autoHighlight: true,
          highlightColor: [255, 255, 255, 180],
        }),
      )
    }
  }

  // 3. Forecast origin marker.
  layers.push(
    new ScatterplotLayer({
      id: 'init-marker',
      data: [{ position: start }],
      getPosition: (d: any) => d.position,
      getFillColor: [255, 255, 255, 235],
      getLineColor: [10, 14, 26, 230],
      lineWidthMinPixels: 1,
      stroked: true,
      getRadius: 5,
      radiusUnits: 'pixels',
      pickable: false,
    }),
  )

  // 4. Connector between forecast and observed (linked lead time).
  if (fc && linkedModel != null && linkedLead != null && fc.models[linkedModel]) {
    const [fla, flo] = fc.models[linkedModel].points[linkedLead]
    const [tla, tlo] = fc.targets.points[linkedLead]
    layers.push(
      new PathLayer({
        id: 'connector',
        data: [{ path: [ll(tla, tlo), ll(fla, flo)] }],
        getPath: (d: any) => d.path,
        getColor: [255, 255, 255, 215],
        getWidth: 2,
        widthUnits: 'pixels',
        pickable: false,
      }),
    )
    layers.push(
      new ScatterplotLayer({
        id: 'connector-ends',
        data: [
          { position: ll(fla, flo), color: MODEL_COLORS[linkedModel] ?? DEFAULT_MODEL_COLOR },
          { position: ll(tla, tlo), color: '#ffffff' },
        ],
        getPosition: (d: any) => d.position,
        getFillColor: (d: any) => rgba(d.color, 245),
        getRadius: 6,
        radiusUnits: 'pixels',
        stroked: true,
        getLineColor: [10, 14, 26, 220],
        lineWidthMinPixels: 1,
        pickable: false,
      }),
    )
  }

  // 5. Animated trail + head.
  const ti = Math.min(timeIndex, observed.length - 1)
  const headColor = saffirColor(observed[ti].wind)
  const currentMs = obsTimes[ti]
  layers.push(
    new TripsLayer({
      id: 'storm-trail',
      data: [{ path: obsPath, timestamps: obsTimes }],
      getPath: (d: any) => d.path,
      getTimestamps: (d: any) => d.timestamps,
      getColor: rgba(headColor, 215),
      currentTime: currentMs,
      trailLength: TRAIL_MS,
      getWidth: 4,
      widthUnits: 'pixels',
      capRounded: true,
      jointRounded: true,
      pickable: false,
    }),
  )
  layers.push(
    new ScatterplotLayer({
      id: 'storm-head',
      data: [{ position: obsPath[ti], color: headColor }],
      getPosition: (d: any) => d.position,
      getFillColor: (d: any) => rgba(d.color, 245),
      getLineColor: [255, 255, 255, 235],
      lineWidthMinPixels: 1,
      stroked: true,
      getRadius: 7,
      radiusUnits: 'pixels',
      pickable: false,
    }),
  )

  return layers
}
