import { useEffect, useRef, useState } from 'react'
import { Map as MLMap, NavigationControl } from 'maplibre-gl'
import type { StyleSpecification, IControl } from 'maplibre-gl'
import { MapboxOverlay } from '@deck.gl/mapbox'
import 'maplibre-gl/dist/maplibre-gl.css'
import { useApp } from '../store'
import { buildLayers } from '../layers'
import type { LayerContext } from '../layers'
import { MODEL_COLORS, DEFAULT_MODEL_COLOR } from '../constants'
import { buildCone, findObservedAt } from '../utils'

const STYLE: StyleSpecification = {
  version: 8,
  sources: {
    land: { type: 'geojson', data: 'geo/ne_110m_land.geojson' },
    coastline: { type: 'geojson', data: 'geo/ne_110m_coastline.geojson' },
    borders: { type: 'geojson', data: 'geo/ne_110m_admin_0_boundary_lines_land.geojson' },
    lakes: { type: 'geojson', data: 'geo/ne_110m_lakes.geojson' },
  },
  layers: [
    { id: 'bg', type: 'background', paint: { 'background-color': '#0a0e1a' } },
    { id: 'land', type: 'fill', source: 'land', paint: { 'fill-color': '#1b2438' } },
    { id: 'lakes', type: 'fill', source: 'lakes', paint: { 'fill-color': '#0e1526' } },
    { id: 'coastline', type: 'line', source: 'coastline', paint: { 'line-color': '#5a6f95', 'line-width': 0.8 } },
    { id: 'borders', type: 'line', source: 'borders', paint: { 'line-color': '#313d58', 'line-width': 0.5, 'line-dasharray': [2, 1.5] } },
  ],
}

function upsertSource(map: MLMap, id: string, source: any) {
  if (map.getSource(id)) {
    const s = map.getSource(id) as any
    if (s && s.setData && source.data) s.setData(source.data)
  } else {
    map.addSource(id, source)
  }
}

function upsertLayer(map: MLMap, id: string, layer: any, beforeId?: string) {
  if (!map.getLayer(id)) {
    if (beforeId && map.getLayer(beforeId)) map.addLayer(layer, beforeId)
    else map.addLayer(layer)
  }
}

/**
 * Cone fills + dashed forecast lines live in MapLibre (deck.gl v9 has no
 * native dash support). Order: all cone fills below all forecast lines.
 */
function syncMapLayers(map: MLMap, ctx: LayerContext) {
  if (!map.isStyleLoaded()) return // style/addSource requires the style to be ready
  const { data, storm, enabledModels, initTime } = ctx
  const fc = storm.forecasts.find((f) => f.init === initTime) ?? storm.forecasts[0]
  const initPos = fc ? findObservedAt(storm, fc.init) : null

  const coneSpecs: { modelId: string; color: string; feature: any }[] = []
  const lineSpecs: { modelId: string; color: string; feature: any }[] = []

  if (fc) {
    for (const modelId of enabledModels) {
      const m = fc.models[modelId]
      if (!m) continue
      const color = MODEL_COLORS[modelId] ?? DEFAULT_MODEL_COLOR
      const start: [number, number] = initPos
        ? [initPos.lon, initPos.lat]
        : [m.points[0][1], m.points[0][0]]

      const lineCoords: [number, number][] = [
        start,
        ...m.points.map(([la, lo]) => [lo, la] as [number, number]),
      ]
      lineSpecs.push({
        modelId,
        color,
        feature: { type: 'Feature', geometry: { type: 'LineString', coordinates: lineCoords }, properties: {} },
      })

      const lead = data.error_by_lead[modelId]
      if (lead) {
        const conePts: [number, number][] = initPos ? [[initPos.lat, initPos.lon], ...m.points] : m.points
        const radii = initPos ? [0, ...lead.p90] : lead.p90
        const ring = buildCone(conePts, radii)
        if (ring.length >= 4) {
          coneSpecs.push({
            modelId,
            color,
            feature: { type: 'Feature', geometry: { type: 'Polygon', coordinates: [ring] }, properties: {} },
          })
        }
      }
    }
  }

  // All cones first (below), then all lines (above).
  for (const s of coneSpecs) {
    const srcId = `cone-src-${s.modelId}`
    const layerId = `cone-fill-${s.modelId}`
    upsertSource(map, srcId, { type: 'geojson', data: s.feature })
    upsertLayer(map, layerId, {
      id: layerId,
      type: 'fill',
      source: srcId,
      paint: { 'fill-color': s.color, 'fill-opacity': 0.12 },
    })
  }
  for (const s of lineSpecs) {
    const srcId = `fc-src-${s.modelId}`
    const layerId = `fc-line-${s.modelId}`
    upsertSource(map, srcId, { type: 'geojson', data: s.feature })
    upsertLayer(map, layerId, {
      id: layerId,
      type: 'line',
      source: srcId,
      layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: { 'line-color': s.color, 'line-width': 2.2, 'line-dasharray': [2.4, 1.6] },
    })
  }

  // Remove stale sources/layers for models no longer enabled.
  for (const modelId of data.models.map((m) => m.id)) {
    const stillWanted = enabledModels.includes(modelId)
    if (stillWanted) continue
    for (const [srcId, layerId] of [
      [`cone-src-${modelId}`, `cone-fill-${modelId}`],
      [`fc-src-${modelId}`, `fc-line-${modelId}`],
    ]) {
      if (map.getLayer(layerId)) map.removeLayer(layerId)
      if (map.getSource(srcId)) map.removeSource(srcId)
    }
  }
}

export function MapView() {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const mapRef = useRef<MLMap | null>(null)
  const overlayRef = useRef<MapboxOverlay | null>(null)
  const [mapReady, setMapReady] = useState(false)
  const [mapError, setMapError] = useState<string | null>(null)

  const data = useApp((s) => s.data)
  const stormId = useApp((s) => s.stormId)
  const enabledModels = useApp((s) => s.enabledModels)
  const initTime = useApp((s) => s.initTime)
  const timeIndex = useApp((s) => s.timeIndex)
  const linkedModel = useApp((s) => s.linkedModel)
  const linkedLead = useApp((s) => s.linkedLead)

  useEffect(() => {
    if (!containerRef.current) return
    let map: MLMap
    try {
      map = new MLMap({
        container: containerRef.current,
        style: STYLE,
        center: [135, 18],
        zoom: 3,
        minZoom: 1.5,
        maxZoom: 10,
        attributionControl: false,
      })
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e)
      console.error('[map init]', e)
      setMapError(msg)
      return
    }
    map.addControl(new NavigationControl({ visualizePitch: true }), 'top-right')
    map.dragRotate.disable()
    map.touchZoomRotate.disableRotation()
    mapRef.current = map

    // Surface any style/source load error in the UI instead of failing silently.
    const onError = (ev: any) => {
      const err = ev?.error ?? ev
      const msg = err?.message || (typeof err === 'string' ? err : 'Lỗi tải bản đồ')
      console.error('[map error]', err)
      setMapError(msg)
    }
    map.on('error', onError)

    const overlay = new MapboxOverlay({ layers: [] })
    map.addControl(overlay as unknown as IControl)
    overlayRef.current = overlay

    // Only touch style sources/layers after the style has fully loaded.
    const onLoad = () => {
      if (mapRef.current === map) {
        setMapReady(true)
        setMapError(null) // basemap rendered -> clear any transient warnings
      }
    }
    map.on('load', onLoad)

    return () => {
      map.off('load', onLoad)
      map.off('error', onError)
      overlayRef.current = null
      mapRef.current = null
      setMapReady(false)
      map.remove()
    }
  }, [])

  const ctx: LayerContext | null = data
    ? {
        data,
        storm: data.storms.find((s) => s.id === stormId) ?? data.storms[0],
        enabledModels,
        initTime,
        timeIndex,
        linkedModel,
        linkedLead,
      }
    : null

  // MapLibre cone + forecast lines (storm / init / model changes only).
  useEffect(() => {
    const map = mapRef.current
    if (!map || !ctx || !mapReady) return
    syncMapLayers(map, ctx)
  }, [data, stormId, enabledModels, initTime, mapReady])

  // deck.gl layers (includes timeIndex for animation).
  useEffect(() => {
    const overlay = overlayRef.current
    if (!overlay || !ctx || !mapReady) return
    overlay.setProps({
      layers: buildLayers(ctx),
      getTooltip: ({ object }: any) => {
        if (!object || !object.model) return null
        const color = MODEL_COLORS[object.model] ?? DEFAULT_MODEL_COLOR
        return {
          html: `<div style="font-family:inherit">
            <div style="color:${color};font-weight:600;margin-bottom:2px">${object.model.replace(/_C_s0/g, '').replace(/_/g, ' ')}</div>
            <div>Dự báo +${object.hours}h</div>
            <div>Sai số <b>${object.error}</b> km</div>
          </div>`,
          style: {
            backgroundColor: 'rgba(17,23,38,0.95)',
            color: '#e6ebf5',
            padding: '8px 10px',
            borderRadius: '8px',
            border: '1px solid #24304a',
            fontSize: '12px',
          },
        }
      },
    })
  }, [ctx, timeIndex])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !data || !mapReady) return
    const storm = data.storms.find((s) => s.id === stormId) ?? data.storms[0]
    if (!storm || storm.observed.length === 0) return
    const lons = storm.observed.map((o) => o.lon)
    const lats = storm.observed.map((o) => o.lat)
    const bounds: [[number, number], [number, number]] = [
      [Math.min(...lons) - 2, Math.min(...lats) - 2],
      [Math.max(...lons) + 2, Math.max(...lats) + 2],
    ]
    map.fitBounds(bounds, { padding: 70, duration: 700 })
  }, [stormId, data, mapReady])

  // NOTE: inline style (not a Tailwind class) sets position. Tailwind v4 puts
  // utilities in `@layer utilities`, and MapLibre's unlayered CSS
  // `.maplibregl-map{position:relative}` overrides `.absolute` from that layer,
  // which collapsed the container to 0 height. Inline style always wins.
  return (
    <>
      <div ref={containerRef} style={{ position: 'absolute', top: 0, right: 0, bottom: 0, left: 0 }} />
      {mapError && (
        <div className="absolute inset-x-2 top-2 z-30 rounded-md border border-red-500/40 bg-red-500/15 px-3 py-2 text-xs text-red-200">
          Bản đồ gặp lỗi: {mapError}
        </div>
      )}
    </>
  )
}
