export interface ModelMeta {
  id: string
  architecture: string
  strategy: string
  label: string
}

export interface ObservedPoint {
  time: string // ISO 8601 UTC
  lat: number
  lon: number // -180..180
  wind: number | null // knots (USA_WIND)
  pressure: number | null // mb (USA_PRES)
}

export interface ForecastModel {
  points: [number, number][] // [lat, lon] x 8 (t+6h..t+48h)
  errors: number[] // haversine km x 8
}

export interface Forecast {
  init: string // ISO 8601 UTC
  k: number
  targets: {
    time: string[]
    points: [number, number][] // observed future [lat, lon] x 8
  }
  models: Record<string, ForecastModel>
}

export interface Storm {
  id: string
  name: string
  season: number
  observed: ObservedPoint[]
  forecasts: Forecast[]
}

export interface LeadError {
  mean: number[]
  median: number[]
  p90: number[]
}

export interface ModelRow {
  id: string
  architecture: string
  strategy: string
  label: string
  ade: number
  fde: number
  mte_6h: number
  mte_24h: number
  mte_48h: number
}

export interface StormsData {
  meta: {
    interval_hours: number
    forecast_steps: number
    horizons_hours: number[]
    wind_source: string
    pressure_source: string
    split: string
    [k: string]: unknown
  }
  models: ModelMeta[]
  storms: Storm[]
  error_by_lead: Record<string, LeadError>
  model_table: ModelRow[]
}
