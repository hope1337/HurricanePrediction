import type { Storm } from './types'

export function tms(iso: string): number {
  return Date.parse(iso)
}

/** [lat, lon] -> deck.gl / maplibre [lng, lat]. */
export function ll(lat: number, lon: number): [number, number] {
  return [lon, lat]
}

/** Find the observed point at an exact time, else the nearest by |dt|. */
export function findObservedAt(
  storm: Storm,
  timeIso: string,
): { lat: number; lon: number; index: number } | null {
  if (storm.observed.length === 0) return null
  const target = tms(timeIso)
  let best = 0
  let bestDiff = Infinity
  for (let i = 0; i < storm.observed.length; i++) {
    const d = Math.abs(tms(storm.observed[i].time) - target)
    if (d < bestDiff) {
      bestDiff = d
      best = i
    }
  }
  const o = storm.observed[best]
  return { lat: o.lat, lon: o.lon, index: best }
}

/** Default forecast init: the one closest to peak observed intensity. */
export function defaultInitTime(storm: Storm): string {
  let peak = -1
  let peakIdx = 0
  storm.observed.forEach((o, i) => {
    if ((o.wind ?? 0) > peak) {
      peak = o.wind ?? 0
      peakIdx = i
    }
  })
  const peakMs = tms(storm.observed[peakIdx].time)
  let best = storm.forecasts[0]?.init ?? ''
  let bestDiff = Infinity
  for (const f of storm.forecasts) {
    const d = Math.abs(tms(f.init) - peakMs)
    if (d < bestDiff) {
      bestDiff = d
      best = f.init
    }
  }
  return best
}

/**
 * Build a variable-width buffer polygon around a track, for the uncertainty
 * cone. `points` is [lat, lon]; `radiiKm` is the cone radius at each point.
 * Returns a closed ring of [lng, lat] positions (deck.gl convention).
 */
export function buildCone(
  points: [number, number][],
  radiiKm: number[],
): [number, number][] {
  const n = points.length
  if (n === 0) return []
  const left: [number, number][] = []
  const right: [number, number][] = []
  for (let i = 0; i < n; i++) {
    const [lat, lon] = points[i]
    const r = Math.max(0, radiiKm[i] ?? 0)
    let tLat: number
    let tLon: number
    if (n === 1) {
      tLat = 0
      tLon = 1
    } else if (i === 0) {
      tLat = points[1][0] - points[0][0]
      tLon = points[1][1] - points[0][1]
    } else if (i === n - 1) {
      tLat = points[n - 1][0] - points[n - 2][0]
      tLon = points[n - 1][1] - points[n - 2][1]
    } else {
      tLat = points[i + 1][0] - points[i - 1][0]
      tLon = points[i + 1][1] - points[i - 1][1]
    }
    const len = Math.hypot(tLat, tLon) || 1
    tLat /= len
    tLon /= len
    const px = -tLon
    const py = tLat
    const cosLat = Math.cos((lat * Math.PI) / 180)
    const dLat = (r * py) / 111.32
    const dLon = (r * px) / (111.32 * Math.max(cosLat, 0.2))
    left.push([lat + dLat, lon + dLon])
    right.push([lat - dLat, lon - dLon])
  }
  const ring: [number, number][] = [
    ...left,
    ...right.slice().reverse(),
    left[0],
  ]
  return ring.map(([la, lo]) => ll(la, lo))
}

export function fmtTime(iso: string): string {
  const d = new Date(iso)
  return d.toLocaleString('vi-VN', {
    day: '2-digit',
    month: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
    timeZone: 'UTC',
  })
}
