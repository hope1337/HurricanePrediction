export interface Category {
  key: string
  label: string
  minKt: number // inclusive
  maxKt: number // exclusive (Infinity = top band)
  color: string
}

// Saffir–Simpson hurricane wind scale (1-minute sustained, knots).
export const SAFFIR_SIMPSON: Category[] = [
  { key: 'TD', label: 'Tropical Depression', minKt: 0, maxKt: 34, color: '#8b98a8' },
  { key: 'TS', label: 'Tropical Storm', minKt: 34, maxKt: 64, color: '#22d3ee' },
  { key: 'C1', label: 'Category 1', minKt: 64, maxKt: 83, color: '#4ade80' },
  { key: 'C2', label: 'Category 2', minKt: 83, maxKt: 96, color: '#facc15' },
  { key: 'C3', label: 'Category 3', minKt: 96, maxKt: 113, color: '#fb923c' },
  { key: 'C4', label: 'Category 4', minKt: 113, maxKt: 137, color: '#f87171' },
  { key: 'C5', label: 'Category 5', minKt: 137, maxKt: Infinity, color: '#e879f9' },
]

// Western-Pacific typhoon scale (TD / TS / STS / TY / Super TY).
export const TYPHOON_SCALE: Category[] = [
  { key: 'TD', label: 'TD — Tropical Depression', minKt: 0, maxKt: 34, color: '#8b98a8' },
  { key: 'TS', label: 'TS — Tropical Storm', minKt: 34, maxKt: 48, color: '#22d3ee' },
  { key: 'STS', label: 'STS — Severe Tropical Storm', minKt: 48, maxKt: 64, color: '#34d399' },
  { key: 'TY', label: 'TY — Typhoon', minKt: 64, maxKt: 130, color: '#fbbf24' },
  { key: 'STY', label: 'Super TY — Super Typhoon', minKt: 130, maxKt: Infinity, color: '#e879f9' },
]

export function categoryFor(
  wind: number | null,
  scale: Category[],
): Category | null {
  if (wind == null || Number.isNaN(wind)) return null
  return scale.find((c) => wind >= c.minKt && wind < c.maxKt) ?? null
}

export function saffirColor(wind: number | null): string {
  return categoryFor(wind, SAFFIR_SIMPSON)?.color ?? '#64748b'
}

/** Hex colour -> [r, g, b] (0..255). */
export function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace('#', '')
  return [
    parseInt(h.slice(0, 2), 16),
    parseInt(h.slice(2, 4), 16),
    parseInt(h.slice(4, 6), 16),
  ]
}

/** Hex -> [r, g, b, alpha] with alpha 0..255. */
export function rgba(hex: string, alpha = 255): [number, number, number, number] {
  const [r, g, b] = hexToRgb(hex)
  return [r, g, b, alpha]
}
