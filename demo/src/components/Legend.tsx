import { SAFFIR_SIMPSON, TYPHOON_SCALE } from '../categories'
import type { Category } from '../categories'

function ScaleLegend({ title, items }: { title: string; items: Category[] }) {
  return (
    <div>
      <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-400">
        {title}
      </div>
      <div className="flex flex-wrap gap-1">
        {items.map((c) => (
          <span
            key={c.key}
            title={`${c.label} · ${c.minKt}–${Number.isFinite(c.maxKt) ? c.maxKt : '∞'} kt`}
            className="flex items-center gap-1.5 rounded-md px-1.5 py-1 text-[10px] font-medium text-slate-200"
            style={{ background: `${c.color}1f`, border: `1px solid ${c.color}55` }}
          >
            <span className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: c.color }} />
            {c.key}
          </span>
        ))}
      </div>
    </div>
  )
}

export function Legend() {
  return (
    <div className="absolute left-3 top-3 z-10 hidden max-w-[300px] space-y-3 rounded-xl border border-[#24304a] bg-[#111726]/85 p-3 backdrop-blur sm:block">
      <ScaleLegend title="Saffir–Simpson · 1-min wind" items={SAFFIR_SIMPSON} />
      <ScaleLegend title="Western North Pacific categories" items={TYPHOON_SCALE} />
    </div>
  )
}
