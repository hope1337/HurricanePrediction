import { useApp } from '../store'
import { MODEL_COLORS, DEFAULT_MODEL_COLOR } from '../constants'

const COLS = [
  { key: 'ade', label: 'ADE' },
  { key: 'fde', label: 'FDE' },
  { key: 'mte_6h', label: '+6h' },
  { key: 'mte_24h', label: '+24h' },
  { key: 'mte_48h', label: '+48h' },
] as const

type ColKey = (typeof COLS)[number]['key']

export function ModelTable() {
  const data = useApp((s) => s.data)
  if (!data) return null
  const rows = [...data.model_table].sort((a, b) => a.ade - b.ade)
  const best = (k: ColKey) => Math.min(...rows.map((r) => r[k] as number))

  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-xs">
        <thead>
          <tr className="text-left text-[11px] uppercase tracking-wide text-slate-500">
            <th className="py-1 pr-1 font-medium">Model</th>
            {COLS.map((c) => (
              <th key={c.key} className="px-1 text-right font-medium">
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id} className="border-t border-[#1c2538]">
              <td className="py-1.5 pr-1">
                <span
                  className="mr-1.5 inline-block h-2 w-2 rounded-full"
                  style={{ background: MODEL_COLORS[r.id] ?? DEFAULT_MODEL_COLOR }}
                />
                <span className="text-slate-200">{r.label}</span>
              </td>
              {COLS.map((c) => {
                const v = r[c.key] as number
                const isBest = v === best(c.key)
                return (
                  <td
                    key={c.key}
                    className={`px-1 text-right tabular-nums ${
                      isBest ? 'font-semibold text-emerald-300' : 'text-slate-300'
                    }`}
                  >
                    {v}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-1.5 text-[11px] leading-snug text-slate-500">
        Sai số trung bình (km) trên toàn tập test 2021–2024. Giá trị xanh = tốt nhất.
      </p>
    </div>
  )
}
