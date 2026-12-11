import type { ReactNode } from 'react'
import { useApp, selectStorm } from '../store'
import { ErrorChart } from './ErrorChart'
import { ModelTable } from './ModelTable'
import { MODEL_COLORS, DEFAULT_MODEL_COLOR } from '../constants'
import { categoryFor, SAFFIR_SIMPSON, TYPHOON_SCALE } from '../categories'
import { fmtTime, tms } from '../utils'
import type { Storm } from '../types'

function Section({
  title,
  action,
  children,
}: {
  title: string
  action?: ReactNode
  children: ReactNode
}) {
  return (
    <section className="border-b border-[#1c2538] px-4 py-4">
      <div className="mb-2.5 flex items-center justify-between">
        <h2 className="text-xs font-semibold uppercase tracking-wide text-slate-400">{title}</h2>
        {action}
      </div>
      {children}
    </section>
  )
}

function InfoCard({ storm, timeIndex, initTime }: { storm: Storm; timeIndex: number; initTime: string }) {
  const o = storm.observed[Math.min(timeIndex, storm.observed.length - 1)]
  if (!o) return null
  const windKmh = o.wind != null ? Math.round(o.wind * 1.852) : null
  const saffir = categoryFor(o.wind, SAFFIR_SIMPSON)
  const typhoon = categoryFor(o.wind, TYPHOON_SCALE)
  const initMs = tms(initTime)
  const curMs = tms(o.time)
  const outOfHorizon = curMs < initMs || curMs > initMs + 48 * 3600 * 1000
  return (
    <div className="rounded-lg border border-[#24304a] bg-[#111726] p-3">
      <div className="flex items-baseline justify-between">
        <span className="text-xs text-slate-400">{fmtTime(o.time)} UTC</span>
        <span className="text-[11px] tabular-nums text-slate-500">
          {o.lat.toFixed(1)}°N, {o.lon.toFixed(1)}°E
        </span>
      </div>
      {outOfHorizon && (
        <div className="mt-1.5 rounded bg-amber-500/10 px-2 py-1 text-[11px] text-amber-300">
          Ngoài phạm vi dự báo 48h
        </div>
      )}
      <div className="mt-2 flex items-end gap-4">
        <div>
          {o.wind != null ? (
            <>
              <div
                className="text-3xl font-bold tabular-nums leading-none"
                style={{ color: saffir?.color ?? '#94a3b8' }}
              >
                {o.wind}
                <span className="ml-1 text-sm font-medium text-slate-400">kt</span>
              </div>
              <div className="mt-0.5 text-xs text-slate-500">{windKmh} km/h</div>
            </>
          ) : (
            <div className="text-sm text-slate-500">Gió: Không có dữ liệu</div>
          )}
        </div>
        <div className="pb-0.5">
          {o.pressure != null ? (
            <>
              <div className="text-sm font-semibold text-slate-200">{o.pressure} mb</div>
              <div className="text-xs text-slate-500">Áp suất</div>
            </>
          ) : (
            <div className="text-xs text-slate-500">Áp suất: Không có dữ liệu</div>
          )}
        </div>
      </div>
      <div className="mt-2 flex flex-wrap gap-1.5">
        {saffir && (
          <span
            className="rounded px-1.5 py-0.5 text-[10px] font-medium"
            style={{ background: `${saffir.color}22`, color: saffir.color, border: `1px solid ${saffir.color}55` }}
          >
            {saffir.label}
          </span>
        )}
        {typhoon && (
          <span
            className="rounded px-1.5 py-0.5 text-[10px] font-medium text-slate-300"
            style={{ background: `${typhoon.color}22`, border: `1px solid ${typhoon.color}55` }}
          >
            {typhoon.key}
          </span>
        )}
      </div>
    </div>
  )
}

export function Sidebar() {
  const data = useApp((s) => s.data)
  const storm = useApp(selectStorm)
  const stormId = useApp((s) => s.stormId)
  const setStormId = useApp((s) => s.setStormId)
  const enabledModels = useApp((s) => s.enabledModels)
  const toggleModel = useApp((s) => s.toggleModel)
  const setAllModels = useApp((s) => s.setAllModels)
  const timeIndex = useApp((s) => s.timeIndex)
  const initTime = useApp((s) => s.initTime)

  if (!data || !storm) return null

  return (
    <div className="pb-6">
      <Section title="Cơn bão">
        <select
          value={stormId}
          onChange={(e) => setStormId(e.target.value)}
          className="w-full rounded-md border border-[#24304a] bg-[#111726] px-2 py-2 text-sm text-slate-100 outline-none focus:border-sky-500"
        >
          {data.storms.map((s) => (
            <option key={s.id} value={s.id}>
              {s.name} — {s.season}
            </option>
          ))}
        </select>
      </Section>

      <Section title="Tại thời điểm hiện tại">
        <InfoCard storm={storm} timeIndex={timeIndex} initTime={initTime} />
      </Section>

      <Section
        title="Model dự báo"
        action={
          <div className="flex gap-1">
            <button
              onClick={() => setAllModels(true)}
              className="rounded px-1.5 py-0.5 text-[10px] text-slate-400 hover:bg-[#161e31] hover:text-slate-200"
            >
              Bật hết
            </button>
            <button
              onClick={() => setAllModels(false)}
              className="rounded px-1.5 py-0.5 text-[10px] text-slate-400 hover:bg-[#161e31] hover:text-slate-200"
            >
              Tắt hết
            </button>
          </div>
        }
      >
        <div className="space-y-0.5">
          {data.models.map((m) => {
            const on = enabledModels.includes(m.id)
            return (
              <label
                key={m.id}
                className="flex cursor-pointer items-center gap-2 rounded-md px-2 py-1.5 hover:bg-[#161e31]"
              >
                <input
                  type="checkbox"
                  checked={on}
                  onChange={() => toggleModel(m.id)}
                  className="accent-sky-400"
                />
                <span
                  className="h-2.5 w-2.5 shrink-0 rounded-full"
                  style={{ background: MODEL_COLORS[m.id] ?? DEFAULT_MODEL_COLOR }}
                />
                <span className={`text-xs ${on ? 'text-slate-200' : 'text-slate-500'}`}>{m.label}</span>
              </label>
            )
          })}
        </div>
      </Section>

      <Section title="Sai số vị trí theo lead time">
        <p className="mb-2 text-[11px] leading-snug text-slate-500">
          Click một điểm để nối vị trí dự báo ↔ thực tế trên bản đồ.
        </p>
        <ErrorChart />
      </Section>

      <Section title="So sánh model">
        <ModelTable />
      </Section>
    </div>
  )
}
