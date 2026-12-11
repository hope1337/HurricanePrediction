import { useEffect } from 'react'
import { useApp, selectStorm } from '../store'
import { fmtTime, tms } from '../utils'

export function TimeControls() {
  const storm = useApp(selectStorm)
  const timeIndex = useApp((s) => s.timeIndex)
  const setTimeIndex = useApp((s) => s.setTimeIndex)
  const playing = useApp((s) => s.playing)
  const setPlaying = useApp((s) => s.setPlaying)
  const initTime = useApp((s) => s.initTime)
  const setInitTime = useApp((s) => s.setInitTime)

  useEffect(() => {
    if (!playing) return
    const id = setInterval(() => {
      const s = useApp.getState()
      const st = s.data?.storms.find((x) => x.id === s.stormId)
      const len = st?.observed.length ?? 0
      if (len <= 1) {
        s.setPlaying(false)
        return
      }
      const next = s.timeIndex + 1
      if (next >= len - 1) {
        s.setTimeIndex(len - 1)
        s.setPlaying(false)
      } else {
        s.setTimeIndex(next)
      }
    }, 120)
    return () => clearInterval(id)
  }, [playing])

  if (!storm) return null
  const n = storm.observed.length
  const current = storm.observed[Math.min(timeIndex, n - 1)]
  const initMs = initTime ? tms(initTime) : 0
  const curMs = current ? tms(current.time) : initMs
  const outOfHorizon = !!current && initTime !== '' && (curMs < initMs || curMs > initMs + 48 * 3600 * 1000)

  return (
    <div className="absolute inset-x-0 bottom-0 z-10 p-3">
      <div className="mx-auto max-w-3xl rounded-xl border border-[#24304a] bg-[#111726]/90 p-3 shadow-xl backdrop-blur">
        <div className="flex items-center gap-3">
          <button
            onClick={() => setPlaying(!playing)}
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-sky-500 text-base text-white transition hover:bg-sky-400 active:scale-95"
            title={playing ? 'Tạm dừng' : 'Phát'}
          >
            {playing ? '❚❚' : '▶'}
          </button>
          <input
            type="range"
            min={0}
            max={Math.max(0, n - 1)}
            value={timeIndex}
            onChange={(e) => setTimeIndex(Number(e.target.value))}
            className="h-2 w-full flex-1 cursor-pointer appearance-none rounded-full bg-[#24304a] accent-sky-400"
          />
          <div className="w-32 shrink-0 text-right text-sm font-medium tabular-nums text-slate-100">
            {current ? fmtTime(current.time) : '—'}
          </div>
        </div>
        <div className="mt-2.5 flex items-center gap-2 text-xs text-slate-400">
          <span className="shrink-0">Khởi tạo dự báo:</span>
          <select
            value={initTime}
            onChange={(e) => setInitTime(e.target.value)}
            className="w-full rounded-md border border-[#24304a] bg-[#0d1220] px-2 py-1.5 text-slate-100 outline-none focus:border-sky-500"
          >
            {storm.forecasts.map((f) => (
              <option key={f.init} value={f.init}>
                {fmtTime(f.init)} (UTC)
              </option>
            ))}
          </select>
        </div>
        {outOfHorizon && (
          <div className="mt-1.5 rounded bg-amber-500/10 px-2 py-1 text-[11px] text-amber-300">
            ⚠ Thời điểm hiện tại ngoài phạm vi dự báo 48h tính từ mốc khởi tạo
          </div>
        )}
      </div>
    </div>
  )
}
