import { useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { useApp, selectStorm } from './store'
import { MapView } from './components/MapView'
import { Sidebar } from './components/Sidebar'
import { Legend } from './components/Legend'
import { TimeControls } from './components/TimeControls'
import { useMediaQuery } from './useMediaQuery'

function Loading() {
  return (
    <div className="flex h-full w-full items-center justify-center bg-[#0a0e1a] text-slate-300">
      <div className="text-center">
        <div className="mx-auto mb-3 h-8 w-8 animate-spin rounded-full border-2 border-sky-400 border-t-transparent" />
        Đang tải dữ liệu…
      </div>
    </div>
  )
}

function ErrorScreen({ msg }: { msg: string | null }) {
  return (
    <div className="flex h-full w-full items-center justify-center bg-[#0a0e1a] px-6 text-slate-300">
      <div className="max-w-md text-center">
        <div className="mb-2 text-lg font-semibold text-red-400">Không tải được dữ liệu</div>
        <p className="text-sm text-slate-400">
          Hãy chạy <code className="rounded bg-[#161e31] px-1">python scripts/export_demo_data.py</code>{' '}
          rồi build lại. ({msg ?? 'lỗi không xác định'})
        </p>
      </div>
    </div>
  )
}

export default function App() {
  const load = useApp((s) => s.load)
  const error = useApp((s) => s.error)
  const data = useApp((s) => s.data)
  const storm = useApp(selectStorm)
  const sidebarOpen = useApp((s) => s.sidebarOpen)
  const setSidebarOpen = useApp((s) => s.setSidebarOpen)
  const isDesktop = useMediaQuery('(min-width: 1024px)')

  useEffect(() => {
    load()
  }, [load])

  if (!data) return error ? <ErrorScreen msg={error} /> : <Loading />

  return (
    <div className="flex h-full w-full flex-col overflow-hidden bg-[#0a0e1a]">
      <header className="flex h-12 shrink-0 items-center gap-3 border-b border-[#24304a] bg-[#0d1220] px-4">
        <button
          onClick={() => setSidebarOpen(!sidebarOpen)}
          className="rounded-md border border-[#24304a] px-2 py-1 text-slate-300 hover:bg-[#161e31] lg:hidden"
          title="Menu"
        >
          ☰
        </button>
        <div className="flex min-w-0 items-baseline gap-2">
          <h1 className="text-sm font-bold text-slate-100">Dự báo quỹ đạo bão</h1>
          <span className="hidden text-xs text-slate-500 sm:inline">
            Tây Bắc Thái Bình Dương · IBTrACS
          </span>
        </div>
        {storm && (
          <AnimatePresence mode="wait">
            <motion.span
              key={storm.id}
              initial={{ opacity: 0, y: -4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 4 }}
              className="ml-auto truncate rounded-full border border-[#24304a] bg-[#111726] px-3 py-1 text-xs font-medium text-sky-300"
            >
              {storm.name} · {storm.season}
            </motion.span>
          </AnimatePresence>
        )}
      </header>

      <div className="flex min-h-0 flex-1">
        {isDesktop ? (
          <aside className="w-[360px] shrink-0 overflow-y-auto border-r border-[#24304a] bg-[#0d1220]">
            <Sidebar />
          </aside>
        ) : (
          <AnimatePresence>
            {sidebarOpen && (
              <>
                <motion.div
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="fixed inset-0 z-20 bg-black/60"
                  onClick={() => setSidebarOpen(false)}
                />
                <motion.aside
                  initial={{ x: '-100%' }}
                  animate={{ x: 0 }}
                  exit={{ x: '-100%' }}
                  transition={{ type: 'tween', duration: 0.25 }}
                  className="fixed inset-y-0 left-0 z-30 w-[min(360px,88vw)] overflow-y-auto border-r border-[#24304a] bg-[#0d1220]"
                >
                  <Sidebar />
                </motion.aside>
              </>
            )}
          </AnimatePresence>
        )}

        <main className="relative min-w-0 flex-1">
          <MapView />
          <Legend />
          <TimeControls />
        </main>
      </div>
    </div>
  )
}
