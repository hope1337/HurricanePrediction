import { create } from 'zustand'
import type { StormsData, Storm } from './types'
import { defaultInitTime, findObservedAt } from './utils'

interface AppState {
  data: StormsData | null
  loading: boolean
  error: string | null

  stormId: string
  enabledModels: string[]
  initTime: string
  timeIndex: number
  playing: boolean
  linkedModel: string | null
  linkedLead: number | null
  sidebarOpen: boolean

  load: () => Promise<void>
  setStormId: (id: string) => void
  toggleModel: (id: string) => void
  setAllModels: (on: boolean) => void
  setInitTime: (t: string) => void
  setTimeIndex: (i: number) => void
  setPlaying: (p: boolean) => void
  setLinked: (model: string | null, lead: number | null) => void
  setSidebarOpen: (open: boolean) => void
}

export const useApp = create<AppState>((set, get) => ({
  data: null,
  loading: false,
  error: null,
  stormId: '',
  enabledModels: [],
  initTime: '',
  timeIndex: 0,
  playing: false,
  linkedModel: null,
  linkedLead: null,
  sidebarOpen: false,

  load: async () => {
    if (get().loading) return
    set({ loading: true, error: null })
    try {
      const res = await fetch(`${import.meta.env.BASE_URL}data/storms.json`)
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const data = (await res.json()) as StormsData
      const first = data.storms[0]
      const init = defaultInitTime(first)
      set({
        data,
        stormId: first.id,
        enabledModels: data.models.map((m) => m.id),
        initTime: init,
        // open the timeline at the forecast init time (so forecast tracks show)
        timeIndex: findObservedAt(first, init)?.index ?? 0,
        loading: false,
      })
    } catch (e) {
      set({ error: e instanceof Error ? e.message : String(e), loading: false })
    }
  },

  setStormId: (id) => {
    const { data } = get()
    const storm = data?.storms.find((s) => s.id === id)
    const init = storm ? defaultInitTime(storm) : ''
    set({
      stormId: id,
      initTime: init,
      timeIndex: storm ? (findObservedAt(storm, init)?.index ?? 0) : 0,
      playing: false,
      linkedModel: null,
      linkedLead: null,
    })
  },

  toggleModel: (id) =>
    set((s) => ({
      enabledModels: s.enabledModels.includes(id)
        ? s.enabledModels.filter((m) => m !== id)
        : [...s.enabledModels, id],
    })),

  setAllModels: (on) =>
    set((s) => ({
      enabledModels: on ? (s.data?.models.map((m) => m.id) ?? []) : [],
    })),

  setInitTime: (t) => {
    const { data, stormId } = get()
    const storm = data?.storms.find((s) => s.id === stormId)
    set({
      initTime: t,
      // jump the timeline to the newly chosen init time
      timeIndex: storm ? (findObservedAt(storm, t)?.index ?? get().timeIndex) : get().timeIndex,
      linkedModel: null,
      linkedLead: null,
    })
  },
  setTimeIndex: (i) => set({ timeIndex: i }),
  setPlaying: (p) => set({ playing: p }),
  setLinked: (model, lead) => set({ linkedModel: model, linkedLead: lead }),
  setSidebarOpen: (open) => set({ sidebarOpen: open }),
}))

// --- selectors ------------------------------------------------------------

export function selectStorm(state: AppState): Storm | null {
  return state.data?.storms.find((s) => s.id === state.stormId) ?? null
}
