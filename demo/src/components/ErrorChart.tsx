import { useEffect, useRef } from 'react'
import * as echarts from 'echarts'
import { useApp, selectStorm } from '../store'
import { MODEL_COLORS, DEFAULT_MODEL_COLOR } from '../constants'

export function ErrorChart() {
  const ref = useRef<HTMLDivElement | null>(null)
  const chartRef = useRef<echarts.ECharts | null>(null)

  const data = useApp((s) => s.data)
  const storm = useApp(selectStorm)
  const enabledModels = useApp((s) => s.enabledModels)
  const initTime = useApp((s) => s.initTime)
  const setLinked = useApp((s) => s.setLinked)

  useEffect(() => {
    if (!ref.current) return
    const chart = echarts.init(ref.current, undefined, { renderer: 'canvas' })
    chartRef.current = chart
    const ro = new ResizeObserver(() => chart.resize())
    ro.observe(ref.current)
    return () => {
      ro.disconnect()
      chart.dispose()
      chartRef.current = null
    }
  }, [])

  useEffect(() => {
    const chart = chartRef.current
    if (!chart || !data || !storm) return
    const fc = storm.forecasts.find((f) => f.init === initTime) ?? storm.forecasts[0]
    if (!fc) return
    const horizons = data.meta.horizons_hours
    const series = enabledModels.map((id) => ({
      name: id,
      type: 'line' as const,
      data: fc.models[id]?.errors ?? [],
      color: MODEL_COLORS[id] ?? DEFAULT_MODEL_COLOR,
      symbol: 'circle',
      symbolSize: 7,
      lineStyle: { width: 2 },
      emphasis: { scale: 1.4 },
    }))

    chart.setOption({
      backgroundColor: 'transparent',
      grid: { left: 42, right: 14, top: 26, bottom: 30 },
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#111726',
        borderColor: '#24304a',
        textStyle: { color: '#e6ebf5', fontSize: 12 },
        formatter: (params: any) => {
          const rows = params
            .map((p: any) => `<div style="color:${p.color}">${p.seriesName.replace(/_C_s0/g, '').replace(/_/g, ' ')}: <b>${p.value}</b> km</div>`)
            .join('')
          return `<div style="font-weight:600;margin-bottom:2px">${params[0].name}</div>${rows}`
        },
      },
      xAxis: {
        type: 'category',
        data: horizons.map((h) => `+${h}h`),
        axisLabel: { color: '#8b97ad', fontSize: 10 },
        axisLine: { lineStyle: { color: '#24304a' } },
        axisTick: { show: false },
      },
      yAxis: {
        type: 'value',
        name: 'km',
        nameTextStyle: { color: '#8b97ad', fontSize: 10 },
        axisLabel: { color: '#8b97ad', fontSize: 10 },
        splitLine: { lineStyle: { color: '#1c2538' } },
      },
      series,
    })

    chart.off('click')
    chart.on('click', (params: any) => {
      const model = params.seriesName
      const lead = params.dataIndex
      const s = useApp.getState()
      if (s.linkedModel === model && s.linkedLead === lead) {
        setLinked(null, null)
      } else {
        setLinked(model, lead)
      }
    })
  }, [data, storm, enabledModels, initTime, setLinked])

  return <div ref={ref} className="h-56 w-full" />
}
