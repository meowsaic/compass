import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import * as echarts from 'echarts/core'
import { LineChart as EChartsLineChart } from 'echarts/charts'
import { GridComponent, LegendComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import type { ComposeOption } from 'echarts/core'
import type { LineSeriesOption } from 'echarts/charts'
import type { GridComponentOption, LegendComponentOption, TooltipComponentOption } from 'echarts/components'
import { fmt } from './api'

// 只注册实际使用的图表与组件，避免把 echarts 全量打进产物。
echarts.use([EChartsLineChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer])

export type ChartOption = ComposeOption<
  LineSeriesOption | GridComponentOption | LegendComponentOption | TooltipComponentOption
>

export function PageHeader({ eyebrow, title, description, actions }: { eyebrow: string; title?: string; description: string; actions?: ReactNode }) {
  return <header className="page-header"><div><div className="eyebrow">{eyebrow}</div>{title && <h1>{title}</h1>}<p>{description}</p></div>{actions && <div className="page-actions">{actions}</div>}</header>
}

export function Metric({ label, value, unit, note, tone = 'default' }: { label: string; value: ReactNode; unit?: string; note?: ReactNode; tone?: 'default' | 'good' | 'warn' | 'bad' }) {
  return <div className={`metric metric-${tone}`}><div className="metric-label">{label}</div><div className="metric-value">{value}{unit && <span>{unit}</span>}</div><div className="metric-note">{note}</div></div>
}

export function Status({ children, tone = 'neutral' }: { children: ReactNode; tone?: 'good' | 'warn' | 'bad' | 'neutral' | 'info' }) {
  return <span className={`status status-${tone}`}><i aria-hidden="true" />{children}</span>
}

export function Panel({ title, subtitle, children, actions, className = '' }: { title?: ReactNode; subtitle?: ReactNode; children: ReactNode; actions?: ReactNode; className?: string }) {
  return <section className={`panel ${className}`}>{title && <div className="panel-head"><div><h2>{title}</h2>{subtitle && <p>{subtitle}</p>}</div>{actions}</div>}{children}</section>
}

export function Empty({ title = '暂无数据', detail, action }: { title?: string; detail?: string; action?: ReactNode }) {
  return <div className="empty"><div className="empty-mark">∅</div><h3>{title}</h3>{detail && <p>{detail}</p>}{action}</div>
}

export function Loading({ label = '正在读取本地数据…' }: { label?: string }) {
  return <div className="loading"><span className="spinner" />{label}</div>
}

export function ErrorBox({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const message = error instanceof Error ? error.message : String(error)
  return <div className="error-box" role="alert"><strong>读取或操作未完成</strong><span>{message}</span>{onRetry && <button className="button secondary" onClick={onRetry}>重试</button>}</div>
}

export function DataTable({ columns, rows, rowKey, maxHeight = 420, onRowClick, responsiveCards = false }: {
  columns: { key: string; label: string; render?: (row: any) => ReactNode; align?: 'right' | 'left'; width?: number; sortable?: boolean; sortValue?: (row: any) => number | string | null | undefined }[]
  rows: any[]
  rowKey?: (row: any, index: number) => string
  maxHeight?: number
  onRowClick?: (row: any) => void
  responsiveCards?: boolean
}) {
  // 排序只在前端做：表格不过几百行，回后端排序要把列定义搬进接口，得不偿失。
  // 空值恒排最后（不随升降序翻转），否则缺失数据会把“最拥挤/最超配”挤到首屏。
  const [sort, setSort] = useState<{ key: string; dir: 'asc' | 'desc' } | null>(null)
  const sorted = useMemo(() => {
    if (!sort) return rows
    const column = columns.find(c => c.key === sort.key && c.sortable)
    if (!column) return rows
    const pick = (row: any) => (column.sortValue ? column.sortValue(row) : row[column.key])
    const sign = sort.dir === 'asc' ? 1 : -1
    return [...rows].sort((a, b) => {
      const va = pick(a)
      const vb = pick(b)
      const empty = (v: unknown) => v == null || v === '' || (typeof v === 'number' && Number.isNaN(v))
      const ea = empty(va)
      const eb = empty(vb)
      if (ea || eb) return ea && eb ? 0 : ea ? 1 : -1
      const na = Number(va)
      const nb = Number(vb)
      if (!Number.isNaN(na) && !Number.isNaN(nb)) return (na - nb) * sign
      return String(va).localeCompare(String(vb), 'zh-Hans-CN') * sign
    })
  }, [rows, sort, columns])
  const toggle = (key: string) => setSort(cur => {
    if (cur?.key !== key) return { key, dir: 'desc' }
    return cur.dir === 'desc' ? { key, dir: 'asc' } : null
  })
  if (!rows.length) return <Empty />
  return (
    <div className={`table-wrap${responsiveCards ? ' responsive-cards' : ''}`} style={{ maxHeight }}>
      <table>
        <thead><tr>{columns.map(c => (
          <th
            key={c.key}
            style={{ textAlign: c.align || 'left', minWidth: c.width, cursor: c.sortable ? 'pointer' : undefined }}
            className={c.sortable ? 'sortable' : ''}
            aria-sort={sort?.key === c.key ? (sort.dir === 'asc' ? 'ascending' : 'descending') : c.sortable ? 'none' : undefined}
            title={c.sortable ? '点击或按 Enter/空格排序：降序 → 升序 → 取消' : undefined}
            tabIndex={c.sortable ? 0 : undefined}
            onClick={c.sortable ? () => toggle(c.key) : undefined}
            onKeyDown={c.sortable ? (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(c.key) } } : undefined}
          >
            {c.label}
            {c.sortable && <span className={`sort-mark${sort?.key === c.key ? ' active' : ''}`} aria-hidden="true">{sort?.key === c.key ? (sort.dir === 'desc' ? '▼' : '▲') : '↕'}</span>}
          </th>
        ))}</tr></thead>
        <tbody>{sorted.map((row, i) => <tr key={rowKey ? rowKey(row, i) : i} onClick={onRowClick ? () => onRowClick(row) : undefined} className={onRowClick ? 'clickable' : ''}>{columns.map(c => <td key={c.key} data-label={c.label} style={{ textAlign: c.align || 'left' }}>{c.render ? c.render(row) : (row[c.key] ?? '—')}</td>)}</tr>)}</tbody>
      </table>
    </div>
  )
}

export function LineChart({ option, height = 340, ariaLabel }: { option: ChartOption; height?: number; ariaLabel: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const chart = useRef<ReturnType<typeof echarts.init> | null>(null)
  // 图例显隐是用户交互状态，ECharts 只把它存在实例内部；上层数据刷新引起的
  // setOption(notMerge) 会把它重置成全选。这里把用户选择提升到组件层，
  // 每次重绘前回填，保证“只看某个行业”的视图不会被轮询冲掉。
  const hiddenSeries = useRef<Record<string, boolean>>({})
  useEffect(() => {
    if (!ref.current) return
    const instance = echarts.init(ref.current, undefined, { renderer: 'canvas' })
    chart.current = instance
    instance.on('legendselectchanged', event => {
      // 只记录被用户隐藏的系列：新增系列默认可见，不需要旧状态下发。
      const selected = (event as { selected?: Record<string, boolean> }).selected || {}
      hiddenSeries.current = Object.fromEntries(Object.entries(selected).filter(([, visible]) => !visible))
    })
    const observer = new ResizeObserver(() => instance.resize())
    observer.observe(ref.current)
    return () => { observer.disconnect(); instance.dispose(); chart.current = null }
  }, [])
  useEffect(() => {
    const instance = chart.current
    if (!instance) return
    const legend = (Array.isArray(option.legend) ? option.legend[0] : option.legend)
    if (!legend || !Object.keys(hiddenSeries.current).length) {
      instance.setOption(option, true)
      return
    }
    // 只回填当前图例仍存在的系列，避免旧口径残留的选择影响新图。
    const names = new Set((legend.data || []).map(item => typeof item === 'string' ? item : item?.name).filter((name): name is string => Boolean(name)))
    const hidden = Object.fromEntries(Object.entries(hiddenSeries.current).filter(([name]) => !names.size || names.has(name)))
    instance.setOption(Object.keys(hidden).length ? { ...option, legend: { ...legend, selected: hidden } } : option, true)
  }, [option])
  return <div ref={ref} className="chart" style={{ height }} role="img" aria-label={ariaLabel} />
}

export function Segmented<T extends string>({ value, onChange, options, label }: { value: T; onChange: (value: T) => void; options: { value: T; label: string }[]; label: string }) {
  return <div className="segmented" role="group" aria-label={label}>{options.map(o => <button key={o.value} className={value === o.value ? 'active' : ''} aria-pressed={value === o.value} onClick={() => onChange(o.value)}>{o.label}</button>)}</div>
}

export function Drawer({ open, title, children, onClose }: { open: boolean; title: string; children: ReactNode; onClose: () => void }) {
  useEffect(() => {
    if (!open) return
    const handler = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [open, onClose])
  if (!open) return null
  return <div className="modal-backdrop" onMouseDown={e => { if (e.target === e.currentTarget) onClose() }}><div className="drawer" role="dialog" aria-modal="true" aria-label={title}><div className="drawer-head"><h2>{title}</h2><button className="icon-button" onClick={onClose} aria-label="关闭">×</button></div>{children}</div></div>
}

export function usePolling<T>(loader: () => Promise<T>, deps: unknown[] = [], interval = 0) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<unknown>(null)
  const [loading, setLoading] = useState(true)
  const [nonce, setNonce] = useState(0)
  useEffect(() => {
    let alive = true
    setLoading(true)
    loader().then(x => { if (alive) { setData(x); setError(null) } }).catch(e => { if (alive) setError(e) }).finally(() => { if (alive) setLoading(false) })
    return () => { alive = false }
  }, [...deps, nonce])
  useEffect(() => {
    if (!interval) return
    const timer = window.setInterval(() => setNonce(n => n + 1), interval)
    return () => window.clearInterval(timer)
  }, [interval])
  return { data, error, loading, reload: () => setNonce(n => n + 1) }
}

export function changeTone(value: number | null | undefined) {
  if (value === null || value === undefined || value === 0) return 'default'
  return value > 0 ? 'good' : 'bad'
}

export function JsonDetails({ data, title = '查看原始数据' }: { data: unknown; title?: string }) {
  return <details className="json-details"><summary>{title}</summary><pre>{JSON.stringify(data, null, 2)}</pre></details>
}

export function money(value: unknown) { return `¥${fmt(value, 0)}` }
