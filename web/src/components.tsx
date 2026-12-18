import { useEffect, useRef, type ReactNode } from 'react'
import * as echarts from 'echarts'

/** 时间序列图通用的可拖动时间条（底部滑块 + 图内滚轮缩放）。 */
export function rangeZoom(opts: { color?: string; soft?: string; start?: number; end?: number } = {}): any[] {
  const color = opts.color || '#0e6a5c'
  const soft = opts.soft || 'rgba(14,106,92,0.12)'
  const start = opts.start ?? 0
  const end = opts.end ?? 100
  return [
    { type: 'inside', start, end },
    {
      type: 'slider',
      start,
      end,
      height: 18,
      bottom: 8,
      borderColor: '#e4dccd',
      backgroundColor: '#fbf8f1',
      fillerColor: soft,
      showDetail: false,
      brushSelect: false,
      dataBackground: { lineStyle: { color: '#d6cebe', width: 1 }, areaStyle: { color: '#f1ebdf' } },
      selectedDataBackground: { lineStyle: { color, width: 1 }, areaStyle: { color: soft } },
      handleStyle: { color: '#fffdf8', borderColor: color, borderWidth: 1.5 },
      moveHandleStyle: { color, opacity: 0.35 },
      emphasis: { handleStyle: { borderColor: color }, moveHandleStyle: { opacity: 0.6 } },
      textStyle: { fontSize: 10, color: '#756f62' },
    },
  ]
}

export function EChart({ option, height = 280, className = '' }: { option: any; height?: number | string; className?: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const chartRef = useRef<echarts.ECharts | null>(null)
  useEffect(() => {
    if (!ref.current) return
    const chart = echarts.init(ref.current)
    chartRef.current = chart
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(ref.current)
    return () => {
      observer.disconnect()
      chart.dispose()
      chartRef.current = null
    }
  }, [])
  useEffect(() => {
    chartRef.current?.setOption(option, true)
  }, [option])
  return <div ref={ref} className={className} style={{ width: '100%', height }} />
}

export function Card({
  title,
  subtitle,
  actions,
  children,
  className = '',
}: {
  title?: ReactNode
  subtitle?: ReactNode
  actions?: ReactNode
  children: ReactNode
  className?: string
}) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <header className="card-head">
          <div>
            {title && <h3 className="card-title">{title}</h3>}
            {subtitle && <p className="card-subtitle">{subtitle}</p>}
          </div>
          {actions && <div className="card-actions">{actions}</div>}
        </header>
      )}
      <div className="card-body">{children}</div>
    </section>
  )
}

export function Badge({ tone = 'muted', children }: { tone?: string; children: ReactNode }) {
  return <span className={`badge badge-${tone}`}>{children}</span>
}

export function Stat({
  label,
  value,
  sub,
  tone,
  large = false,
}: {
  label: ReactNode
  value: ReactNode
  sub?: ReactNode
  tone?: 'good' | 'bad' | 'warn'
  large?: boolean
}) {
  return (
    <div className={`stat ${large ? 'stat-large' : ''}`}>
      <div className="stat-label">{label}</div>
      <div className={`stat-value ${tone ? 'tone-' + tone : ''}`}>{value}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  )
}

export function Progress({ value, tone = 'accent', max = 1, label }: { value?: number | null; tone?: string; max?: number; label?: string }) {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return <div className="progress"><div className="progress-empty">—</div></div>
  }
  const pct = Math.max(0, Math.min(100, (value / max) * 100))
  return (
    <div className="progress" title={label || `${(value * 100).toFixed(1)}%`}>
      <div className={`progress-fill tone-${tone}`} style={{ width: `${pct}%` }} />
    </div>
  )
}

export function Loading({ text = '加载中…' }: { text?: string }) {
  return <div className="state-box"><div className="spinner" /><span>{text}</span></div>
}

export function ErrorBox({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="state-box state-error">
      <span>{message}</span>
      {onRetry && <button className="btn btn-ghost" onClick={onRetry}>重试</button>}
    </div>
  )
}

export function EmptyState({ title, hint, action }: { title: string; hint?: string; action?: ReactNode }) {
  return (
    <div className="state-box state-empty">
      <div className="empty-title">{title}</div>
      {hint && <div className="empty-hint">{hint}</div>}
      {action}
    </div>
  )
}

export function KeyValue({ items }: { items: { label: ReactNode; value: ReactNode }[] }) {
  return (
    <dl className="kv">
      {items.map((item, idx) => (
        <div className="kv-row" key={idx}>
          <dt>{item.label}</dt>
          <dd>{item.value}</dd>
        </div>
      ))}
    </dl>
  )
}

export function Tabs({ tabs, active, onChange }: { tabs: { id: string; label: string; count?: number }[]; active: string; onChange: (id: string) => void }) {
  return (
    <div className="tabs">
      {tabs.map((tab) => (
        <button key={tab.id} className={`tab ${active === tab.id ? 'tab-active' : ''}`} onClick={() => onChange(tab.id)}>
          {tab.label}
          {tab.count !== undefined && <span className="tab-count">{tab.count}</span>}
        </button>
      ))}
    </div>
  )
}
