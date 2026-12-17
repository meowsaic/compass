import { useEffect, useMemo, useState } from 'react'
import { api, fmtDate, fmtNum, fmtPct, fmtPctRaw, fmtSigned, fmtTime, fmtYi, stanceTone, statusTone } from '../api'
import { Badge, Card, EChart, ErrorBox, KeyValue, Loading, Progress, Stat, Tabs } from '../components'

const COMP_LABELS: Record<string, string> = {
  valuation: '估值',
  trend: '趋势',
  relative_strength: '相对强弱',
  flow: '资金流',
}

const GROUP_LABELS: Record<string, string> = {
  dividend_value: '红利低波 / 价值',
  industry: '行业',
  theme: '主题',
}

const RANGE_OPTIONS = [
  { value: '1y', label: '近 1 年' },
  { value: '3y', label: '近 3 年' },
  { value: '5y', label: '近 5 年' },
  { value: 'all', label: '全部' },
]

const GRAN_OPTIONS = [
  { value: 'day', label: '日' },
  { value: 'week', label: '周' },
  { value: 'month', label: '月' },
]

function FallbackCheck({ item }: { item: any }) {
  const components = item.components || {}
  return (
    <div className="adv-comp">
      {['valuation', 'trend', 'relative_strength', 'flow'].map((key) => {
        const c = components[key] || {}
        return (
          <div key={key}>
            <div className="comp-label">{COMP_LABELS[key]}</div>
            <div className="row" style={{ gap: 6 }}>
              <span className="mono strong">{fmtNum(c.score, 3)}</span>
              <Badge tone={statusTone(c.status === 'missing' ? 'unavailable' : c.status)}>{c.status === 'missing' ? '缺失' : (c.status || '—')}</Badge>
            </div>
            <Progress value={statusTone(c.status) === 'muted' ? null : c.score} tone={c.coverage >= 0.75 ? 'accent' : 'warn'} />
            <div className="small muted" style={{ fontSize: 10.5 }}>覆盖 {fmtPct(c.coverage, 0)} · {fmtDate(c.data_date)}</div>
          </div>
        )
      })}
    </div>
  )
}

function AdvisoryPanel() {
  const [data, setData] = useState<any>(null)
  const [err, setErr] = useState('')
  const [group, setGroup] = useState('all')
  const [stance, setStance] = useState('all')

  useEffect(() => {
    api('/api/advisory').then(setData).catch((e) => setErr(e.message || '加载失败'))
  }, [])

  if (err) return <ErrorBox message={err} />
  if (!data) return <Loading text="正在计算建议层…" />

  const items = (data.items || []).filter((it: any) => {
    const g = it.exposure?.group || ''
    if (group !== 'all' && g !== group) return false
    if (stance !== 'all' && it.stance !== stance) return false
    return true
  })
  const summary = data.summary || {}
  const groups = Object.keys(summary.by_group || {})

  return (
    <div className="stack">
      <div className="note-box">
        建议层只给研究建议：<strong>不给目标权重、不进入核心回测、不生成核心订单</strong>。行业 / 主题与红利低波价值风格的波动、集中度和风格暴露高于核心宽基，额外风险由个人判断承担。
      </div>
      <div className="grid grid-5 grid-4">
        <Stat label="覆盖条目" value={summary.total ?? '—'} sub={`观察名单 ${summary.watch_only ?? 0}`} />
        <Stat label="关注" value={summary.attention ?? 0} tone="good" sub="分数 ≥ 0.60 且覆盖达标" />
        <Stat label="观察" value={summary.observe ?? 0} sub="等待信号一致" />
        <Stat label="暂不关注" value={summary.not_now ?? 0} tone="bad" sub="分数偏低" />
        <Stat label="数据不足" value={summary.insufficient ?? 0} sub="覆盖不足或基准缺失" />
      </div>

      <div className="row between">
        <div className="row">
          <button className={`btn btn-sm ${group === 'all' ? 'btn-primary' : ''}`} onClick={() => setGroup('all')}>全部组</button>
          {groups.map((g) => (
            <button key={g} className={`btn btn-sm ${group === g ? 'btn-primary' : ''}`} onClick={() => setGroup(g)}>
              {summary.by_group?.[g]?.name || GROUP_LABELS[g] || g} ({summary.by_group?.[g]?.total ?? 0})
            </button>
          ))}
        </div>
        <div className="row">
          {['all', '关注', '观察', '暂不关注', '数据不足'].map((s) => (
            <button key={s} className={`btn btn-sm ${stance === s ? 'btn-primary' : ''}`} onClick={() => setStance(s)}>{s === 'all' ? '全部态度' : s}</button>
          ))}
        </div>
      </div>

      <div className="adv-grid">
        {items.map((item: any) => {
          const exposure = item.exposure || {}
          const vehicle = item.vehicle || {}
          const primary = vehicle.primary
          return (
            <article key={exposure.id} className="adv-card">
              <div className="adv-head">
                <div>
                  <div className="small muted">{GROUP_LABELS[exposure.group] || exposure.group} · {exposure.kind}</div>
                  <h3 className="adv-name">{exposure.name}</h3>
                </div>
                <Badge tone={stanceTone(item.stance)}>{item.stance}</Badge>
              </div>
              <div className="row between">
                <div>
                  <span className="signal-score">{fmtNum(item.score, 3)}</span>
                  <span className="small muted"> 综合分</span>
                </div>
                <div className="small muted">覆盖 {fmtPct(item.coverage, 0)} · {fmtDate(item.data_date)}</div>
              </div>
              <Progress value={item.score} tone={item.stance === '关注' ? 'good' : item.stance === '暂不关注' ? 'bad' : 'warn'} />
              <FallbackCheck item={item} />
              <div className="adv-reason">
                {primary ? (
                  <div className="row">
                    <Badge tone="accent">主选 ETF</Badge>
                    <span className="mono strong">{primary.code}</span>
                    <span>{primary.name}</span>
                    <span className="small muted">费率 {primary.fee_total_pct != null ? `${primary.fee_total_pct}%` : '—'} · AUM {primary.aum_yi != null ? `${primary.aum_yi} 亿` : '—'}</span>
                  </div>
                ) : (
                  <div className="row"><Badge tone="muted">无合格主选 ETF</Badge><span className="small muted">候选 {vehicle.candidate_count ?? 0} · 拒绝 {vehicle.rejected_count ?? 0}</span></div>
                )}
              </div>
              {item.reasons?.length > 0 && (
                <ul className="adv-reason" style={{ margin: 0, paddingLeft: 16 }}>
                  {item.reasons.slice(0, 3).map((r: string, i: number) => <li key={i}>{r}</li>)}
                </ul>
              )}
              {item.risks?.length > 0 && (
                <div className="adv-risk">风险：{item.risks.slice(0, 2).join('；')}</div>
              )}
              {item.diagnostic_only && <div className="warn-box small">历史 as_of 使用当前 ETF 快照（universe_pit=false），车辆选择仅作诊断。</div>}
            </article>
          )
        })}
      </div>
      {items.length === 0 && <div className="state-box state-empty"><div className="empty-title">当前筛选下没有建议条目</div></div>}
      {data.warnings?.length > 0 && (
        <details>
          <summary className="small muted" style={{ cursor: 'pointer' }}>系统提示 {data.warnings.length} 条</summary>
          <div className="stack" style={{ gap: 4, marginTop: 8 }}>
            {data.warnings.slice(0, 12).map((w: string, i: number) => <div key={i} className="small muted">• {w}</div>)}
          </div>
        </details>
      )}
    </div>
  )
}

function FlowsPanel() {
  const [range, setRange] = useState('1y')
  const [granularity, setGranularity] = useState('day')
  const [data, setData] = useState<any>(null)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const [taskMsg, setTaskMsg] = useState('')
  // 宽基 ETF 图表交互：按宽基拆分 vs 全部合计；份额/市值/净申购/累计
  const [ntView, setNtView] = useState<'index' | 'total'>('index')
  const [idxMetric, setIdxMetric] = useState<'shares' | 'value'>('shares')
  const [ntMode, setNtMode] = useState<'shares' | 'value' | 'net' | 'cumulative'>('shares')

  const load = async (r = range, g = granularity) => {
    setErr('')
    try {
      setData(await api(`/api/flows?range=${r}&granularity=${g}`))
    } catch (e: any) {
      setErr(e.message || '加载失败')
    }
  }

  useEffect(() => { load(range, granularity) }, [range, granularity])

  const refresh = async () => {
    setBusy(true)
    setTaskMsg('正在提交资金面刷新任务…')
    try {
      const task = await api('/api/tasks/flows', { method: 'POST' })
      let current = task
      for (let i = 0; i < 90; i += 1) {
        if (current.status === 'completed' || current.status === 'partial' || current.status === 'failed') break
        await new Promise((resolve) => setTimeout(resolve, 1200))
        current = await api(`/api/tasks/${current.id}`)
        setTaskMsg(current.message || current.status)
      }
      if (current.status === 'failed') setErr(current.error?.message || '刷新失败')
      else setTaskMsg(`刷新${current.status === 'partial' ? '部分完成' : '完成'}`)
      await load(range, granularity)
    } catch (e: any) {
      setErr(e.message || '刷新失败')
    } finally {
      setBusy(false)
    }
  }

  const marginOption = useMemo(() => {
    const rows = data?.margin?.trend || []
    return {
      grid: { left: 56, right: 54, top: 26, bottom: 34 },
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11, color: '#756f62' } },
      xAxis: { type: 'category', data: rows.map((r: any) => fmtDate(r.date)), axisLabel: { fontSize: 10, color: '#756f62' } },
      yAxis: [
        { type: 'value', name: '余额(亿)', axisLabel: { fontSize: 10, color: '#756f62' }, splitLine: { lineStyle: { color: '#eee7da' } } },
        { type: 'value', name: '担保比例(%)', axisLabel: { fontSize: 10, color: '#756f62' }, splitLine: { show: false } },
      ],
      series: [
        { name: '两融余额', type: 'line', showSymbol: false, smooth: true, data: rows.map((r: any) => r.margin_balance), lineStyle: { color: '#0e6a5c', width: 2 }, areaStyle: { color: 'rgba(14,106,92,0.08)' } },
        { name: '维持担保比例', type: 'line', yAxisIndex: 1, showSymbol: false, smooth: true, data: rows.map((r: any) => r.avg_guarantee_ratio), lineStyle: { color: '#b9652a', width: 1.6 } },
      ],
    }
  }, [data])

  const positionOption = useMemo(() => {
    const rows = data?.fund_position?.trend || []
    return {
      grid: { left: 46, right: 20, top: 24, bottom: 34 },
      tooltip: { trigger: 'axis' },
      xAxis: { type: 'category', data: rows.map((r: any) => String(r.period).slice(0, 7)), axisLabel: { fontSize: 10, color: '#756f62' } },
      yAxis: { type: 'value', name: '股票仓位(%)', min: 60, max: 92, axisLabel: { fontSize: 10, color: '#756f62' }, splitLine: { lineStyle: { color: '#eee7da' } } },
      series: [
        { name: '主动权益股票仓位', type: 'line', data: rows.map((r: any) => r.stock_pct), smooth: true, showSymbol: false, lineStyle: { color: '#0e6a5c', width: 2 }, areaStyle: { color: 'rgba(14,106,92,0.09)' } },
      ],
    }
  }, [data])

  const ntTrend = useMemo(() => data?.national_team?.trend || [], [data])
  const broadIndex = useMemo(() => data?.national_team?.broad_index_trend || {}, [data])
  const idxDates: string[] = broadIndex.dates || []
  const idxMeta: any[] = broadIndex.indexes || []

  const trendDateLabel = (v: string) => {
    if (granularity === 'day') return v.slice(2) // 24-02-05
    if (granularity === 'week') return v.slice(2, 10) // 24-02-23
    return v.slice(0, 7) // 2024-02
  }

  const broadIndexOption = useMemo(() => {
    const palette = ['#0e6a5c', '#b9652a', '#3d7ea6', '#8b5fbf', '#c49a3a', '#4e9a9a', '#b03a32', '#6e7f8f']
    const unit = idxMetric === 'value' ? '亿元' : '亿份'
    const metric = idxMetric === 'value' ? 'value' : 'shares'
    const dense = idxDates.length > 80
    const zoom: any[] | undefined = dense
      ? [
          { type: 'inside', start: 0, end: 100 },
          {
            type: 'slider', height: 16, bottom: 8, start: 0, end: 100,
            borderColor: '#e4dccd', fillerColor: 'rgba(14,106,92,0.10)', handleStyle: { color: '#0e6a5c' },
            textStyle: { fontSize: 10, color: '#756f62' }, dataBackground: { lineStyle: { color: '#c9c1b2' }, areaStyle: { color: '#efe9dc' } },
          },
        ]
      : undefined
    return {
      grid: { left: 62, right: 28, top: 46, bottom: dense ? 60 : 40 },
      tooltip: {
        trigger: 'axis',
        valueFormatter: (v: any) => (v == null ? '—' : `${Number(v).toLocaleString('zh-CN', { maximumFractionDigits: 1 })} ${unit}`),
      },
      legend: { top: 0, type: 'scroll', textStyle: { fontSize: 11, color: '#756f62' } },
      dataZoom: zoom,
      xAxis: {
        type: 'category',
        data: idxDates,
        boundaryGap: false,
        axisLabel: { fontSize: 10, color: '#756f62', hideOverlap: true, formatter: trendDateLabel },
      },
      yAxis: {
        type: 'value',
        name: unit,
        scale: true,
        nameTextStyle: { fontSize: 10, color: '#756f62' },
        axisLabel: { fontSize: 10, color: '#756f62' },
        splitLine: { lineStyle: { color: '#eee7da' } },
      },
      series: idxMeta.map((row: any, i: number) => ({
        name: row.index,
        type: 'line',
        showSymbol: false,
        connectNulls: false, // 缺份额/缺价期间必须断开，不能用平滑线跨过去
        data: (broadIndex[metric] || {})[row.index] || [],
        lineStyle: { width: granularity === 'day' ? 1.6 : 2, color: palette[i % palette.length] },
        itemStyle: { color: palette[i % palette.length] },
      })),
    }
  }, [broadIndex, idxMeta, idxDates, idxMetric, granularity])

  const ntOption = useMemo(() => {
    const isShares = ntMode === 'shares'
    const isValue = ntMode === 'value'
    const isCum = ntMode === 'cumulative'
    const values = ntTrend.map((r: any) =>
      isShares ? r.shares_yi : isValue ? r.value_yi : isCum ? r.cumulative_net_yi : r.net_yi,
    )
    const series: any[] = [
      {
        name: isShares ? '份额存量' : isValue ? '估算市值' : isCum ? '完整累计净申购' : '每期净申购估算',
        type: isShares || isValue || isCum ? 'line' : 'bar',
        data: values,
        showSymbol: false,
        connectNulls: false,
        lineStyle: { width: 2, color: '#b9652a' },
        itemStyle: {
          color: (p: any) => (Number(p.value) >= 0 ? '#1c7a55' : '#b03a32'),
          borderRadius: [2, 2, 0, 0],
        },
        areaStyle: isShares || isValue || isCum ? { color: 'rgba(185,101,42,0.10)' } : undefined,
      },
    ]
    if (isCum) {
      series.push({
        name: '已知累计（跳过未知期，非完整）',
        type: 'line',
        showSymbol: false,
        connectNulls: false,
        data: ntTrend.map((r: any) => r.known_cumulative_net_yi),
        lineStyle: { width: 1.4, type: 'dashed', color: '#8f897c' },
        itemStyle: { color: '#8f897c' },
      })
    }
    const unit = isShares ? '亿份' : '亿元'
    const dense = ntTrend.length > 80
    const zoom: any[] | undefined = dense
      ? [
          { type: 'inside', start: 0, end: 100 },
          {
            type: 'slider', height: 16, bottom: 8, start: 0, end: 100,
            borderColor: '#e4dccd', fillerColor: 'rgba(185,101,42,0.10)', handleStyle: { color: '#b9652a' },
            textStyle: { fontSize: 10, color: '#756f62' }, dataBackground: { lineStyle: { color: '#c9c1b2' }, areaStyle: { color: '#efe9dc' } },
          },
        ]
      : undefined
    return {
      grid: { left: 62, right: 28, top: 38, bottom: dense ? 60 : 40 },
      tooltip: {
        trigger: 'axis',
        valueFormatter: (v: any) =>
          v == null ? '—' : `${Number(v) >= 0 && !isShares && !isValue ? '+' : ''}${Number(v).toLocaleString('zh-CN', { maximumFractionDigits: 2 })} ${unit}`,
      },
      legend: { top: 0, textStyle: { fontSize: 11, color: '#756f62' } },
      dataZoom: zoom,
      xAxis: {
        type: 'category',
        data: ntTrend.map((r: any) => r.date),
        axisLabel: { fontSize: 10, color: '#756f62', hideOverlap: true, formatter: trendDateLabel },
      },
      yAxis: {
        type: 'value',
        name: unit,
        scale: true,
        nameTextStyle: { fontSize: 10, color: '#756f62' },
        axisLabel: { fontSize: 10, color: '#756f62' },
        splitLine: { lineStyle: { color: '#eee7da' } },
      },
      series,
    }
  }, [ntTrend, ntMode, granularity])

  const idxRows = useMemo(() => {
    const totalShares = idxMeta.reduce((sum: number, m: any) => sum + (Number(m.shares_yi) || 0), 0)
    return idxMeta.map((m: any) => ({
      ...m,
      share_pct: m.shares_yi != null && totalShares ? (m.shares_yi / totalShares) * 100 : null,
    }))
  }, [idxMeta])

  if (err && !data) return <ErrorBox message={err} onRetry={() => load()} />
  if (!data) return <Loading text="正在加载资金面…" />

  const margin = data.margin || {}
  const ml = margin.latest || {}
  const nt = data.national_team || {}
  const fp = data.fund_position || {}
  const fpl = fp.latest || {}

  return (
    <div className="stack">
      <div className="row between">
        <div className="row">
          <select className="input" value={range} onChange={(e) => setRange(e.target.value)}>
            {RANGE_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
          </select>
          <select className="input" value={granularity} onChange={(e) => setGranularity(e.target.value)}>
            {GRAN_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
          </select>
        </div>
        <div className="row">
          {taskMsg && <span className="small muted">{taskMsg}</span>}
          <button className="btn" onClick={refresh} disabled={busy}>{busy ? '刷新中…' : '后台刷新资金面'}</button>
        </div>
      </div>
      {err && <ErrorBox message={err} onRetry={() => load()} />}

      <div className="grid grid-4">
        <Stat label="两融余额" value={fmtYi(ml.margin_balance)} sub={`历史分位 ${fmtNum(margin.pct_all?.margin_balance, 0)}% · ${fmtDate(margin.as_of)}`} />
        <Stat label="维持担保比例" value={ml.avg_guarantee_ratio != null ? `${fmtNum(ml.avg_guarantee_ratio, 1)}%` : '—'} sub={`历史分位 ${fmtNum(margin.pct_all?.avg_guarantee_ratio, 0)}%`} />
        <Stat label="两融交易占比" value={ml.trade_amt_ratio != null ? `${fmtNum(ml.trade_amt_ratio, 2)}%` : '—'} sub={`历史分位 ${fmtNum(margin.pct_all?.trade_amt_ratio, 0)}%`} />
        <Stat label="主动权益股票仓位" value={fpl.stock_pct != null ? `${fmtNum(fpl.stock_pct, 2)}%` : '—'} sub={`${fmtDate(fpl.period)} · 环比 ${fmtSigned(fpl.delta_pp, 2)}pp · 分位 ${fmtNum(fpl.pct_rank, 0)}%`} />
      </div>

      <div className="grid grid-2">
        <Card title="两融趋势" subtitle="余额（亿）与维持担保比例（%）；仅作市场风险偏好参考，不进入核心信号">
          {(margin.trend || []).length ? <EChart option={marginOption} height={260} /> : <div className="small muted">暂无可绘数据</div>}
        </Card>
        <Card title="主动权益基金股票仓位" subtitle={`最新报告期 ${fmtDate(fpl.period)} · 可用日 ${fmtDate(fpl.available_date)} · 覆盖 ${fpl.fund_count ?? '—'} 只 / ${fmtNum(fpl.coverage_pct, 0)}%`}>
          {(fp.trend || []).length ? <EChart option={positionOption} height={260} /> : <div className="small muted">暂无趋势数据</div>}
          <div className="row" style={{ marginTop: 8 }}>
            {(fpl.by_type || []).map((t: any) => (
              <span key={t.type} className="tag">{t.label}: {fmtNum(t.stock_pct, 1)}% ({fmtSigned(t.delta_pp, 1)}pp)</span>
            ))}
          </div>
        </Card>
      </div>

      <Card
        title="宽基 ETF 份额与金额趋势"
        subtitle={
          ntView === 'index'
            ? `按配置池跟踪标的归并为 ${idxMeta.length} 个宽基；颗粒度 ${granularity === 'day' ? '日' : granularity === 'week' ? '周' : '月'}；份额与市值口径为场内份额×收盘价`
            : `全部合计固定可比样本；${nt.trend_basis || '份额×收盘价代理'}；${nt.trend_note || ''}`
        }
        actions={
          <div className="row">
            <button className={`btn btn-sm ${ntView === 'index' ? 'btn-primary' : ''}`} onClick={() => setNtView('index')}>按宽基</button>
            <button className={`btn btn-sm ${ntView === 'total' ? 'btn-primary' : ''}`} onClick={() => setNtView('total')}>全部合计</button>
            {ntView === 'index' ? (
              <>
                <button className={`btn btn-sm ${idxMetric === 'shares' ? 'btn-primary' : ''}`} onClick={() => setIdxMetric('shares')}>份额</button>
                <button className={`btn btn-sm ${idxMetric === 'value' ? 'btn-primary' : ''}`} onClick={() => setIdxMetric('value')}>金额</button>
              </>
            ) : (
              <>
                {([
                  ['shares', '份额存量'],
                  ['value', '估算金额'],
                  ['net', '每期净申购'],
                  ['cumulative', '累计净申购'],
                ] as const).map(([id, label]) => (
                  <button key={id} className={`btn btn-sm ${ntMode === id ? 'btn-primary' : ''}`} onClick={() => setNtMode(id)}>{label}</button>
                ))}
              </>
            )}
          </div>
        }
      >
        {ntView === 'index' ? (
          idxDates.length ? (
            <div className="stack" style={{ gap: 12 }}>
              {broadIndex.note && <div className="info-box">{broadIndex.note}</div>}
              <EChart option={broadIndexOption} height={340} />
              <div className="table-wrap">
                <table className="table compact">
                  <thead>
                    <tr>
                      <th>宽基指数</th><th className="num">配置池只数</th><th className="num">最新份额(亿份)</th>
                      <th className="num">份额占比</th><th className="num">最新金额(亿元)</th><th>数据起点</th><th>最新日期</th>
                    </tr>
                  </thead>
                  <tbody>
                    {idxRows.map((r: any) => (
                      <tr key={r.index}>
                        <td className="strong">{r.index}</td>
                        <td className="num">{r.etf_count ?? '—'}</td>
                        <td className="num">{fmtNum(r.shares_yi, 1)}</td>
                        <td className="num">{fmtNum(r.share_pct, 1)}%</td>
                        <td className="num">{fmtNum(r.value_yi, 1)}</td>
                        <td className="small">{fmtDate(r.start)}</td>
                        <td className="small">{fmtDate(r.as_of)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="small muted">
                份额与金额为各宽基在配置池内全部已上市 ETF 的合计；金额 = 份额 × 同期收盘价（场内价格口径，不等于基金净资产）；缺份额/缺价期间断开留空，不做前值填充（中证A500 等自 ETF 上市首日起纳入，上市前空白属于真实无数据，不补造）。
                {granularity === 'day' && ' 日频点位较多：拖动底部缩放条或在图内滚轮缩放可查看局部。'}
              </div>
            </div>
          ) : (
            <div className="small muted">{broadIndex.note || '暂无宽基拆分趋势数据；请先刷新交易所份额与价格数据。'}</div>
          )
        ) : ntTrend.length ? (
          <div className="stack" style={{ gap: 12 }}>
            <div className="warn-box">
              净申购估算 = 相邻有效交易日份额变化 × 当日收盘价；包含所有持有人，不剔除其他机构。拆分/异常日不计入；缺价期间金额保持未知、不按 0 累加。完整累计一旦遇到未知期即为空，「已知累计」只合计可计算期间，不是完整累计。
            </div>
            <EChart option={ntOption} height={320} />
            <details>
              <summary className="small muted" style={{ cursor: 'pointer' }}>查看最近 60 期数值表</summary>
              <div className="table-wrap" style={{ marginTop: 8, maxHeight: 320, overflowY: 'auto' }}>
                <table className="table compact">
                  <thead>
                    <tr>
                      <th>期末</th><th className="num">份额(亿份)</th><th className="num">金额(亿元)</th>
                      <th className="num">每期净申购(亿元)</th><th className="num">完整累计</th>
                      <th className="num">已知累计(非完整)</th><th className="num">有价/有份额</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[...ntTrend].reverse().slice(0, 60).map((r: any) => (
                      <tr key={r.date}>
                        <td className="small">{fmtDate(r.date)}</td>
                        <td className="num">{fmtNum(r.shares_yi, 2)}</td>
                        <td className="num">{fmtNum(r.value_yi, 1)}</td>
                        <td className="num">{fmtSigned(r.net_yi, 2)}</td>
                        <td className="num">{fmtSigned(r.cumulative_net_yi, 2)}</td>
                        <td className="num">{fmtSigned(r.known_cumulative_net_yi, 2)}</td>
                        <td className="num">{r.price_coverage ?? '—'}/{r.coverage ?? '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          </div>
        ) : (
          <div className="small muted">{nt.trend_note || '暂无宽基 ETF 趋势数据；请先刷新资金面。'}</div>
        )}
      </Card>

      <Card title="宽基 ETF 份额流（国家队专题池）" subtitle={`份额×收盘价代理，非确认持仓；数据截至 ${fmtDate(nt.as_of?.view || nt.as_of?.shares)}`}>
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>指数组</th><th>类型</th><th className="num">份额(亿)</th><th className="num">估算市值(亿)</th>
                <th className="num">5日净申购</th><th className="num">20日净申购</th><th className="num">60日净申购</th>
                <th className="num">份额变化</th><th className="num">ETF 数</th>
              </tr>
            </thead>
            <tbody>
              {(nt.groups || []).map((g: any) => (
                <tr key={g.group}>
                  <td className="strong">{g.group}</td>
                  <td><Badge tone={g.kind === 'broad' ? 'accent' : 'copper'}>{g.kind === 'broad' ? '宽基' : g.kind || '其他'}</Badge></td>
                  <td className="num">{fmtNum(g.shares_yi, 1)}</td>
                  <td className="num">{fmtNum(g.value_yi, 1)}</td>
                  <td className="num">{fmtSigned(g.net_5d_yi, 1)}</td>
                  <td className="num">{fmtSigned(g.net_20d_yi, 1)}</td>
                  <td className="num">{fmtSigned(g.net_60d_yi, 1)}</td>
                  <td className="num">{g.chg_pct != null ? `${fmtSigned(g.chg_pct, 1)}%` : '—'}</td>
                  <td className="num">{g.etf_count ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="small muted" style={{ marginTop: 8 }}>
          份额来自交易所日频披露；净申购 = 份额变化 × 收盘价（近似，不剔除其他资金）。该视图仅作参考，不改变核心权益预算。
        </div>
        {(nt.index_aggregates || []).length > 0 && (
          <details style={{ marginTop: 12 }}>
            <summary className="small muted" style={{ cursor: 'pointer' }}>
              全市场同指数 ETF 聚合（最新截面，{nt.index_aggregates.length} 个指数）
            </summary>
            <div className="table-wrap" style={{ marginTop: 8 }}>
              <table className="table compact">
                <thead>
                  <tr>
                    <th>指数</th><th className="num">全市场 ETF 数</th><th className="num">最新份额(亿份)</th>
                    <th className="num">最新金额(亿元)</th><th className="num">5日份额变化</th>
                    <th className="num">20日份额变化</th><th className="num">60日份额变化</th>
                    <th className="num">今日净申购估算</th><th className="num">覆盖度</th>
                  </tr>
                </thead>
                <tbody>
                  {nt.index_aggregates.map((row: any) => (
                    <tr key={row.index}>
                      <td className="strong">{row.index}</td>
                      <td className="num">{row.etf_count ?? '—'}</td>
                      <td className="num">{fmtNum(row.shares_yi, 1)}</td>
                      <td className="num">{fmtNum(row.value_yi, 1)}</td>
                      <td className="num">{fmtSigned(row.d_shares_5_yi, 1)}</td>
                      <td className="num">{fmtSigned(row.d_shares_20_yi, 1)}</td>
                      <td className="num">{fmtSigned(row.d_shares_60_yi, 1)}</td>
                      <td className="num">{fmtSigned(row.net_today_yi, 1)}</td>
                      <td className="num">{row.coverage_pct != null ? `${fmtNum(row.coverage_pct, 1)}%` : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="small muted" style={{ marginTop: 6 }}>
              全市场口径：份额取沪深交易所日频披露（本库自 2026-01-05 起采集），跟踪标的按基金概况匹配，剔除增强/联接/LOF；价格仅采集最近交易日快照，因此该表只展示最新截面；配置池趋势图则使用 2023-01 以来的完整日频份额与收盘价。仅作市场资金面参考，不改变核心配置。
            </div>
          </details>
        )}
      </Card>
    </div>
  )
}

function FundIndustryPanel() {
  const [data, setData] = useState<any>(null)
  const [err, setErr] = useState('')
  const [indWindow, setIndWindow] = useState(0)

  useEffect(() => {
    api('/api/industry-position').then(setData).catch((e) => setErr(e.message || '加载失败'))
  }, [])

  const indTrend = useMemo(() => {
    const trend = data?.trend || []
    return indWindow > 0 ? trend.slice(-indWindow) : trend
  }, [data, indWindow])

  const barOption = useMemo(() => {
    const rows = (data?.latest?.rows || []).slice(0, 14)
    return {
      grid: { left: 86, right: 36, top: 12, bottom: 28 },
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      xAxis: { type: 'value', axisLabel: { fontSize: 10, color: '#756f62' }, splitLine: { lineStyle: { color: '#eee7da' } } },
      yAxis: { type: 'category', inverse: true, data: rows.map((r: any) => r.name), axisLabel: { fontSize: 11, color: '#2f3a48' } },
      series: [
        {
          name: '配置占比',
          type: 'bar',
          data: rows.map((r: any) => r.weight_pct),
          barWidth: 11,
          itemStyle: { color: '#0e6a5c', borderRadius: [0, 4, 4, 0] },
          label: { show: true, position: 'right', fontSize: 10, color: '#756f62', formatter: (p: any) => `${Number(p.value).toFixed(1)}%` },
        },
      ],
    }
  }, [data])

  const indOption = useMemo(() => {
    const rows = data?.latest?.rows || []
    const top = rows.slice(0, 8)
    const topCodes = new Set(top.map((r: any) => r.code))
    const palette = ['#0e6a5c', '#b9652a', '#3d7ea6', '#8b5fbf', '#c49a3a', '#4e9a9a', '#b03a32', '#6e7f8f']
    const series: any[] = top.map((row: any, i: number) => ({
      name: row.name || row.code,
      type: 'line',
      showSymbol: true,
      symbolSize: 5,
      connectNulls: false,
      data: indTrend.map((t: any) => t.series?.[row.code] ?? null),
      lineStyle: { width: 2, color: palette[i % palette.length] },
      itemStyle: { color: palette[i % palette.length] },
      endLabel: { show: true, color: palette[i % palette.length], fontSize: 10, formatter: '{a}' },
    }))
    const rest = rows.filter((r: any) => !topCodes.has(r.code))
    if (rest.length) {
      series.push({
        name: `其他（${rest.length} 个行业）`,
        type: 'line',
        showSymbol: false,
        connectNulls: false,
        data: indTrend.map((t: any) =>
          rest.reduce((sum: number, r: any) => {
            const v = t.series?.[r.code]
            return sum + (v == null ? 0 : Number(v))
          }, 0),
        ),
        lineStyle: { width: 1.5, type: 'dashed', color: '#8f897c' },
        itemStyle: { color: '#8f897c' },
      })
    }
    // 样本期（2014–2024 滚动头部样本）与全量期（2025 起全部主动权益）不是同一批基金：
    // 在切换处画分界线并标注，避免把“样本切换”读成机构配置水平跳变。
    const firstFull = indTrend.find((t: any) => t.scope === 'full')
    const hasSample = indTrend.some((t: any) => t.scope === 'sample')
    if (series.length && hasSample && firstFull) {
      series[0].markLine = {
        symbol: 'none',
        silent: true,
        lineStyle: { color: '#8f897c', type: 'dashed', width: 1 },
        label: { formatter: '全量口径', color: '#756f62', fontSize: 10, position: 'insideEndTop' },
        data: [{ xAxis: firstFull.period }],
      }
    }
    return {
      grid: { left: 56, right: 96, top: 48, bottom: 32 },
      tooltip: {
        trigger: 'axis',
        valueFormatter: (v: any) => (v == null ? '—' : `${Number(v).toFixed(2)}%`),
      },
      legend: { top: 0, type: 'scroll', textStyle: { fontSize: 11, color: '#756f62' } },
      xAxis: {
        type: 'category',
        data: indTrend.map((t: any) => t.period),
        boundaryGap: false,
        axisLabel: { fontSize: 10, color: '#756f62', formatter: (v: string) => v.slice(2, 7) },
      },
      yAxis: {
        type: 'value',
        name: '占净值比 %',
        scale: false,
        nameTextStyle: { fontSize: 10, color: '#756f62' },
        axisLabel: { fontSize: 10, color: '#756f62', formatter: (v: number) => `${v}%` },
        splitLine: { lineStyle: { color: '#eee7da' } },
      },
      series,
    }
  }, [indTrend, data])

  if (err) return <ErrorBox message={err} />
  if (!data) return <Loading text="正在加载主动基金行业配置…" />
  const latest = data.latest || {}
  const rows = latest.rows || []
  const bench = data.benchmark || {}
  const scopeLabel = latest.scope === 'full' ? '半年报全量' : latest.scope === 'top10' ? '季报前十大' : (latest.scope || '—')
  const crowdTone = (v: any) => (v == null ? 'muted' : Number(v) >= 2 ? 'bad' : Number(v) >= 1.2 ? 'warn' : 'good')

  return (
    <div className="stack">
      <div className="info-box">
        主动权益基金（偏股混合 / 灵活配置 / 普通股票）行业配置：半年报/年报为全量口径，季报前十大为近似口径并标注；仅作机构行为背景展示，不进入核心配置。
      </div>
      <div className="grid grid-4">
        <Stat label="最新报告期" value={fmtDate(latest.period)} sub={`可用日 ${fmtDate(latest.available_date)} · 距今 ${latest.age_days ?? '—'} 天`} />
        <Stat label="覆盖基金" value={latest.fund_count ?? '—'} sub={`规模 ${fmtNum(latest.nav_yi, 0)} 亿`} />
        <Stat label="口径" value={scopeLabel} sub={`覆盖率 ${fmtNum(latest.coverage_pct, 1)}%`} />
        <Stat
          label="样本期数"
          value={data.stored_periods ?? '—'}
          sub={`全量 ${data.stored_periods ?? '—'} 期 · 长历史滚动样本 ${data.stored_sample_periods ?? data.history_scope?.periods ?? 0} 期（2014–2024 聚合）`}
        />
      </div>

      {indTrend.length > 1 && (
        <Card
          title="各行业配置趋势"
          subtitle={`${indTrend[0].period} ~ ${indTrend[indTrend.length - 1].period} · 最新前 8 大行业 + 其他；样本期为滚动头部样本，2025 起为半年报全量口径`}
          actions={
            <div className="row">
              {([
                [0, '全部期数'],
                [12, '近 12 期'],
                [6, '近 6 期'],
              ] as const).map(([value, label]) => (
                <button key={value} className={`btn btn-sm ${indWindow === value ? 'btn-primary' : ''}`} onClick={() => setIndWindow(value)}>{label}</button>
              ))}
            </div>
          }
        >
          <div className="stack" style={{ gap: 10 }}>
            {data.history_scope?.note && (
              <div className="warn-box">
                2014–2024 为长历史滚动样本（每期按当期净资产取头部基金，{data.history_scope.periods} 期；跨期比较看占比与覆盖率，不用金额直接相减）：{data.history_scope.note}
              </div>
            )}
            <EChart option={indOption} height={350} />
            <div className="small muted">
              口径说明：占比为各期资产加权（样本期为样本内加权）；灰色虚线为“其他”行业合计；虚线分界线左侧为样本口径、右侧为全量口径，两者不可直接当成同一水平跳变。
            </div>
            <details>
              <summary className="small muted" style={{ cursor: 'pointer' }}>查看各期占比与持仓金额（近 {indTrend.length} 期）</summary>
              <div className="table-wrap" style={{ marginTop: 8, maxHeight: 420, overflow: 'auto' }}>
                <table className="table compact">
                  <thead>
                    <tr>
                      <th>行业</th>
                      {indTrend.map((t: any) => (
                        <th key={t.period} className="num">
                          {String(t.period).slice(2, 7)}
                          <div className="small muted" style={{ fontWeight: 400 }}>
                            {t.scope === 'sample' ? '样本' : '全量'}{t.coverage_pct != null ? ` ${fmtNum(t.coverage_pct, 0)}%` : ''}
                          </div>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r: any) => (
                      <tr key={r.code}>
                        <td className="strong">{r.name}</td>
                        {indTrend.map((t: any) => (
                          <td key={t.period} className="num">
                            {fmtNum(t.series?.[r.code], 2)}
                            <div className="small muted">{t.values?.[r.code] != null ? `${fmtNum(t.values[r.code], 0)}亿` : '—'}</div>
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          </div>
        </Card>
      )}

      <div className="grid grid-main">
        <Card title="机构配置最高行业 Top 14" subtitle={`${fmtDate(latest.period)} · 占主动权益基金净值比`}>
          {rows.length ? <EChart option={barOption} height={360} /> : <div className="small muted">{data.empty_reason || '暂无数据'}</div>}
        </Card>
        <Card title="拥挤度与超配概览" subtitle="拥挤度 = 配置占比（A 股口径归一）÷ 中证全指行业市值权重；1x 为持平，越高越拥挤">
          <div className="table-wrap" style={{ maxHeight: 360, overflowY: 'auto' }}>
            <table className="table compact">
              <thead>
                <tr>
                  <th>行业</th><th className="num">配置%</th><th className="num">基准%</th><th className="num">超配pp</th>
                  <th className="num">拥挤度</th><th className="num">历史分位</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r: any) => (
                  <tr key={r.code}>
                    <td className="strong">{r.name}</td>
                    <td className="num">{fmtNum(r.weight_pct, 2)}</td>
                    <td className="num">{r.benchmark_pct == null ? '—' : fmtNum(r.benchmark_pct, 2)}</td>
                    <td className="num">{r.over_pp == null ? '—' : fmtSigned(r.over_pp, 2)}</td>
                    <td className="num">{r.crowding == null ? '—' : <Badge tone={crowdTone(r.crowding)}>{fmtNum(r.crowding, 2)}x</Badge>}</td>
                    <td className="num">{r.pct_rank == null ? '—' : `${fmtNum(r.pct_rank, 0)}%`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            {bench.as_of
              ? `基准：中证全指 ${fmtDate(bench.as_of)} 申万一级市值权重（覆盖 ${bench.covered_industries ?? '—'} 个行业，A 股口径合计 ${fmtNum(bench.a_share_total_pct, 1)}%）。${bench.note || ''}`
              : '尚未抓取行业基准权重：拥挤度需要「配置占比 ÷ 中证全指市值权重」，可刷新资金面补齐。'}
          </div>
        </Card>
      </div>

      <Card title="行业配置明细" subtitle={`${fmtDate(latest.period)} · 全部 ${rows.length} 个行业；按配置占比降序`}>
        <div className="table-wrap">
          <table className="table compact">
            <thead>
              <tr>
                <th>行业</th><th className="num">配置%</th><th className="num">基准%</th><th className="num">超配pp</th>
                <th className="num">拥挤度</th><th className="num">历史分位</th><th className="num">环比pp</th>
                <th className="num">持仓金额(亿)</th><th className="num">持仓基金数</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r: any) => (
                <tr key={r.code}>
                  <td className="strong">{r.name}</td>
                  <td className="num">{fmtNum(r.weight_pct, 2)}</td>
                  <td className="num">{r.benchmark_pct == null ? '—' : fmtNum(r.benchmark_pct, 2)}</td>
                  <td className="num">{r.over_pp == null ? '—' : fmtSigned(r.over_pp, 2)}</td>
                  <td className="num">{r.crowding == null ? '—' : <span title="配置占比 ÷ 中证全指行业市值权重"><Badge tone={crowdTone(r.crowding)}>{fmtNum(r.crowding, 2)}x</Badge></span>}</td>
                  <td className="num">{r.pct_rank == null ? '—' : `${fmtNum(r.pct_rank, 0)}%`}</td>
                  <td className="num">{r.delta_pp == null ? '—' : fmtSigned(r.delta_pp, 2)}</td>
                  <td className="num">{fmtNum(r.value_yi, 0)}</td>
                  <td className="num">{r.fund_count ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
      {data.note && <div className="small muted">{data.note}</div>}
    </div>
  )
}

export default function ResearchPage() {
  const [tab, setTab] = useState('advisory')
  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <div className="eyebrow">RESEARCH & FLOWS</div>
          <h1>研究与资金面</h1>
          <p className="sub">建议层、资金面与主动基金研究只做展示与参考，不改变核心权重、不生成核心订单、不进入核心回测。</p>
        </div>
      </div>
      <Tabs
        tabs={[
          { id: 'advisory', label: '行业 / 风格建议层' },
          { id: 'flows', label: '资金面：两融 · ETF · 基金仓位' },
          { id: 'industry', label: '主动基金行业配置' },
        ]}
        active={tab}
        onChange={setTab}
      />
      {tab === 'advisory' && <AdvisoryPanel />}
      {tab === 'flows' && <FlowsPanel />}
      {tab === 'industry' && <FundIndustryPanel />}
    </div>
  )
}
