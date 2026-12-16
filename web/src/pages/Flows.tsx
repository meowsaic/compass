import { useMemo, useState } from 'react'
import { api, fmt, pct, shortDate, signed, SNAPSHOT, type ConfirmedHoldingsSummary, type FlowsPayload, type ShareFlowProxySummary } from '../api'
import { DataTable, Empty, ErrorBox, LineChart, Loading, Metric, PageHeader, Panel, Segmented, Status, usePolling, type ChartOption } from '../components'

const MARGIN_METRICS: Record<string, { label: string; unit: string; digits: number }> = {
  margin_balance: { label: '两融余额', unit: '亿元', digits: 0 },
  balance_ratio: { label: '占流通市值', unit: '%', digits: 2 },
  trade_amt_ratio: { label: '两融交易额占比', unit: '%', digits: 2 },
  avg_guarantee_ratio: { label: '维持担保比例', unit: '%', digits: 0 },
  investor_num: { label: '参与投资者', unit: '人', digits: 0 },
  fin_balance: { label: '融资余额', unit: '亿元', digits: 0 },
  loan_balance: { label: '融券余额', unit: '亿元', digits: 0 },
}

const MARGIN_EMPTY = {
  title: '暂无两融数据',
  detail: '尚未抓取两融数据；可点击“在线刷新资金面”或先运行数据更新。',
}

function signedPp(value: number | null | undefined, digits = 1) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—'
  return `${signed(value, digits)}pp`
}

export default function Flows() {
  const [range, setRange] = useState('3y')
  const [granularity, setGranularity] = useState('day')
  const [metric, setMetric] = useState('margin_balance')
  const [ntMode, setNtMode] = useState('shares')
  // 总量图回答“整体在不在扩张”，拆分图回答“是哪个宽基在贡献”；
  // 两者口径不同（合计为固定可比样本，分组按成员上市日起纳入），必须分开切换。
  const [ntView, setNtView] = useState('index')
  const [idxMetric, setIdxMetric] = useState('shares')
  const [showTable, setShowTable] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [notice, setNotice] = useState('')
  const { data, error, loading, reload } = usePolling(() => api.get<FlowsPayload>(`/api/flows?range=${range}&granularity=${granularity}`), [range, granularity])
  const margin = data?.margin || {}
  const nt = data?.national_team || {}
  const fp = data?.fund_position || {}
  const fpLatest = fp.latest || {}
  const fpTrend = fp.trend || []
  const fInd = data?.fund_industry || {}
  const { data: health, reload: reloadHealth } = usePolling(() => SNAPSHOT ? Promise.resolve(null) : api.get<any>('/api/source-health'), [])
  const [indScope, setIndScope] = useState('full')
  // 长历史与全量口径混在一条折线上，必须能切换窗口：默认看全部（含样本期），
  // 只看最近几期时样本与全量的水平差异不会占满图表。
  const [indWindow, setIndWindow] = useState(0)
  const indRows = indScope === 'full' ? (fInd.latest?.rows || []) : (fInd.top10?.rows || [])
  const indLatest = indScope === 'full' ? (fInd.latest || {}) : (fInd.top10 || {})
  const indPeriod = indScope === 'full' ? fInd.latest?.period : fInd.top10?.period
  const indFunds = indScope === 'full' ? fInd.latest?.fund_count : fInd.top10?.fund_count
  // 必须缓存引用：每次渲染都 slice 出新数组会让 indOption 的 useMemo 失效，
  // 图例选中状态随 setOption 重建被重置。
  const indTrend = useMemo(() => (fInd.trend || []).slice(-indWindow), [fInd.trend, indWindow])
  // 31 个行业一起画会互相遮挡：默认只画最新一期占比前 8 的行业，其余聚合成
  // “其他”。图例可点击单独开关，避免小行业被大行业压成贴地直线。
  const indOption = useMemo<ChartOption>(() => {
    const rows = fInd.latest?.rows || []
    const top = rows.slice(0, 8)
    const topCodes = new Set(top.map((r: any) => r.code))
    const palette = ['#d6a85f', '#5ea99b', '#7f9cc4', '#b07cc6', '#e0794f', '#7fb7c4', '#c4a47f', '#9c8fc4']
    const series: any[] = top.map((row: any, i: number) => ({
      name: row.name || row.code,
      type: 'line',
      showSymbol: true,
      symbolSize: 5,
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
        data: indTrend.map((t: any) => rest.reduce((sum: number, r: any) => sum + (Number(t.series?.[r.code]) || 0), 0)),
        lineStyle: { width: 1.5, type: 'dashed', color: '#64748b' },
        itemStyle: { color: '#64748b' },
      })
    }
    // 样本期（固定头部 500 只）与全量期（全部主动权益）不是同一批基金：
    // 在切换处画分界线并标注，避免把“样本切换”读成机构配置水平跳变。
    const firstFull = indTrend.find((t: any) => t.scope === 'full')
    const hasSample = indTrend.some((t: any) => t.scope === 'sample')
    if (series.length && hasSample && firstFull) {
      series[0].markLine = {
        symbol: 'none',
        silent: true,
        lineStyle: { color: '#64748b', type: 'dashed', width: 1 },
        label: { formatter: '全量口径', color: '#94a3b8', fontSize: 10, position: 'insideEndTop' },
        data: [{ xAxis: firstFull.period }],
      }
    }
    return {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', valueFormatter: (v: any) => v == null ? '—' : `${Number(v).toFixed(2)}%` },
      legend: { textStyle: { color: '#94a3b8' }, top: 0, type: 'scroll' },
      grid: { left: 56, right: 84, top: 48, bottom: 32 },
      xAxis: { type: 'category', data: indTrend.map((t: any) => t.period), boundaryGap: false, axisLine: { lineStyle: { color: '#334155' } }, axisLabel: { formatter: (v: string) => v.slice(2, 7) } },
      yAxis: { type: 'value', name: '占净值比 %', scale: false, splitLine: { lineStyle: { color: '#1e293b' } }, axisLabel: { formatter: (v: number) => `${v}%` } },
      series,
    }
  }, [indTrend, fInd.latest])
  const latest = margin.latest || {}
  const meta = MARGIN_METRICS[metric] || MARGIN_METRICS.margin_balance
  const trend = margin.trend || []
  const ntTrend = nt.trend || []

  const marginOption = useMemo<ChartOption>(() => ({
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis', valueFormatter: (v: any) => `${fmt(v, meta.digits)} ${meta.unit}` },
    grid: { left: 64, right: 24, top: 28, bottom: 38 },
    xAxis: { type: 'category', data: trend.map((r: any) => r.date), boundaryGap: false, axisLine: { lineStyle: { color: '#334155' } } },
    yAxis: { type: 'value', name: meta.unit, scale: true, splitLine: { lineStyle: { color: '#1e293b' } }, axisLabel: { formatter: (v: number) => v >= 10000 ? `${v / 10000}万` : String(v) } },
    series: [{ name: meta.label, type: 'line', data: trend.map((r: any) => r[metric]), showSymbol: false, connectNulls: false, lineStyle: { width: 2, color: '#5ea99b' }, areaStyle: { opacity: 0.08, color: '#5ea99b' } }],
  }), [trend, metric, meta])

  const ntOption = useMemo<ChartOption>(() => {
    const isShares = ntMode === 'shares'
    const isValue = ntMode === 'value'
    const isCum = ntMode === 'cumulative'
    const values = ntTrend.map((r: any) => isShares ? r.shares_yi : isValue ? r.value_yi : isCum ? r.cumulative_net_yi : r.net_yi)
    const series: any[] = [{
      name: isShares ? 'ETF 份额' : isValue ? '估算市值' : isCum ? '完整累计净申购' : '每期净申购估算',
      type: isShares || isValue || isCum ? 'line' : 'bar', data: values, showSymbol: false,
      lineStyle: { width: 2, color: '#d6a85f' }, itemStyle: { color: (p: any) => Number(p.value) >= 0 ? '#5ea99b' : '#c8756d' },
      areaStyle: isShares || isValue ? { opacity: 0.08, color: '#d6a85f' } : undefined,
    }]
    if (isCum) {
      // 已知累计只作参考虚线；主曲线必须保留未知期缺口，不能被它顶替。
      series.push({
        name: '已知累计（跳过未知期，非完整）', type: 'line', showSymbol: false,
        data: ntTrend.map((r: any) => r.known_cumulative_net_yi),
        lineStyle: { width: 1.5, type: 'dashed', color: '#94a3b8' },
      })
    }
    return {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', valueFormatter: (v: any) => `${signed(v, 1)} 亿${isShares ? '份' : '元'}` },
      grid: { left: 64, right: 24, top: 28, bottom: 38 },
      xAxis: { type: 'category', data: ntTrend.map((r: any) => r.date), axisLine: { lineStyle: { color: '#334155' } } },
      yAxis: { type: 'value', name: isShares ? '亿份' : '亿元', scale: true, splitLine: { lineStyle: { color: '#1e293b' } } },
      series,
    }
  }, [ntTrend, ntMode])

  const broadIndex = nt.broad_index_trend || {}
  const idxDates: string[] = broadIndex.dates || []
  const idxMeta: any[] = broadIndex.indexes || []
  const idxOption = useMemo<ChartOption>(() => {
    const metric = idxMetric === 'value' ? 'value' : 'shares'
    const unit = metric === 'value' ? '亿元' : '亿份'
    const palette = ['#d6a85f', '#5ea99b', '#7f9cc4', '#b07cc6', '#e0794f', '#7fb7c4', '#c4a47f', '#9c8fc4']
    const series: any[] = idxMeta.map((row: any, i: number) => ({
      name: row.index,
      type: 'line',
      showSymbol: false,
      // null 在 ECharts 中会断开折线：缺份额、缺价的期间必须留空，不能连成假平滑线。
      data: (broadIndex[metric] || {})[row.index] || [],
      lineStyle: { width: 2, color: palette[i % palette.length] },
      itemStyle: { color: palette[i % palette.length] },
    }))
    return {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', valueFormatter: (v: any) => v == null ? '—' : `${fmt(v, 1)} ${unit}` },
      legend: { textStyle: { color: '#94a3b8' }, top: 0, type: 'scroll' },
      grid: { left: 64, right: 28, top: 44, bottom: 38 },
      xAxis: { type: 'category', data: idxDates, boundaryGap: false, axisLine: { lineStyle: { color: '#334155' } } },
      yAxis: { type: 'value', name: unit, scale: true, splitLine: { lineStyle: { color: '#1e293b' } } },
      series,
    }
  }, [broadIndex, idxMeta, idxDates, idxMetric])
  const idxRows = useMemo(() => {
    const totalShares = idxMeta.reduce((sum: number, m: any) => sum + (Number(m.shares_yi) || 0), 0)
    return idxMeta.map((m: any) => ({
      ...m,
      share_pct: m.shares_yi != null && totalShares ? (m.shares_yi / totalShares) * 100 : null,
    }))
  }, [idxMeta])

  const fpOption = useMemo<ChartOption>(() => {
    const labels: string[] = (fp.types || []).map((t: any) => t.label)
    const palette = ['#d6a85f', '#7f9cc4', '#b07cc6']
    const series: any[] = [{
      name: '主动权益合计', type: 'line', showSymbol: true, symbolSize: 5,
      data: fpTrend.map((r: any) => r.stock_pct),
      lineStyle: { width: 2.5, color: '#5ea99b' }, itemStyle: { color: '#5ea99b' },
    }]
    labels.forEach((label, i) => series.push({
      name: label, type: 'line', showSymbol: false, data: fpTrend.map((r: any) => r.series?.[label]),
      lineStyle: { width: 1.5, color: palette[i % palette.length] }, itemStyle: { color: palette[i % palette.length] },
    }))
    return {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', valueFormatter: (v: any) => v == null ? '—' : `${Number(v).toFixed(2)}%` },
      legend: { textStyle: { color: '#94a3b8' }, top: 0 },
      grid: { left: 64, right: 24, top: 44, bottom: 38 },
      xAxis: { type: 'category', data: fpTrend.map((r: any) => r.period), boundaryGap: false, axisLine: { lineStyle: { color: '#334155' } } },
      yAxis: { type: 'value', name: '股票占净比 %', scale: true, splitLine: { lineStyle: { color: '#1e293b' } }, axisLabel: { formatter: (v: number) => `${v}%` } },
      series,
    }
  }, [fpTrend, fp.types])

  async function refreshFlows() {
    setRefreshing(true)
    setNotice('')
    try {
      const task = await api.post<any>('/api/tasks/flows')
      const poll = async () => {
        for (let i = 0; i < 1800; i++) {
          await new Promise(r => setTimeout(r, 1000))
          const current = await api.get<any>(`/api/tasks/${task.id}`)
          if (current.status === 'completed') { reload(); reloadHealth(); return }
          if (current.status === 'partial') {
            // partial 是终态：缓存可用但也必须让用户看到哪些源失败、哪些数字是旧的。
            await reload()
            reloadHealth()
            const failed = current.result?.failed || {}
            const detail = Object.entries(failed).map(([source, items]) => `${source}: ${Array.isArray(items) ? items.join('、') : items}`).join('；')
            setNotice(`${current.result?.message || '部分资金数据刷新失败'}${detail ? `（${detail}）` : ''}`)
            return
          }
          if (current.status === 'failed') throw new Error(current.error?.message || '刷新失败')
        }
        throw new Error('任务仍在运行，可稍后在任务中心查看')
      }
      await poll()
    } catch (e) { setNotice(`刷新失败：${e instanceof Error ? e.message : String(e)}`) } finally { setRefreshing(false) }
  }

  if (loading && !data) return <Loading />
  if (error) return <ErrorBox error={error} onRetry={reload} />
  const holderTotal = nt.holders_total || {}
  const etfTotal = nt.total || {}
  const broad = nt.broad || {}
  const confirmed: ConfirmedHoldingsSummary = nt.confirmed_holdings || { basis: 'report_period', is_confirmed_holding: true, etf_count: 0, periods: {}, oldest_period: null, mixed_periods: false }
  const proxy: ShareFlowProxySummary = nt.share_flow_proxy || { basis: 'daily_share_flow_proxy', is_confirmed_holding: false, scope: 'broad', scope_count: 0, configured_count: 0, monthly_flow: [] }
  const proxyAsOf = proxy.as_of || null
  const monthlyFlow = (proxy.monthly_flow || []).filter((row: any) => row && row.month)
  const monthlyKnown = monthlyFlow.filter((row: any) => row.net_yi != null)
  const latestMonthly = monthlyKnown[monthlyKnown.length - 1]
  const confirmedMixed = confirmed.mixed_periods ?? holderTotal.mixed_periods
  const confirmedOldest = confirmed.oldest_period ?? holderTotal.oldest_period
  const confirmedPeriods = confirmed.periods || holderTotal.periods || {}
  const periodSummary = Object.entries(confirmedPeriods).map(([period, count]) => `${period}: ${count} 只`).join(' · ')
  const proxyScope = proxy.scope || 'broad'
  const proxyScopeCount = proxy.scope_count ?? nt.broad?.etf_count ?? 0
  const proxyConfiguredCount = proxy.configured_count ?? nt.configured_count ?? 0
  const marginChange = margin.change || {}
  const marginYoy = margin.yoy || {}
  const balanceChange = marginChange.margin_balance || {}
  const guarantee = latest.avg_guarantee_ratio
  const guaranteeChange = marginChange.avg_guarantee_ratio || {}
  const guaranteeYoy = (marginYoy.avg_guarantee_ratio || {}) as { delta?: number | null; pct?: number | null; base_date?: string | null }
  return <>
    <PageHeader eyebrow="LIQUIDITY / 资金面" description="两融衡量杠杆交易温度；ETF 份额变化是全市场申赎近似，不等同于国家队买卖；主动权益基金仓位为季报口径，反映专业机构的股票配置意愿。" actions={!SNAPSHOT && <button className="button secondary" onClick={refreshFlows} disabled={refreshing}>{refreshing ? '刷新任务运行中…' : '在线刷新资金面'}</button>} />
    {SNAPSHOT && <div className="notice info">资金面为导出时的历史快照；时间区间、粒度和图表筛选仍可使用，但不会在线更新。</div>}
    {(data?.summary || []).length > 0 && <div className="range-summary" style={{ flexWrap: 'wrap' }}>
      {(data?.summary || []).map((s: any) => <span key={s.label}>{s.label} <b>{s.value}</b> <span className="muted">{s.note}</span></span>)}
    </div>}
    {notice && <div className="notice warn" role="status">{notice}</div>}
    <div className="metric-grid">
      <Metric label="两融余额" value={fmt(latest.margin_balance, 0)} unit="亿" note={`${margin.as_of || '—'} · 3年分位 ${fmt(margin.pct_3y?.margin_balance, 0)}%`} />
      <Metric label="占流通市值" value={fmt(latest.balance_ratio, 2)} unit="%" note={`历史分位 ${fmt(margin.pct_all?.balance_ratio, 0)}%`} />
      <Metric label="交易额占比" value={fmt(latest.trade_amt_ratio, 2)} unit="%" note="占 A 股成交额的近似比例" />
      <Metric label="宽基 ETF 份额" value={fmt(broad.shares_yi, 0)} unit="亿份" note={`截至 ${broad.as_of || nt.as_of?.shares || '—'} · ${broad.etf_count || 0} 只${broad.stale_count ? ` · ${broad.stale_count} 只数据陈旧` : ''}`} />
      <Metric label="已识别国家队持仓" value={holderTotal.value_yi == null ? '—' : fmt(holderTotal.value_yi, 0)} unit="亿元" note={`报告期 ${nt.as_of?.holders || '—'}${holderTotal.mixed_periods ? `（含较早报告期，最早 ${holderTotal.oldest_period}）` : ''} · 非实时`} tone="warn" />
      <Metric label="主动权益仓位" value={fmt(fpLatest.stock_pct, 1)} unit="%" note={`${fpLatest.period || '—'} 季报 · 环比 ${signedPp(fpLatest.delta_pp, 2)} · 净资产加权`} />
      <Metric label="维持担保比例" value={guarantee == null ? '—' : fmt(guarantee, 1)} unit={guarantee == null ? '' : '%'} note={!margin.as_of ? MARGIN_EMPTY.title : guarantee == null ? '数据源未提供 · 诚实空态' : `${margin.as_of} · 20日 ${signedPp(guaranteeChange['20d'], 1)}`} tone={guarantee == null ? 'warn' : 'default'} />
    </div>

    <div className="grid two-col">
      <Panel title="确认持仓 · 国家队 ETF（定期报告口径）" subtitle={`报告期 ${confirmed.report_period_as_of || confirmed.as_of || '—'} · 可用日 ${confirmed.available_as_of || '—'} · 覆盖 ${confirmed.etf_count ?? 0} 只`} actions={<Status tone="warn">is_confirmed_holding = {String(confirmed.is_confirmed_holding)}</Status>}>
        <div className="notice info">{confirmed.note || nt.data_basis?.confirmed_holdings?.note || '确认持仓来自基金定期报告前十大持有人，报告期与公告可用日分开，非实时仓位。'}</div>
        {confirmedMixed && <div className="notice warn">确认持仓包含多个报告期（{periodSummary}）；汇总为跨期合计，请按报告期表逐行查看，不做前值填充。</div>}
        <div className="definition-list">
          <div><span>口径 basis</span><b className="mono">{confirmed.basis}</b></div>
          <div><span>确认持仓标记</span><b>{String(confirmed.is_confirmed_holding)}</b></div>
          <div><span>最新报告期（数据截止）</span><b>{confirmed.report_period_as_of || confirmed.as_of || '—'}</b></div>
          <div><span>数据可用日</span><b>{confirmed.available_as_of || '—'}</b></div>
          <div><span>覆盖数量</span><b>{confirmed.etf_count ?? 0} 只{confirmedMixed ? ` · 含多报告期（最早 ${confirmedOldest}）` : ''}</b></div>
          <div><span>报告期分布</span><b>{periodSummary || '—'}</b></div>
          <div><span>识别持仓份额</span><b>{fmt(confirmed.shares_yi ?? holderTotal.shares_yi, 2)} 亿份</b></div>
          <div><span>估算市值（报告期份额 × 最新价）</span><b>{fmt(confirmed.value_yi ?? holderTotal.value_yi, 1)} 亿元</b></div>
          <div><span>已计价 / 缺价</span><b>{confirmed.priced_count ?? holderTotal.priced_count ?? 0} / {confirmed.missing_price_count ?? holderTotal.missing_price_count ?? 0} 只</b></div>
          <div><span>已知公告日记录</span><b>{confirmed.publish_date_known_count ?? 0} / {confirmed.etf_count ?? 0} 只</b></div>
        </div>
        {(nt.holders || []).length ? <div className="range-summary" style={{ flexWrap: 'wrap', marginTop: 12 }}>
          <span>确认持仓记录 <b>{(nt.holders || []).length}</b> 条</span>
          <span>市值 <b>{fmt(holderTotal.value_yi, 1)}</b> 亿元</span>
          <span>报告期缺失不做前值填充 · 非实时</span>
        </div> : <Empty title="暂无已到可用日的确认持仓" detail="仅展示公告日或法定披露截止日已到的前十大持有人记录；未公告报告期不会提前纳入。" />}
      </Panel>
      <Panel title="份额流代理 · ETF 份额（日频口径）" subtitle={`作用域 ${proxyScope} · 数据截止 ${proxyAsOf || '—'} · 覆盖 ${proxy.etf_count ?? 0} / ${proxyScopeCount} 只`} actions={<Status tone="info">is_confirmed_holding = {String(proxy.is_confirmed_holding)}</Status>}>
        <div className="notice warn">{proxy.note || nt.data_basis?.share_flow_proxy?.note || '日频份额变动只是资金流/流动性代理，不等于国家队确认持仓。'}</div>
        <div className="definition-list">
          <div><span>口径 basis</span><b className="mono">{proxy.basis}</b></div>
          <div><span>确认持仓标记</span><b>{String(proxy.is_confirmed_holding)}</b></div>
          <div><span>代理作用域</span><b>{proxyScope}（{proxy.scope_label || '宽基 ETF'}）</b></div>
          <div><span>数据截止日</span><b>{proxyAsOf || '—'}</b></div>
          <div><span>覆盖数量</span><b>{proxy.etf_count ?? 0} / {proxyScopeCount} 只（作用域 {proxyScope}；配置池总计 {proxyConfiguredCount} 只）</b></div>
          <div><span>价格覆盖</span><b>已计价 {proxy.priced_count ?? 0} · 缺价 {proxy.missing_price_count ?? 0} · 份额陈旧 {proxy.stale_count ?? 0}</b></div>
          <div><span>近 20 日净流入（代理）</span><b>{proxy.net_20d_yi == null ? '—' : `${signed(proxy.net_20d_yi, 1)} 亿元`} · 覆盖 {proxy.net_20d_coverage || '0/0'}</b></div>
          <div><span>最新月度净流入（代理）</span><b>{latestMonthly ? `${latestMonthly.month} · ${signed(latestMonthly.net_yi, 1)} 亿元` : '—'}</b></div>
          <div><span>代理份额 / 估算市值</span><b>{fmt(proxy.shares_yi, 1)} 亿份 / {fmt(proxy.value_yi, 0)} 亿元</b></div>
          <div><span>价格截至</span><b>{shortDate(nt.as_of?.prices)}</b></div>
        </div>
        {monthlyFlow.length ? <details className="table-details" open>
          <summary>月度净流入（展示最近 {Math.min(monthlyFlow.length, 6)} 期）</summary>
          <DataTable maxHeight={220} rows={[...monthlyFlow].slice(-6).reverse()} rowKey={(r: any) => r.month} columns={[
            { key: 'month', label: '月份' },
            { key: 'net_yi', label: '净流入(亿元)', align: 'right', render: (r: any) => signed(r.net_yi, 1) },
          ]} />
        </details> : <Empty title="暂无月度份额流代理" detail={nt.empty_reason === 'no_share_data' ? '尚未抓取 ETF 交易所份额数据；请点击“在线刷新资金面”。' : nt.empty_reason === 'no_broad_share_data' ? '尚无宽基（broad）ETF 份额数据；代理作用域不回退到行业/其他 ETF。' : '需要至少两个有效份额观测日才能估算净流入。'} />}
      </Panel>
    </div>

    <div className="toolbar wrap">
      <Segmented value={range} onChange={setRange} label="时间范围" options={[{ value: '1y', label: '1年' }, { value: '3y', label: '3年' }, { value: '5y', label: '5年' }, { value: 'all', label: '全部' }]} />
      <Segmented value={granularity} onChange={setGranularity} label="聚合粒度" options={[{ value: 'day', label: '日' }, { value: 'week', label: '周' }, { value: 'month', label: '月' }]} />
      <span className="muted">区间变化按所选粒度的期末值计算</span>
    </div>

    <Panel title="两融杠杆概览：余额变化、同比与维持担保比例" subtitle={`数据截止 ${margin.as_of || '—'} · 来源：东方财富 · 变化按最近有效交易日计算`}>
      {margin.as_of ? <>
        <div className="metric-grid compact four">
          <div className="mini-card">
            <span>两融余额</span>
            <b>{fmt(latest.margin_balance, 0)} 亿元</b>
            <small>5日 {signed(balanceChange['5d'], 0)} · 20日 {signed(balanceChange['20d'], 0)} · 60日 {signed(balanceChange['60d'], 0)} 亿元</small>
          </div>
          <div className="mini-card">
            <span>两融余额同比</span>
            <b>{marginYoy.margin_balance?.delta == null ? '—' : `${signed(marginYoy.margin_balance.delta, 0)} 亿元`}</b>
            <small>{marginYoy.margin_balance?.pct == null ? '历史不足一年或缺少基期，保持空态' : `${signed(marginYoy.margin_balance.pct, 1)}% · 基期 ${marginYoy.margin_balance.base_date || '—'}`}</small>
          </div>
          <div className="mini-card">
            <span>融资余额 / 融券余额</span>
            <b>{fmt(latest.fin_balance, 0)} / {fmt(latest.loan_balance, 0)} 亿元</b>
            <small>融资融券余额合计；占流通市值 {fmt(latest.balance_ratio, 2)}%</small>
          </div>
          <div className="mini-card">
            <span>维持担保比例</span>
            {guarantee == null ? <Status tone="warn">无数据</Status> : <b>{fmt(guarantee, 1)}%</b>}
            <small>{guarantee == null ? '数据源未提供 avg_guarantee_ratio，诚实空态' : `5日 ${signedPp(guaranteeChange['5d'], 1)} · 20日 ${signedPp(guaranteeChange['20d'], 1)} · 60日 ${signedPp(guaranteeChange['60d'], 1)} · 同比 ${signedPp(guaranteeYoy.delta, 1)} · 分位 ${fmt(margin.pct_all?.avg_guarantee_ratio, 0)}%`}</small>
          </div>
        </div>
        {guarantee == null && <div className="notice warn" style={{ marginTop: 12 }}>当前两融数据源未提供维持担保比例（avg_guarantee_ratio），本项保持空态，不用 0 或占位值替代。</div>}
      </> : <Empty title={MARGIN_EMPTY.title} detail={MARGIN_EMPTY.detail} />}
    </Panel>

    <Panel title="两融历史趋势" subtitle={`${margin.trend_start || '—'} → ${margin.trend_end || '—'} · 来源：东方财富 · 单位随指标切换`} actions={<select value={metric} onChange={e => setMetric(e.target.value)} aria-label="两融指标">{Object.entries(MARGIN_METRICS).map(([key, m]) => <option key={key} value={key}>{m.label}</option>)}</select>}>
      {trend.length ? <>
        <LineChart option={marginOption} ariaLabel={`${meta.label}历史趋势`} />
        <div className="range-summary">
          <span>区间变化 <Change value={margin.range_change?.[metric]} digits={meta.digits} suffix={` ${meta.unit}`} /></span>
          <span>最新 {fmt(latest[metric], meta.digits)} {meta.unit}</span>
          <button className="text-button" onClick={() => setShowTable(v => !v)}>{showTable ? '隐藏数值表' : '显示数值表'}</button>
        </div>
        {showTable && <DataTable maxHeight={320} rows={[...trend].reverse()} columns={[{ key: 'date', label: '期末日期' }, { key: metric, label: `${meta.label} (${meta.unit})`, align: 'right', render: (r: any) => fmt(r[metric], meta.digits) }]} />}
      </> : <Empty title={MARGIN_EMPTY.title} detail={MARGIN_EMPTY.detail} />}
    </Panel>

    <Panel title="宽基 ETF 份额与净申赎" subtitle={[`当前粒度：${granularity === 'day' ? '日' : granularity === 'week' ? '周' : '月'}`, ntView === 'index' ? `按配置池跟踪标的归并为 ${idxMeta.length} 个宽基` : nt.trend_basis, ntView === 'index' ? '' : nt.trend_note].filter(Boolean).join('；') || '固定可比样本'} actions={<>
      <Segmented value={ntView} onChange={setNtView} label="宽基视图" options={[{ value: 'index', label: '按宽基' }, { value: 'total', label: '全部合计' }]} />
      {ntView === 'index'
        ? <Segmented value={idxMetric} onChange={setIdxMetric} label="宽基指标" options={[{ value: 'shares', label: '份额' }, { value: 'value', label: '市值' }]} />
        : <Segmented value={ntMode} onChange={setNtMode} label="ETF 趋势指标" options={[{ value: 'shares', label: '份额存量' }, { value: 'value', label: '估算市值' }, { value: 'net', label: '每期净申购' }, { value: 'cumulative', label: '累计净申购' }]} />}
    </>}>
      {ntView === 'index' ? (
        idxDates.length ? <>
          <div className="notice info">{broadIndex.note}</div>
          <LineChart option={idxOption} ariaLabel="各宽基 ETF 份额与市值趋势" />
          <DataTable maxHeight={320} rows={idxRows} rowKey={(r: any) => r.index} columns={[
            { key: 'index', label: '宽基指数', sortable: true },
            { key: 'etf_count', label: '配置池只数', align: 'right', sortable: true },
            { key: 'shares_yi', label: '最新份额(亿份)', align: 'right', sortable: true, render: (r: any) => fmt(r.shares_yi, 1) },
            { key: 'share_pct', label: '份额占比', align: 'right', sortable: true, render: (r: any) => r.share_pct == null ? '—' : `${fmt(r.share_pct, 1)}%` },
            { key: 'value_yi', label: '最新市值(亿元)', align: 'right', sortable: true, render: (r: any) => fmt(r.value_yi, 0) },
            { key: 'start', label: '数据起点' },
          ]} />
          <div className="muted small" style={{ marginTop: 8 }}>份额与市值为各宽基在配置池内全部已上市 ETF 的合计；市值 = 份额 × 最新可得收盘价，是场内价格口径，不等于基金净资产。</div>
        </> : <Empty title="暂无宽基拆分" detail={broadIndex.note || '需要至少一个宽基 ETF 有份额数据；请刷新交易所份额数据。'} />
      ) : <>
        <div className="notice warn">净申购估算 = 相邻有效交易日份额变化 × 当日收盘价；包含所有持有人，不剔除其他机构。拆分/异常日不计入；缺价期间的金额保持未知、不按 0 累加。完整累计一旦遇到未知期即为空，“已知累计”只合计可计算期间，不是完整累计。</div>
        {ntTrend.length ? <><LineChart option={ntOption} ariaLabel="宽基 ETF 份额和净申购趋势" /><details className="table-details"><summary>查看 ETF 趋势数值表（最近 60 期）</summary><DataTable rows={[...ntTrend].reverse().slice(0, 60)} columns={[
          { key: 'date', label: '期末' }, { key: 'shares_yi', label: '份额(亿份)', align: 'right', render: (r: any) => fmt(r.shares_yi, 2) },
          { key: 'value_yi', label: '市值(亿元)', align: 'right', render: (r: any) => fmt(r.value_yi, 1) },
          { key: 'net_yi', label: '每期净申购(亿元)', align: 'right', render: (r: any) => signed(r.net_yi, 2) },
          { key: 'cumulative_net_yi', label: '完整累计(亿元)', align: 'right', render: (r: any) => signed(r.cumulative_net_yi, 2) },
          { key: 'known_cumulative_net_yi', label: '已知累计(非完整)', align: 'right', render: (r: any) => signed(r.known_cumulative_net_yi, 2) },
          { key: 'price_coverage', label: '有价/有份额', align: 'right', render: (r: any) => `${r.price_coverage ?? '—'}/${r.coverage ?? '—'}` },
        ]} /></details></> : <Empty title="暂无宽基 ETF 趋势" detail={nt.trend_note || '需要至少两个有效份额日期；请刷新交易所份额数据。'} />}
      </>}
    </Panel>

    <Panel title="宽基指数全市场聚合" subtitle={`份额取沪深交易所日频披露，按基金跟踪标的归并；覆盖率为白名单样本占全市场同指数份额比例。映射 ${nt.universe?.mapped_count ?? 0}/${nt.universe?.catalog_count ?? 0} 只，未识别跟踪标的 ${nt.universe?.tracking_missing ?? 0} 只，截至 ${nt.universe?.as_of || '—'}。`}>
      <div className="notice warn">口径为同一标的指数的全部被动 ETF，名称含“增强/增指/指增/联接”的产品不计入；当日净申购 = 各 ETF 最新一次份额变化 × 最新收盘价，仅统计份额已更新到最新日的产品，不是完整全市场资金流。市值为全市场份额 × 最近收盘价，任一成员价格缺失或停在 7 天前则整格置空，不用已计价部分冒充总量。</div>
      {(nt.index_aggregates || []).length ? <DataTable maxHeight={430} rows={nt.index_aggregates || []} rowKey={(r: any) => r.index} columns={[
        { key: 'index', label: '指数' },
        { key: 'etf_count', label: '全市场只数', align: 'right' },
        { key: 'shares_yi', label: '全市场份额(亿份)', align: 'right', render: (r: any) => fmt(r.shares_yi, 1) },
        { key: 'value_yi', label: '全市场市值(亿元)', align: 'right', render: (r: any) => fmt(r.value_yi, 0) },
        { key: 'd_shares_5_yi', label: '5日变化', align: 'right', render: (r: any) => signed(r.d_shares_5_yi, 1) },
        { key: 'd_shares_20_yi', label: '20日变化', align: 'right', render: (r: any) => signed(r.d_shares_20_yi, 1) },
        { key: 'd_shares_60_yi', label: '60日变化', align: 'right', render: (r: any) => signed(r.d_shares_60_yi, 1) },
        { key: 'net_today_yi', label: '当日净申购(亿)', align: 'right', render: (r: any) => signed(r.net_today_yi, 1) },
        { key: 'coverage_pct', label: '白名单覆盖', align: 'right', render: (r: any) => r.coverage_pct == null ? '—' : `${fmt(r.coverage_pct, 1)}%` },
        { key: 'stale_count', label: '份额滞后', align: 'right', render: (r: any) => r.stale_count ? <Status tone="warn">{r.stale_count} 只</Status> : <Status>完整</Status> },
      ]} /> : <Empty title="暂无全市场聚合" detail="点击上方在线刷新后会先建立 ETF 跟踪标的映射，再抓取交易所份额。" />}
    </Panel>

    <Panel title="主动权益基金仓位（季报）" subtitle={[
      fp.as_of ? `最新报告期 ${fp.as_of}` : '暂无数据',
      fpLatest.available_date ? `法定可用日 ${fpLatest.available_date}` : '',
      `已入库 ${fp.stored_funds ?? 0}/${fp.catalog_count ?? 0} 只`,
      `本期覆盖 ${fpLatest.fund_count ?? 0} 只`,
      fp.stored_periods ? `可用 ${fp.stored_periods} 期（${fp.stored_start} 起）` : '',
    ].filter(Boolean).join(' · ')}>
      <div className="notice warn">{fp.note || '季报口径：股票占净比按净资产加权；同一基金多份额只计一次。'}</div>
      {fpLatest.available_date && <div className="muted small" style={{ margin: '8px 0' }}>
        持仓截至 {fpLatest.period}（{fpLatest.age_days} 天前），法定披露截止 {fpLatest.available_date}；披露截止前的季报只含部分基金，不纳入最新一期与历史分位。
      </div>}
      {(fp.pending_periods || []).length > 0 && <div className="notice warn">
        {(fp.pending_periods as any[]).map((p: any) => `${p.period} 已入库 ${p.fund_count} 只，法定截止 ${p.available_date}`).join('；')}——未到截止日，样本只覆盖早披露的基金，暂不进入结论。
      </div>}
      {(fpLatest.anomaly_count ?? 0) > 0 && <div className="notice bad">已剔除 {fpLatest.anomaly_count} 只仓位异常（股票占净比超出 -20%~150%）的基金，未计入聚合。</div>}
      {(fpLatest.proxy_count ?? 0) > 0 && <div className="notice info">其中 {fpLatest.proxy_count} 只的股票仓位由同期半年报持仓反推（仓位页被限流时的降级口径），精度略低于披露值。</div>}
      {(fp.stored_funds ?? 0) < (fp.catalog_count ?? 0) && <div className="notice warn">数据源对高频访问有风控（返回 514/空页），首次全量需分批抓取：每次在线刷新推进一批（约 600 只、10 分钟以内），已入库数量会逐步提升。聚合结果按已入库样本计算，覆盖不足时仓位可能偏离全市场口径。</div>}
      {fpTrend.length ? <>
        <LineChart option={fpOption} ariaLabel="主动权益基金股票仓位趋势" />
        <div className="range-summary">
          <span>最新 {fmt(fpLatest.stock_pct, 2)}% <span className="muted">（等权 {fmt(fpLatest.simple_pct, 2)}%）</span></span>
          <span>环比 <Change value={fpLatest.delta_pp} digits={2} suffix="pp" /></span>
          <span>历史分位 {fmt(fpLatest.pct_rank, 1)}%</span>
          <span>净资产 {fmt(fpLatest.nav_yi, 0)} 亿元</span>
        </div>
        <DataTable maxHeight={320} rows={fpLatest.by_type || []} rowKey={(r: any) => r.type} columns={[
          { key: 'label', label: '基金类型' },
          { key: 'stock_pct', label: '加权仓位(%)', align: 'right', render: (r: any) => fmt(r.stock_pct, 2) },
          { key: 'simple_pct', label: '等权平均(%)', align: 'right', render: (r: any) => fmt(r.simple_pct, 2) },
          { key: 'delta_pp', label: '环比(pp)', align: 'right', render: (r: any) => signed(r.delta_pp, 2) },
          { key: 'fund_count', label: '样本数', align: 'right' },
          { key: 'weighted_count', label: '计入加权', align: 'right' },
          { key: 'nav_yi', label: '净资产(亿元)', align: 'right', render: (r: any) => fmt(r.nav_yi, 0) },
        ]} />
      </> : <Empty title="暂无仓位数据" detail="季报数据需要在线刷新一次；首次全量抓取约 5000 只基金。" />}
    </Panel>

    <Panel title="主动权益行业配置" subtitle={[
      indPeriod ? `${indPeriod} · ${indScope === 'full' ? '半年报全量持仓' : '季报前十大重仓股'}` : '暂无数据',
      indScope === 'full' && fInd.latest?.available_date ? `法定可用日 ${fInd.latest.available_date}` : '',
      indScope === 'top10' && fInd.top10?.available_date ? `法定可用日 ${fInd.top10.available_date}` : '',
      indFunds ? `${indFunds} 只基金` : '',
      indScope === 'full' && fInd.pair_count ? `环比按两期共同样本 ${fInd.pair_count} 只` : '',
      indScope === 'full' && fInd.stored_periods ? `可用 ${fInd.stored_periods} 期` : '',
      indScope === 'full' && fInd.history_scope?.periods
        ? `长历史滚动样本 ${fInd.history_scope.start?.slice(0, 7)}→${fInd.history_scope.end?.slice(0, 7)}（每期头部 ${fInd.history_scope.fund_count} 只）`
        : '',
      indScope === 'full' && fInd.benchmark?.as_of ? `基准 ${fInd.benchmark.as_of.slice(0, 7)}` : '',
    ].filter(Boolean).join(' · ')} actions={<>
      {indScope === 'full' && (fInd.trend || []).length > 1 && <select value={indWindow} onChange={e => setIndWindow(Number(e.target.value))} aria-label="行业配置趋势区间">
        <option value={0}>全部期数</option>
        <option value={20}>近 20 期</option>
        <option value={6}>近 6 期</option>
      </select>}
      <Segmented value={indScope} onChange={setIndScope} label="持仓口径" options={[{ value: 'full', label: '半年报全量' }, { value: 'top10', label: '季报前十大' }]} />
    </>}>
      <div className={`notice ${indScope === 'full' ? 'info' : 'warn'}`}>{fInd.note || '半年报披露全部持仓，季报只披露前十大重仓股，两种口径不能相互替代。'}{indScope === 'top10' ? ' 当前为前十大口径：实测覆盖净值中位约 47%（全量约 90%），占净值比不可与半年报并列；比较行业结构请用“归一占比”列——它是行业内金额占前十大持仓合计的比重，与全量的行业分布可近似对比。' : ''}</div>
      {indScope === 'top10' && fInd.top10?.superseded && <div className="notice warn">
        {fInd.top10.period} 的季报已被 {fInd.top10.superseded_by} 的全量口径取代，此处仅作历史参考；判断行业配置请以“半年报全量”为准。
      </div>}
      {indLatest.available_date && <div className="muted small" style={{ margin: '8px 0' }}>
        持仓截至 {indPeriod}（{indLatest.age_days} 天前），法定披露截止 {indLatest.available_date}：报告期与可用日相差 1-5 个月，越接近截止日样本越完整。
      </div>}
      {(fInd.pending_periods || []).length > 0 && <div className="notice warn">
        {(fInd.pending_periods as any[]).map((p: any) => `${p.period} 已入库 ${p.fund_count} 只，法定截止 ${p.available_date}`).join('；')}——披露未截止时样本只覆盖早披露的基金，规模与风格都不随机，暂不进入最新一期、环比与历史分位。
      </div>}
      {indScope === 'full' && fInd.history_scope?.note && <div className="notice warn">
        {fInd.history_scope.start?.slice(0, 7)}→{fInd.history_scope.end?.slice(0, 7)} 为长历史滚动样本（每期约 {fInd.history_scope.fund_count} 只{fInd.history_scope.coverage_pct ? `，覆盖当期 ${fInd.history_scope.coverage_pct}% 规模` : ''}）：{fInd.history_scope.note}
      </div>}
      {(fInd.latest?.anomaly_count ?? 0) > 0 && <div className="notice bad">已剔除 {fInd.latest.anomaly_count} 只行业占比之和超过 110% 的异常样本（持仓行重复或错位）。</div>}
      {indScope === 'full' && fInd.pair_note && <div className="notice warn">{fInd.pair_note}。</div>}
      {indScope === 'full' && indTrend.length > 1 && <>
        <LineChart option={indOption} ariaLabel="主动权益行业配置占比趋势" />
        <div className="muted" style={{ margin: '8px 0' }}>
          {fInd.benchmark?.as_of
            ? `基准：中证全指 ${fInd.benchmark.as_of} 的申万一级市值权重，A 股口径配置合计 ${fmt(fInd.benchmark.a_share_total_pct, 2)}%。${fInd.benchmark.note || ''}`
            : '尚未抓取行业基准权重：拥挤度需要“配置占比 ÷ 中证全指市值权重”，可在资金面点一次刷新补上。'}
        </div>
      </>}
      {indRows.length ? <DataTable maxHeight={520} rows={indRows} rowKey={(r: any) => r.code} columns={[
        { key: 'name', label: '申万一级行业', sortable: true },
        { key: 'weight_pct', label: '占净值比(%)', align: 'right', sortable: true, render: (r: any) => fmt(r.weight_pct, 2) },
        ...(indScope === 'top10' ? [{ key: 'normalized_pct', label: '归一占比(%)', align: 'right' as const, sortable: true, render: (r: any) => fmt(r.normalized_pct, 2) }] : []),
        { key: 'benchmark_pct', label: '基准权重(%)', align: 'right', sortable: true, render: (r: any) => r.benchmark_pct == null ? '—' : fmt(r.benchmark_pct, 2) },
        { key: 'over_pp', label: '超配(pp)', align: 'right', sortable: true, render: (r: any) => r.over_pp == null ? '—' : signed(r.over_pp, 2) },
        { key: 'crowding', label: '拥挤度', align: 'right', sortable: true, render: (r: any) => r.crowding == null ? '—' : `${fmt(r.crowding, 2)}x` },
        { key: 'pct_rank', label: '历史分位', align: 'right', sortable: true, render: (r: any) => r.pct_rank == null ? '—' : `${fmt(r.pct_rank, 0)}%` },
        { key: 'delta_pp', label: '环比(pp)', align: 'right', render: (r: any) => signed(r.delta_pp, 2) },
        { key: 'value_yi', label: '持仓金额(亿元)', align: 'right', render: (r: any) => fmt(r.value_yi, 0) },
        { key: 'fund_count', label: '持仓基金数', align: 'right' },
      ]} /> : <Empty title="暂无行业配置数据" detail="行业配置依赖基金目录与股票行业映射，需在线刷新一次；首次全量需分批抓取。" />}
      {indScope === 'full' && (fInd.trend || []).length > 1 && <details className="table-details">
        <summary>查看各期占比与金额（近 {indTrend.length} 期）</summary>
        <div className="muted" style={{ margin: '8px 0' }}>占比为各期资产加权（样本期为样本内加权），金额为各期该行业持仓市值（亿元）；各期样本数不同，跨期比较请看占比而非金额。</div>
        <DataTable maxHeight={420} rows={indRows} rowKey={(r: any) => r.code} columns={[
          { key: 'name', label: '行业', sortable: true },
          ...indTrend.map((t: any) => ({
            key: `p_${t.period}`,
            label: `${t.period.slice(2, 7)} (${t.fund_count}${t.scope === 'sample' ? ` 样本${t.coverage_pct ? ` ${t.coverage_pct}%` : ''}` : ''})`,
            align: 'right' as const,
            sortable: true,
            // 各期占比不在行对象上，必须显式给出取值方式，否则排序拿到的是 undefined。
            sortValue: (r: any) => t.series?.[r.code],
            render: (r: any) => fmt(t.series?.[r.code], 2),
          })),
          { key: 'value_yi', label: '金额(亿)', align: 'right' as const, sortable: true, render: (r: any) => fmt(r.value_yi, 0) },
        ]} />
      </details>}
    </Panel>

    <div className="grid two-one">
      <Panel title="分组规模与近 20 日流量" subtitle="近 N 日按各 ETF 最近 N 个有效观测求和；不是自然日累计。">
        <DataTable maxHeight={430} rows={nt.groups || []} rowKey={g => g.group} columns={[
          { key: 'group', label: '分组' }, { key: 'etf_count', label: '数量', align: 'right' },
          { key: 'shares_yi', label: '份额(亿)', align: 'right', render: (g: any) => fmt(g.shares_yi, 1) },
          { key: 'value_yi', label: '估算市值(亿)', align: 'right', render: (g: any) => fmt(g.value_yi, 1) },
          { key: 'net_5d_yi', label: '5日净申购', align: 'right', render: (g: any) => signed(g.net_5d_yi, 1) },
          { key: 'net_20d_yi', label: '20日', align: 'right', render: (g: any) => signed(g.net_20d_yi, 1) },
          { key: 'net_60d_yi', label: '60日', align: 'right', render: (g: any) => signed(g.net_60d_yi, 1) },
        ]} />
      </Panel>
      <Panel title="数据覆盖与口径">
        <div className="definition-list">
          <div><span>份额截至</span><b>{shortDate(nt.as_of?.shares)}</b></div>
          <div><span>价格截至</span><b>{shortDate(nt.as_of?.prices)}</b></div>
          <div><span>持有人报告期</span><b>{shortDate(nt.as_of?.holders)}</b></div>
          <div><span>配置池 / 已入库</span><b>{nt.configured_count || 0} / {etfTotal.etf_count || 0} 只</b></div>
          {(nt.missing_codes || []).length > 0 && <div><span>无数据代码</span><b>{(nt.missing_codes || []).join('、')}</b></div>}
          <div><span>已计价</span><b>{etfTotal.priced_count || 0} 只</b></div>
          <div><span>缺价未计价</span><b>{etfTotal.missing_price_count || 0} 只</b></div>
          <div><span>份额陈旧</span><b>{etfTotal.stale_count || 0} 只</b></div>
          <div><span>价格陈旧未计价</span><b>{etfTotal.stale_price_count || 0} 只</b></div>
          <div><span>拆分/异常观测</span><b>{nt.split_days || 0} 个</b></div>
        </div>
        <p className="muted small">“跟踪 ETF 总规模”= 配置池全部份额 × 最新收盘价；“已识别持仓”= 定期报告前十大持有人中名称匹配主体的份额 × 最新价。二者不能相加。</p>
      </Panel>
    </div>

    <Panel title="ETF 明细" subtitle="点击表头对应数据可横向滚动；金额单位为亿元。">
      <DataTable maxHeight={480} rows={nt.etfs || []} rowKey={e => e.code} columns={[
        { key: 'code', label: '代码' }, { key: 'name', label: '名称' }, { key: 'group', label: '分组' },
        { key: 'stale_count', label: '状态', render: (e: any) => e.stale_count ? <Status tone="warn">份额截至 {e.as_of}</Status> : e.stale_price_count ? <Status tone="warn">价格陈旧，未计价</Status> : <Status>完整</Status> },
        { key: 'shares_yi', label: '份额(亿份)', align: 'right', render: (e: any) => fmt(e.shares_yi, 2) },
        { key: 'close', label: '收盘价', align: 'right', render: (e: any) => fmt(e.close, 3) },
        { key: 'value_yi', label: '市值(亿)', align: 'right', render: (e: any) => fmt(e.value_yi, 1) },
        { key: 'net_5d_yi', label: '5日净申购', align: 'right', render: (e: any) => signed(e.net_5d_yi, 2) },
        { key: 'net_20d_yi', label: '20日', align: 'right', render: (e: any) => signed(e.net_20d_yi, 2) },
        { key: 'net_60d_yi', label: '60日', align: 'right', render: (e: any) => signed(e.net_60d_yi, 2) },
      ]} />
    </Panel>

    <Panel title="已识别持有人记录" subtitle="仅覆盖已披露的前十大持有人和名称匹配规则，可能遗漏未披露主体。">
      <DataTable maxHeight={460} rows={nt.holders || []} rowKey={h => `${h.code}-${h.period}`} columns={[
        { key: 'code', label: '代码' }, { key: 'name', label: '名称' }, { key: 'period', label: '报告期' },
        { key: 'nt_shares_yi', label: '识别份额(亿份)', align: 'right', render: (h: any) => fmt(h.nt_shares_yi, 2) },
        { key: 'value_yi', label: '对应市值(亿)', align: 'right', render: (h: any) => fmt(h.value_yi, 1) },
        { key: 'delta_yi', label: '较上期(亿份)', align: 'right', render: (h: any) => signed(h.delta_yi, 2) },
        { key: 'nt_pct', label: '占基金(%)', align: 'right', render: (h: any) => fmt(h.nt_pct, 2) },
        { key: 'etf_shares_yi', label: 'ETF总份额(亿份)', align: 'right', render: (h: any) => fmt(h.etf_shares_yi, 2) },
        { key: 'must_reduce', label: '校验', render: (h: any) => h.must_reduce ? <Status tone="warn">识别份额超过总份额</Status> : <Status>正常</Status> },
        { key: 'holders', label: '识别主体', width: 280 },
      ]} />
    </Panel>

    {!SNAPSHOT && <Panel title="数据源健康度" subtitle={health?.checked_at ? `最近一次抓取记录 ${String(health.checked_at).slice(0, 16)}` : '暂无抓取记录'}>
      {(health?.sources || []).length ? <DataTable maxHeight={320} rows={health.sources} rowKey={(r: any) => r.dataset} columns={[
        { key: 'dataset', label: '数据集' },
        { key: 'latest_date', label: '库内最新', render: (r: any) => r.latest_date || '—' },
        { key: 'last_status', label: '最近状态', render: (r: any) => <Status tone={String(r.last_status || '').startsWith('failed') ? 'bad' : 'good'}>{String(r.last_status || '—').slice(0, 12)}</Status> },
        { key: 'last_at', label: '最近时间', render: (r: any) => String(r.last_at || '—').slice(0, 16) },
        { key: 'checks', label: '检查次数', align: 'right' },
        { key: 'failed', label: '失败', align: 'right' },
        { key: 'fail_ratio', label: '失败率(%)', align: 'right', render: (r: any) => fmt(r.fail_ratio, 1) },
      ]} /> : <Empty title="暂无抓取记录" detail="运行一次在线刷新后生成各数据源的抓取健康度。" />}
    </Panel>}
  </>
}

export function Change({ value, digits = 1, suffix = '' }: { value: number | null | undefined; digits?: number; suffix?: string }) {
  if (value === null || value === undefined) return <Status>区间不足</Status>
  return <span className={value > 0 ? 'positive' : value < 0 ? 'negative' : ''}>{signed(value, digits)}{suffix}</span>
}
