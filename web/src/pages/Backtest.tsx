import { useMemo, useState } from 'react'
import { api, fmt, pct, shortDate, SNAPSHOT } from '../api'
import { DataTable, Empty, ErrorBox, LineChart, Loading, Metric, PageHeader, Panel, Status, usePolling, type ChartOption } from '../components'

function metricRows(metrics: Record<string, any> = {}) {
  return Object.entries(metrics).map(([name, m]) => ({ name, ...m }))
}

export default function Backtest() {
  const { data, error, loading, reload } = usePolling(() => api.get<any>('/api/backtest'), [])
  const [running, setRunning] = useState(false)
  const [message, setMessage] = useState('')
  const bt = data?.backtest || {}
  const info = data?.info
  const currentHash = data?.config_hash
  const engineNow = data?.engine_version || info?.engine_version
  const staleConfig = Boolean(bt.config_hash && currentHash && bt.config_hash !== currentHash)
  const staleEngine = Boolean(bt.engine_version && engineNow && bt.engine_version !== engineNow)
  const choice = bt.choice
  const full = bt.full_metrics?.[choice] || {}
  const valid = bt.validation_metrics?.[choice] || {}
  const design = bt.design_metrics?.[choice] || {}
  const years = Object.entries(bt.yearly || {}).map(([year, value]) => ({ year, value: value as number })).sort((a, b) => b.year.localeCompare(a.year))
  const weekly = bt.weekly || {}
  const weeklyRows: any[] = weekly.returns || []
  const weeklyChart = useMemo(() => {
    let strategy = 1, bench = 1, hs300 = 1, peak = 1
    return weeklyRows.map((r: any) => {
      strategy *= 1 + Number(r['简版-季度'] ?? 0)
      bench *= 1 + Number(r['60/40'] ?? 0)
      hs300 *= 1 + Number(r['沪深300'] ?? 0)
      peak = Math.max(peak, strategy)
      return { date: r.date, strategy, bench, hs300, drawdown: (strategy / peak - 1) * 100 }
    })
  }, [weeklyRows])
  const weeklyMetrics = weekly.metrics?.['简版-季度'] || {}
  const weeklyMaxDrawdown = weeklyRows.length && Number.isFinite(weekly.max_drawdown) ? weekly.max_drawdown : null
  const weeklyValidationMaxDrawdown = useMemo(() => {
    const start = bt.validation_period?.[0]
    if (!start) return null
    const rows = weeklyRows.filter((r: any) => r.date >= start)
    if (rows.length < 2) return null
    let nav = 1, peak = 1, maxdd = 0
    // 首个周收盘作为验证期基线，避免把验证期开始前的部分周收益算进来。
    for (let i = 1; i < rows.length; i++) {
      nav *= 1 + Number(rows[i]['简版-季度'] ?? 0)
      peak = Math.max(peak, nav)
      maxdd = Math.min(maxdd, nav / peak - 1)
    }
    return maxdd
  }, [weeklyRows, bt.validation_period])
  const weeklyNavOption: ChartOption = useMemo(() => ({
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis' },
    legend: { data: ['策略', '60/40', '沪深300'], textStyle: { color: '#94a3b8' }, top: 0 },
    grid: { left: 56, right: 24, top: 38, bottom: 40 },
    xAxis: { type: 'category', data: weeklyChart.map(r => r.date), axisLine: { lineStyle: { color: '#334155' } }, axisLabel: { hideOverlap: true } },
    yAxis: { type: 'value', name: '净值', scale: true, splitLine: { lineStyle: { color: '#1e293b' } } },
    series: [
      { name: '策略', type: 'line', data: weeklyChart.map(r => r.strategy), showSymbol: false, lineStyle: { width: 2, color: '#d6a85f' }, areaStyle: { opacity: 0.06, color: '#d6a85f' } },
      { name: '60/40', type: 'line', data: weeklyChart.map(r => r.bench), showSymbol: false, lineStyle: { width: 1.6, color: '#5ea99b' } },
      { name: '沪深300', type: 'line', data: weeklyChart.map(r => r.hs300), showSymbol: false, lineStyle: { width: 1.6, color: '#94a3b8' } },
    ],
  }), [weeklyChart])
  const weeklyDrawdownOption: ChartOption = useMemo(() => ({
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis', valueFormatter: (v: any) => `${fmt(v, 2)}%` },
    grid: { left: 56, right: 24, top: 24, bottom: 36 },
    xAxis: { type: 'category', data: weeklyChart.map(r => r.date), axisLine: { lineStyle: { color: '#334155' } }, axisLabel: { hideOverlap: true } },
    yAxis: { type: 'value', name: '回撤 %', max: 0, splitLine: { lineStyle: { color: '#1e293b' } } },
    series: [{ name: '策略回撤', type: 'line', data: weeklyChart.map(r => r.drawdown), showSymbol: false, lineStyle: { width: 1.6, color: '#c8756d' }, areaStyle: { opacity: 0.12, color: '#c8756d' } }],
  }), [weeklyChart])

  async function runBacktest() {
    setRunning(true); setMessage('')
    try {
      const task = await api.post<any>('/api/tasks/backtest')
      for (let i = 0; i < 1800; i++) {
        await new Promise(r => setTimeout(r, 1000))
        const current = await api.get<any>(`/api/tasks/${task.id}`)
        setMessage(current.message || '回测运行中')
        if (current.status === 'completed') { reload(); return }
        if (current.status === 'failed') throw new Error(current.error?.message || '回测失败')
      }
    } catch (e) { setMessage(e instanceof Error ? e.message : String(e)) } finally { setRunning(false) }
  }
  if (loading && !data) return <Loading />
  if (error) return <ErrorBox error={error} onRetry={reload} />
  if (!choice) return <><PageHeader eyebrow="BACKTEST / 回测" description="回测需要完整的本地长历史面板。" /><Empty title="缺少回测产物" detail={SNAPSHOT ? '当前快照未包含回测结果。' : undefined} action={!SNAPSHOT && <button className="button primary" disabled={running} onClick={runBacktest}>{running ? '运行中…' : '运行主回测'}</button>} />{message && <p>{message}</p>}</>
  return <>
    <PageHeader eyebrow="BACKTEST / 回测研究" description="净费后月度回测，季度调仓；附周频净值与回撤曲线。" actions={!SNAPSHOT && <button className="button primary" disabled={running} onClick={runBacktest}>{running ? '回测运行中…' : '重新运行主回测'}</button>} />
    {SNAPSHOT && <div className="notice info">以下为已导出的历史回测产物，不能在静态快照中重新计算。</div>}
    {message && <div className="notice info">{message}</div>}
    <div className="notice warn">产物生成 {shortDate(bt.generated_at)} · 数据截至 {shortDate(bt.data_as_of)} · 配置 {bt.config_version} · 引擎 {bt.engine_version || info?.engine_version || '旧版本'}。</div>
    {staleConfig && <div className="notice warn">当前策略配置已变化：回测指纹 {String(bt.config_hash).slice(0, 12)} ≠ 当前 {String(currentHash).slice(0, 12)}。</div>}
    {staleEngine && <div className="notice warn">回测由旧引擎 {bt.engine_version} 生成，当前引擎 {engineNow}。</div>}
    <div className="metric-grid">
      <Metric label="全样本年化" value={pct(full.cagr, 2)} note={`${bt.start} → ${bt.end} · ${full.months || '—'} 个月`} />
      <Metric label={weeklyMaxDrawdown == null ? '最大回撤' : '最大回撤（周频）'} value={pct(weeklyMaxDrawdown ?? full.max_drawdown, 2)} note={weeklyMaxDrawdown == null ? '月末净值口径（旧产物无周频）' : `周频净值口径 · 月频 ${pct(full.max_drawdown, 2)} 对照`} tone="bad" />
      <Metric label="Sharpe" value={fmt(full.sharpe, 2)} note={`Calmar ${fmt(full.calmar, 2)}`} />
      <Metric label="验证期年化" value={pct(valid.cagr, 2)} note={`${bt.validation_period?.[0] || '—'} 起`} />
      <Metric label={weeklyValidationMaxDrawdown == null ? '验证期回撤' : '验证期回撤（周频）'} value={pct(weeklyValidationMaxDrawdown ?? valid.max_drawdown, 2)} note={weeklyValidationMaxDrawdown == null ? `Sharpe ${fmt(valid.sharpe, 2)} · 月频口径` : `Sharpe ${fmt(valid.sharpe, 2)} · 周频净值口径`} />
    </div>
    <Panel title="周频净值与回撤" subtitle={weeklyRows.length ? `${weekly.start} → ${weekly.end} · 周频年化 ${pct(weeklyMetrics.cagr, 2)} · 周频最大回撤 ${pct(weekly.max_drawdown, 2)} · ${weekly.note || ''}` : '当前回测产物没有周频曲线。'}>
      {weeklyRows.length ? <>
        <LineChart option={weeklyNavOption} ariaLabel="周频净值曲线" />
        <div style={{ height: 10 }} />
        <LineChart option={weeklyDrawdownOption} ariaLabel="周频回撤曲线" height={220} />
        <details className="table-details"><summary>查看周频净值数值表（最近 60 期）</summary><DataTable rows={[...weeklyChart].reverse().slice(0, 60)} rowKey={(r: any) => r.date} columns={[
          { key: 'date', label: '周频日期' },
          { key: 'strategy', label: '策略净值', align: 'right', render: (r: any) => fmt(r.strategy, 4) },
          { key: 'bench', label: '60/40', align: 'right', render: (r: any) => fmt(r.bench, 4) },
          { key: 'hs300', label: '沪深300', align: 'right', render: (r: any) => fmt(r.hs300, 4) },
          { key: 'drawdown', label: '策略回撤', align: 'right', render: (r: any) => pct(r.drawdown / 100, 2) },
        ]} /></details>
      </> : <div className="notice warn">旧产物没有周频数据。</div>}
    </Panel>
    <Panel title="分阶段与基准" subtitle="全部为同一净费后口径。">
      <DataTable rows={[...metricRows(bt.full_metrics).map(x => ({ ...x, period: '全样本' })), ...metricRows(bt.design_metrics).map(x => ({ ...x, period: '设计期' })), ...metricRows(bt.validation_metrics).map(x => ({ ...x, period: '验证期' }))]} rowKey={r => `${r.period}-${r.name}`} maxHeight={480} columns={[
        { key: 'period', label: '区间' }, { key: 'name', label: '组合/基准' },
        { key: 'cagr', label: '年化', align: 'right', render: (r: any) => pct(r.cagr, 2) },
        { key: 'max_drawdown', label: '最大回撤', align: 'right', render: (r: any) => pct(r.max_drawdown, 2) },
        { key: 'vol', label: '波动', align: 'right', render: (r: any) => pct(r.vol, 2) },
        { key: 'sharpe', label: 'Sharpe', align: 'right', render: (r: any) => fmt(r.sharpe, 2) },
        { key: 'calmar', label: 'Calmar', align: 'right', render: (r: any) => fmt(r.calmar, 2) },
      ]} />
    </Panel>
    <div className="grid two-one">
      <Panel title="年度收益" subtitle="策略主序列的自然年度收益；不足完整年度时按实际月份。"><DataTable rows={years} rowKey={y => y.year} columns={[{ key: 'year', label: '年度' }, { key: 'value', label: '收益率', align: 'right', render: (y: any) => <span className={y.value >= 0 ? 'positive' : 'negative'}>{pct(y.value, 2, true)}</span> }]} /></Panel>
      <Panel title="计算假设与覆盖">
        <div className="definition-list">
          <div><span>配置起点</span><b>{bt.params?.config_start || '—'}</b></div>
          <div><span>有效起点</span><b>{bt.start || '—'}</b></div>
          <div><span>交易成本</span><b>{bt.params?.cost_rate == null ? '未记录' : `${pct(bt.params.cost_rate, 2)} / 单边`}</b></div>
          <div><span>PE 来源</span><b>{bt.params?.pe_source || '—'}</b></div>
          <div><span>股息假设</span><b>{bt.params?.cs_dividend_yield || '—'}</b></div>
          <div><span>申万月数</span><b>{bt.data_coverage?.sw_months || '—'}</b></div>
          <div><span>缺失引用</span><b>{bt.data_coverage?.missing_refs?.join(', ') || '无'}</b></div>
          <div><span>数据指纹</span><b className="mono">{bt.data_fingerprint ? String(bt.data_fingerprint).slice(0, 12) : '—'}</b></div>
        </div>
        <details className="json-details"><summary>查看完整参数与数据覆盖</summary><pre>{JSON.stringify({ params: bt.params, data_coverage: bt.data_coverage, fees: bt.fees }, null, 2)}</pre></details>
      </Panel>
    </div>
    <Panel title="调仓频率与换手" subtitle="换手为双边绝对权重变化合计的均值。"><DataTable rows={Object.entries(bt.frequency || {}).map(([name, value]) => ({ name, ...(value as any) }))} rowKey={r => r.name} columns={[{ key: 'name', label: '频率' }, { key: 'cagr', label: '年化', align: 'right', render: (r: any) => pct(r.cagr, 2) }, { key: 'max_drawdown', label: '回撤', align: 'right', render: (r: any) => pct(r.max_drawdown, 2) }, { key: 'sharpe', label: 'Sharpe', align: 'right', render: (r: any) => fmt(r.sharpe, 2) }, { key: 'annual_turnover', label: '年换手', align: 'right', render: (r: any) => pct(r.annual_turnover, 1) }]} /></Panel>
    <Panel title="运行历史" subtitle="每次计算保留配置指纹、数据截止和产物版本。"><DataTable rows={data?.history || []} rowKey={h => h.id} columns={[{ key: 'id', label: '#' }, { key: 'generated_at', label: '生成时间' }, { key: 'data_as_of', label: '数据截至' }, { key: 'config_version', label: '配置' }, { key: 'config_hash', label: '指纹', render: (h: any) => <span className="mono">{String(h.config_hash || '—').slice(0, 12)}</span> }, { key: 'engine_version', label: '引擎' }]} /></Panel>
  </>
}
