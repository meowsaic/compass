import { useMemo, useState } from 'react'
import { api, fmt, pct, shortDate, signed } from '../api'
import { DataTable, ErrorBox, LineChart, Loading, PageHeader, Panel, Segmented, usePolling, type ChartOption } from '../components'

export default function Allocation() {
  const { data, error, loading, reload } = usePolling(() => api.get<any>('/api/overview'), [])
  const [showRules, setShowRules] = useState('buckets')
  const analysis = data?.analysis || {}
  const cfg = usePolling(() => api.get<any>('/api/config'), [])
  const ind = usePolling(() => api.get<any>('/api/industry-position'), [])
  const indMap = useMemo(() => {
    const rows = ind.data?.latest?.rows || []
    return Object.fromEntries(rows.map((r: any) => [String(r.code), r]))
  }, [ind.data])
  const indPeriod = ind.data?.latest?.period
  const [erpRange, setErpRange] = useState('all')
  const erpRows = useMemo(() => {
    const raw = analysis.erp_history || []
    if (erpRange === 'all' || !raw.length) return raw
    const years = erpRange === '5y' ? 5 : 10
    const last = new Date(raw[raw.length - 1].date)
    last.setFullYear(last.getFullYear() - years)
    const cutoff = last.toISOString().slice(0, 10)
    return raw.filter((r: any) => r.date >= cutoff)
  }, [analysis.erp_history, erpRange])

  const option: ChartOption = {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis' },
    grid: { left: 52, right: 24, top: 24, bottom: 36 },
    // 早期是乐咕月频观测、2011-06 后是中证日频，点数密度相差 10 倍以上；
    // 用时间轴按真实时间比例绘制，避免 2005-2011 被压成一条窄缝。
    xAxis: { type: 'time', axisLine: { lineStyle: { color: '#334155' } } },
    yAxis: { type: 'value', name: 'ERP %', splitLine: { lineStyle: { color: '#1e293b' } } },
    series: [{ name: 'ERP', type: 'line', data: erpRows.map((r: any) => [r.date, r.erp]), showSymbol: false, sampling: 'lttb', lineStyle: { width: 2, color: '#d6a85f' }, areaStyle: { opacity: 0.08, color: '#d6a85f' } }],
  }
  if (loading && !data) return <Loading />
  if (error) return <ErrorBox error={error} onRetry={reload} />
  const buckets = analysis.buckets || []
  const instruments = analysis.instruments || []
  const raw = cfg.data?.config || {}
  return <>
    <PageHeader eyebrow="ALLOCATION / 配置" description="正式策略参数只读；本金和月结余在总览修改。" />
    <div className="notice info">ERP 当前 {fmt(analysis.erp, 2)}% → 权益 {pct(analysis.equity_target, 0)}。</div>
    <Panel title="ERP 历史" subtitle="沪深300 盈利收益率减 10Y 国债：2011-06 起为中证滚动 PE 日频，更早为乐咕静态 PE 月频观测。" actions={<Segmented value={erpRange} onChange={setErpRange} label="ERP 区间" options={[{ value: '5y', label: '近5年' }, { value: '10y', label: '近10年' }, { value: 'all', label: '全部' }]} />}>
      {erpRows.length ? <><LineChart option={option} ariaLabel="ERP 历史折线图" /><details className="table-details"><summary>查看 ERP 数值表（最近 60 期）</summary><DataTable rows={[...erpRows].reverse().slice(0, 60)} columns={[{ key: 'date', label: '日期' }, { key: 'erp', label: 'ERP %', align: 'right', render: (r: any) => fmt(r.erp, 3) }]} /></details></> : <p className="muted">暂无 ERP 历史产物，可在数据页运行本地重算。</p>}
    </Panel>
    <Panel title="桶配置与估值纪律" subtitle="base 为正式相对基准，base_adjusted 为极端估值调整后的基准，target 为当前权益/防御预算归一化结果。">
      <DataTable maxHeight={520} rows={buckets} rowKey={b => b.id} columns={[
        { key: 'name', label: '桶' }, { key: 'base_config', label: '正式基准', align: 'right', render: b => pct(b.base_config, 1) },
        { key: 'base_adjusted', label: '估值调整后', align: 'right', render: b => pct(b.base_adjusted, 1) },
        { key: 'target', label: '当前目标', align: 'right', render: b => <b>{pct(b.target, 1)}</b> },
        { key: 'valuation_score', label: '估值分', align: 'right' }, { key: 'certainty_score', label: '确定性', align: 'right' },
        { key: 'temperature', label: '温度' }, { key: 'delta_vs_base', label: '较基准', align: 'right', render: b => pct(b.delta_vs_base, 1, true) },
      ]} />
    </Panel>
    <Panel title="标的与首月计划" subtitle={`金额为按当前本金与月结余计算的计划值。机构配置为主动权益基金在对应申万一级行业的持仓占比${indPeriod ? `（${indPeriod} 半年报）` : ''}，仅作拥挤度参考，不改变权重。`}>
      <DataTable maxHeight={520} rows={instruments} rowKey={i => i.code} columns={[
        { key: 'code', label: '代码' }, { key: 'name', label: '名称' }, { key: 'bucket_name', label: '桶' },
        { key: 'weight_in_bucket', label: '桶内权重', align: 'right', render: i => pct(i.weight_in_bucket, 1) },
        { key: 'target_weight', label: '总资产权重', align: 'right', render: i => pct(i.target_weight, 2) },
        { key: 'first_month', label: '首月金额', align: 'right', render: i => fmt(i.first_month, 0) },
        { key: 'monthly_lump', label: '分批/月', align: 'right', render: i => fmt(i.monthly_lump, 0) },
        { key: 'monthly_new', label: '新增资金/月', align: 'right', render: i => fmt(i.monthly_new, 0) },
        { key: 'industry', label: '机构配置', align: 'right', render: (i: any) => {
          const ref = String(i.ref || '')
          const row = ref.startsWith('sw:') ? indMap[ref.slice(3)] : null
          return row
            ? <span title={`${row.name} · ${fmt(row.fund_count, 0)} 只基金持仓`}>{fmt(row.weight_pct, 1)}% <span className="muted">/ {signed(row.delta_pp, 1)}pp</span></span>
            : <span className="muted">—</span>
        } },
        { key: 'otc', label: '场外替代' },
      ]} />
    </Panel>
    <Panel title="正式规则原文" subtitle={`配置版本 ${raw.meta?.version || '—'} · 指纹 ${data?.config_hash || '—'}`} actions={<Segmented value={showRules} onChange={setShowRules} label="规则内容" options={[{ value: 'buckets', label: 'ERP 与红线' }, { value: 'sell', label: '卖出纪律' }, { value: 'raw', label: 'JSON' }]} />}>
      {showRules === 'buckets' && <DataTable rows={raw.rules?.erp_bands || []} rowKey={r => String(r[0])} columns={[{ key: 'threshold', label: 'ERP 阈值（%）', render: r => `≥ ${r[0]}` }, { key: 'weight', label: '权益仓位', render: r => pct(r[1], 0) }]} />}
      {showRules === 'sell' && <div className="advice-list">{(raw.rules?.sell_rules || []).map((r: string, i: number) => <div className="advice-item" key={i}><span>{String(i + 1).padStart(2, '0')}</span><p>{r}</p></div>)}</div>}
      {showRules === 'raw' && <details open><summary>config.json</summary><pre className="code-block">{JSON.stringify(raw, null, 2)}</pre></details>}
    </Panel>
  </>
}
