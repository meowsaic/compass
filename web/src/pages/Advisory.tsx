import { useMemo, useState, type FormEvent } from 'react'
import { api, fmt, pct, shortDate, SNAPSHOT } from '../api'
import { DataTable, Empty, ErrorBox, Loading, Metric, PageHeader, Panel, Segmented, Status, usePolling } from '../components'

const SCOPE_TEXT = '只给研究建议，不占核心权重、不进核心回测、不生成订单'

const COMPONENT_KEYS = ['valuation', 'trend', 'relative_strength', 'flow']

function stanceTone(stance: unknown): 'good' | 'warn' | 'bad' | 'neutral' {
  if (stance === '关注') return 'good'
  if (stance === '暂不关注') return 'bad'
  if (stance === '数据不足') return 'warn'
  return 'neutral'
}

function statusText(status: unknown) {
  const key = String(status ?? '')
  const map: Record<string, string> = {
    ok: '可用',
    partial: '部分可用',
    missing: '缺失',
    insufficient_history: '历史不足',
    stale: '超龄',
  }
  return map[key] || key || '—'
}

function statusTone(status: unknown): 'good' | 'warn' | 'bad' | 'neutral' {
  if (status === 'ok') return 'good'
  if (status === 'partial' || status === 'insufficient_history' || status === 'stale') return 'warn'
  if (status === 'missing') return 'bad'
  return 'neutral'
}

function text(value: unknown, fallback = '—') {
  return value === null || value === undefined || value === '' ? fallback : String(value)
}

function messages(value: unknown): string {
  if (!Array.isArray(value)) return ''
  return value.map(item => String(item || '')).filter(Boolean).join('；')
}

function VehicleTable({ rows }: { rows: any[] }) {
  if (!rows.length) return <p className="muted">无替代 ETF。</p>
  return <DataTable responsiveCards rows={rows} rowKey={(row: any) => row.code} columns={[
    { key: 'code', label: '代码' },
    { key: 'name', label: '名称' },
    { key: 'market', label: '市场' },
    { key: 'tracking', label: '跟踪标的', width: 240 },
    { key: 'aum_yi', label: 'AUM（亿）', align: 'right', render: (row: any) => fmt(row.aum_yi, 2) },
    { key: 'fee_total_pct', label: '费率', align: 'right', render: (row: any) => row.fee_total_pct == null ? '—' : `${fmt(row.fee_total_pct, 2)}%` },
    { key: 'inception_date', label: '成立日', render: (row: any) => shortDate(row.inception_date) },
    { key: 'listed_days', label: '上市天数', align: 'right', render: (row: any) => text(row.listed_days) },
    { key: 'price', label: '最新价', align: 'right', render: (row: any) => fmt(row.price, 4) },
    { key: 'price_date', label: '价格日', render: (row: any) => shortDate(row.price_date) },
    { key: 'price_age_days', label: '价格年龄', align: 'right', render: (row: any) => `${text(row.price_age_days)} 天` },
    { key: 'liquidity_basis', label: '流动性口径', render: (row: any) => `${text(row.liquidity_basis)}${row.liquidity_verified ? '（已验证）' : '（未验证）'}` },
  ]} />
}

export default function Advisory() {
  const [asOfInput, setAsOfInput] = useState('')
  const [asOf, setAsOf] = useState('')
  const [group, setGroup] = useState('all')
  const [selectedId, setSelectedId] = useState('')
  const query = asOf ? `/api/advisory?as_of=${encodeURIComponent(asOf)}` : '/api/advisory'
  const { data, error, loading, reload } = usePolling(() => api.get<any>(query), [asOf])

  function applyAsOf(event: FormEvent) {
    event.preventDefault()
    setAsOf(asOfInput.trim())
  }

  const snapshot = data || {}
  const items: any[] = Array.isArray(snapshot.items) ? snapshot.items : []
  const summary = snapshot.summary || {}
  const pit = snapshot.pit || {}
  const warnings: string[] = Array.isArray(snapshot.warnings) ? snapshot.warnings : []
  const byGroup = summary.by_group || {}
  const groupOptions = useMemo(() => {
    const options = [{ value: 'all', label: `全部（${items.length}）` }]
    Object.entries(byGroup).forEach(([id, meta]: [string, any]) => {
      if (meta && Number(meta.total || 0) > 0) options.push({ value: id, label: `${text(meta.name, id)}（${meta.total}）` })
    })
    return options
  }, [byGroup, items.length])
  const filtered = useMemo(
    () => (group === 'all' ? items : items.filter(item => item?.exposure?.group === group)),
    [items, group],
  )
  const selected = filtered.find(item => item?.exposure?.id === selectedId) || items.find(item => item?.exposure?.id === selectedId) || null
  const selectedComponents = selected
    ? COMPONENT_KEYS.map(key => selected.components?.[key]).filter(Boolean)
    : []

  if (loading && !data) return <Loading />
  if (error) return <ErrorBox error={error} onRetry={reload} />

  return <>
    <div className="notice info" role="note">
      <b>{SCOPE_TEXT}</b>。本页仅基于本地公开数据给出研究建议，不产生订单、不占用核心权重、不进入核心回测；不构成投资建议。
    </div>
    <PageHeader
      eyebrow="ADVISORY / 研究建议"
      description="显式白名单内的 A 股场内权益 ETF（红利低波/价值、行业、主题）评分与选车；估值、趋势、相对强弱、资金流四项组件按固定权重合成。"
      actions={
        <form className="button-row" onSubmit={applyAsOf}>
          <input
            type="date"
            value={asOfInput}
            disabled={SNAPSHOT}
            onChange={event => setAsOfInput(event.target.value)}
            aria-label="建议日期 as_of"
          />
          <button className="button secondary" type="submit" disabled={SNAPSHOT}>应用日期</button>
          {asOf && !SNAPSHOT && <button className="button secondary" type="button" onClick={() => { setAsOf(''); setAsOfInput('') }}>恢复最新</button>}
        </form>
      }
    />

    {pit.universe_pit === false && <div className="notice warn">历史 as_of 使用当前 ETF 目录/概况/行情快照（universe_pit=false），车辆选择与价格年龄仅作诊断。</div>}
    {warnings.length > 0 && <div className="notice warn">
      <b>数据提示（{warnings.length}）</b>
      <div className="advice-list" style={{ marginTop: 8 }}>
        {warnings.map((item, index) => <div className="advice-item" key={index}><span>{String(index + 1).padStart(2, '0')}</span><p>{item}</p></div>)}
      </div>
    </div>}

    <div className="metric-grid">
      <Metric label="白名单标的" value={summary.total ?? items.length} note={`观察名单 ${summary.watch_only ?? 0} 只 · 数据日期 ${shortDate(pit.as_of || snapshot.as_of)}`} />
      <Metric label="关注" value={summary.attention ?? 0} note="score>=0.60 且 coverage>=0.75" tone="good" />
      <Metric label="观察" value={summary.observe ?? 0} note="其余满足覆盖率条件" />
      <Metric label="暂不关注" value={summary.not_now ?? 0} note="score<=0.40 且 coverage>=0.50" tone="bad" />
      <Metric label="数据不足" value={summary.insufficient ?? 0} note="coverage<0.50" tone="warn" />
    </div>

    <div className="panel">
      <div className="definition-list" style={{ marginTop: 0 }}>
        <div><span>范围声明</span><b>produces_orders={String(snapshot.scope?.produces_orders)} · affects_core_weight={String(snapshot.scope?.affects_core_weight)} · enters_core_backtest={String(snapshot.scope?.enters_core_backtest)}</b></div>
        <div><span>快照日期 / 生成时间</span><b>{text(snapshot.as_of)} · {text(snapshot.generated_at)}</b></div>
        <div><span>PIT</span><b>universe_pit={String(pit.universe_pit)} · 快照日 {shortDate(pit.universe_snapshot_date)} · 仅已走完月份 · 份额 date+1 可用</b></div>
        <div><span>策略版本 / 指纹</span><b>{text(snapshot.policy_version)} · <span className="mono">{text(snapshot.advisory_policy_fingerprint)}</span></b></div>
        <div><span>snapshot_id</span><b className="mono">{text(snapshot.snapshot_id)}</b></div>
      </div>
    </div>

    <Panel
      title="建议列表"
      subtitle="点击行展开组件明细与替代 ETF；缺失不插补、不重算分母，缺项记 0 分 0 覆盖。"
      actions={<Segmented label="分组筛选" value={group} onChange={setGroup} options={groupOptions} />}
    >
      {filtered.length ? (
        <DataTable
          responsiveCards
          rows={filtered}
          rowKey={(row: any) => row.exposure?.id}
          onRowClick={(row: any) => setSelectedId(row.exposure?.id || '')}
          columns={[
            { key: 'name', label: '暴露', render: (row: any) => <div><span>{text(row.exposure?.name, row.exposure?.id)}</span><span className="dataset-key">{text(row.exposure?.id)}{row.watch_only ? ' · 观察名单' : ''}</span></div> },
            { key: 'group', label: '分组', render: (row: any) => text(byGroup[row.exposure?.group]?.name, row.exposure?.group) },
            { key: 'stance', label: '结论', render: (row: any) => <Status tone={stanceTone(row.stance)}>{text(row.stance)}</Status> },
            { key: 'score', label: '综合得分', align: 'right', sortable: true, render: (row: any) => fmt(row.score, 2) },
            { key: 'coverage', label: '覆盖率', align: 'right', sortable: true, render: (row: any) => pct(row.coverage, 0) },
            { key: 'vehicle', label: '主选 ETF', render: (row: any) => row.vehicle?.primary ? `${row.vehicle.primary.code} ${row.vehicle.primary.name || ''}` : '—' },
            { key: 'aum', label: 'AUM（亿）', align: 'right', sortable: true, sortValue: (row: any) => row.vehicle?.primary?.aum_yi ?? null, render: (row: any) => fmt(row.vehicle?.primary?.aum_yi, 2) },
            { key: 'fee', label: '费率', align: 'right', render: (row: any) => row.vehicle?.primary?.fee_total_pct == null ? '—' : `${fmt(row.vehicle.primary.fee_total_pct, 2)}%` },
            { key: 'data_date', label: '数据日期', render: (row: any) => shortDate(row.data_date) },
            { key: 'flags', label: '标记', width: 240, render: (row: any) => (row.flags || []).join('、') || '—' },
          ]}
        />
      ) : <Empty title="暂无建议标的" detail="当前分组下没有白名单标的。" />}
    </Panel>

    {selected && (
      <Panel
        title={`组件明细 · ${text(selected.exposure?.name, selected.exposure?.id)}`}
        subtitle={`${text(selected.stance)} · 综合得分 ${fmt(selected.score, 3)} · 覆盖率 ${pct(selected.coverage, 0)} · 方向 ${text(selected.direction)}`}
        actions={<button className="button secondary" type="button" onClick={() => setSelectedId('')}>收起</button>}
      >
        <DataTable responsiveCards rows={selectedComponents} rowKey={(row: any) => row.key} columns={[
          { key: 'name', label: '组件', render: (row: any) => `${text(row.name)}（${text(row.key)}）` },
          { key: 'weight', label: '权重', align: 'right', render: (row: any) => pct(row.weight, 0) },
          { key: 'score', label: '得分', align: 'right', render: (row: any) => fmt(row.score, 3) },
          { key: 'coverage', label: '覆盖率', align: 'right', render: (row: any) => pct(row.coverage, 0) },
          { key: 'status', label: '状态', render: (row: any) => <Status tone={statusTone(row.status)}>{statusText(row.status)}</Status> },
          { key: 'data_date', label: '数据日期', render: (row: any) => shortDate(row.data_date) },
          { key: 'reasons', label: '理由 / 风险', width: 420, render: (row: any) => messages([...(row.reasons || []), ...(row.risks || [])]) || '—' },
        ]} />

        <div className="grid two-col" style={{ marginTop: 16, marginBottom: 0 }}>
          <div>
            <h3 className="section-heading">主选 ETF</h3>
            {selected.vehicle?.primary ? <VehicleTable rows={[selected.vehicle.primary]} /> : <p className="muted">无合格主选 ETF。</p>}
          </div>
          <div>
            <h3 className="section-heading">替代 ETF（{selected.vehicle?.alternatives?.length || 0}）</h3>
            <VehicleTable rows={selected.vehicle?.alternatives || []} />
          </div>
        </div>

        <div className="table-details">
          <div className="definition-list">
            <div><span>理由（固定顺序）</span><b>{(selected.reasons || []).join('；') || '—'}</b></div>
            <div><span>风险（固定顺序）</span><b>{(selected.risks || []).join('；') || '—'}</b></div>
            <div><span>标记 flags</span><b>{(selected.flags || []).join('、') || '—'}</b></div>
            <div><span>选车统计</span><b>候选 {text(selected.vehicle?.candidate_count)} · 合格 {text(selected.vehicle?.eligible_count)} · 淘汰 {text(selected.vehicle?.rejected_count)}（{JSON.stringify(selected.vehicle?.rejected_reason_counts || {})}）</b></div>
            <div><span>流动性口径</span><b>{text(selected.vehicle?.liquidity_basis)} · verified={String(selected.vehicle?.liquidity_verified)}</b></div>
          </div>
        </div>
      </Panel>
    )}
  </>
}
