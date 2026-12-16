import { useState, type FormEvent } from 'react'
import { api, fmt, pct, shortDate, SNAPSHOT } from '../api'
import { DataTable, Empty, ErrorBox, JsonDetails, Loading, Metric, PageHeader, Panel, Status, usePolling } from '../components'

const SIGNAL_LABELS: Record<string, string> = {
  odds: '赔率',
  erp: 'ERP',
  trend: '趋势',
  risk_state: '风险状态',
}

const SIGNAL_STATUS: Record<string, string> = {
  ok: '可用',
  missing: '缺失',
  insufficient_history: '历史不足',
  stale: '陈旧',
  error: '异常',
}

const GUARDRAIL_STATUS: Record<string, string> = {
  ok: '正常',
  triggered: '已触发',
  unavailable: '不可用',
}

const CASH_SOURCE: Record<string, string> = {
  current_balance_as_of: '当前余额（截至 as_of）',
  unavailable_historical_without_opening_cash: '历史缺期初现金，无法重建',
  provided_opening_cash: '显式期初现金 + 流水',
}

const TRADE_SOURCE: Record<string, string> = {
  market_calendar: '市场交易日历',
  fallback_weekday: '工作日回退',
}

function signalStatusText(value: unknown) {
  const key = String(value ?? '')
  return SIGNAL_STATUS[key] || (key || '—')
}

function signalTone(value: unknown): 'good' | 'warn' | 'bad' | 'neutral' {
  const key = String(value ?? '')
  if (key === 'ok') return 'good'
  if (key === 'insufficient_history' || key === 'stale') return 'warn'
  if (key === 'missing' || key === 'error') return 'bad'
  return 'neutral'
}

function guardrailTone(value: unknown): 'good' | 'warn' | 'bad' | 'neutral' {
  const key = String(value ?? '')
  if (key === 'ok') return 'good'
  if (key === 'unavailable') return 'warn'
  if (key === 'triggered') return 'bad'
  return 'neutral'
}

function asText(value: unknown, fallback = '—') {
  return value === null || value === undefined || value === '' ? fallback : String(value)
}

function messageList(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value
    .map(item => typeof item === 'string' ? item : String((item as any)?.message || ''))
    .filter(Boolean)
}

export default function Decision() {
  const [asOfInput, setAsOfInput] = useState('')
  const [asOf, setAsOf] = useState('')
  const query = asOf ? `/api/decision?as_of=${encodeURIComponent(asOf)}` : '/api/decision'
  const { data, error, loading, reload } = usePolling(() => api.get<any>(query), [asOf])

  function applyAsOf(event: FormEvent) {
    event.preventDefault()
    setAsOf(asOfInput.trim())
  }

  if (loading && !data) return <Loading />
  if (error) return <ErrorBox error={error} onRetry={reload} />

  const snapshot = data || {}
  const signals = snapshot.signals || {}
  const odds = signals.odds || {}
  const oddsIndicators = odds.indicators || []
  const signalRows = ['odds', 'erp', 'trend', 'risk_state'].map(key => ({ key, label: SIGNAL_LABELS[key], ...(signals[key] || {}) }))
  const alloc = snapshot.core_allocations || {}
  const buckets = alloc.buckets || {}
  const bucketRows = ['a_share_broad', 'overseas_broad', 'gold_commodity', 'defensive']
    .map(id => buckets[id])
    .filter(Boolean)
  const etfs = alloc.etfs || []
  const guardrail = snapshot.guardrail || {}
  const control = snapshot.guardrail_control || {}
  const reentry = snapshot.reentry || {}
  const cashBasis = snapshot.cash_basis || {}
  const portfolio = snapshot.portfolio || {}
  const confidence = snapshot.confidence || {}
  const orders = snapshot.orders || []
  const rebalance = snapshot.rebalance || {}
  const windowInfo = rebalance.window || {}
  const skipped = Array.isArray(snapshot.skipped) ? snapshot.skipped : (rebalance.skipped || [])
  const valuation = snapshot.valuation_incomplete || {}
  const dq = snapshot.data_quality || {}
  const qualityBlockers = dq.blockers || []
  const qualityWarnings = dq.warnings || []
  const qualityBlockingIssues = dq.blocking_issues || []
  const conflicts = snapshot.config_conflicts || []
  const conflictBlockers = conflicts.filter((item: any) => item.severity === 'blocker')
  const conflictWarnings = conflicts.filter((item: any) => item.severity === 'warning')

  const noOrderReasons: string[] = []
  if (!orders.length) {
    const push = (value: unknown) => {
      const text = asText(value, '')
      if (text && !noOrderReasons.includes(text)) noOrderReasons.push(text)
    }
    push(snapshot.orders_blocked_reason)
    push(rebalance.orders_blocked_reason)
    push(rebalance.blocked_reason || rebalance.buys_blocked_reason)
    push(snapshot.orders_skipped_reason)
    if (rebalance.in_rebalance_window === false) {
      push(`不在再平衡窗口（最近锚点 ${asText(windowInfo.nearest_anchor)}，窗口 ${asText(windowInfo.window_start)} ~ ${asText(windowInfo.window_end)}，窗口外仅允许风险递减卖出）`)
    }
    if (guardrail.new_buys_allowed === false) {
      push(`护栏动作 ${asText(guardrail.executed_action || guardrail.action, 'restrict_new_buys')}：${asText(guardrail.control_reason || guardrail.reason, '当前禁止新增买入')}`)
    }
    if (Number(alloc.total_assets || 0) <= 0 && Number(alloc.holdings_value || 0) <= 0) {
      push('当前账户无持仓且无现金（总资产为 0），无需生成调仓单')
    }
    if (!noOrderReasons.length) push('未满足下单条件，详见护栏、再平衡窗口与数据质量说明')
  }

  const guardrailStatus = asText(guardrail.status, '')
  const guardrailStatusLabel = GUARDRAIL_STATUS[guardrailStatus] || guardrailStatus || '—'
  const guardrailMetricTone: 'default' | 'good' | 'warn' | 'bad' = guardrailTone(guardrail.status) === 'neutral' ? 'default' : guardrailTone(guardrail.status) as 'good' | 'warn' | 'bad'
  const fingerprint = asText(snapshot.decision_policy_fingerprint)

  return <>
    <PageHeader
      eyebrow="DECISION / 决策建议"
      description="核心层权益风险预算、四信号明细、持仓感知调仓建议单与数据质量门禁；只读计算，不执行交易。"
      actions={
        <form className="button-row" onSubmit={applyAsOf}>
          <input
            type="date"
            value={asOfInput}
            disabled={SNAPSHOT}
            onChange={event => setAsOfInput(event.target.value)}
            aria-label="决策日期 as_of"
          />
          <button className="button secondary" type="submit" disabled={SNAPSHOT}>应用日期</button>
          {asOf && !SNAPSHOT && <button className="button secondary" type="button" onClick={() => { setAsOf(''); setAsOfInput('') }}>恢复最新</button>}
        </form>
      }
    />

    {snapshot.decision_policy_error && <div className="notice warn">决策策略加载失败（已降级默认策略）：{snapshot.decision_policy_error}</div>}
    {snapshot.config_load_error && <div className="notice bad">config.json 加载失败：{snapshot.config_load_error}</div>}
    {snapshot.data_quality_blocked && <div className="notice bad">数据质量门禁已阻断全部订单。{asText(snapshot.orders_blocked_reason, '')}</div>}
    {snapshot.current_equity_valuation_note && <div className="notice warn">{snapshot.current_equity_valuation_note}</div>}

    <div className="metric-grid">
      <Metric
        label="权益目标 / 执行目标"
        value={pct(snapshot.equity_target, 1)}
        note={`执行目标 ${pct(snapshot.execution_target, 1)} · 当前 ${snapshot.current_equity === null || snapshot.current_equity === undefined ? '不可推导' : pct(snapshot.current_equity, 1)}`}
        tone="good"
      />
      <Metric
        label="风险分"
        value={fmt(snapshot.risk_score, 3)}
        note={`覆盖率 ${pct(snapshot.signal_coverage, 0)} · 置信度 ${asText(confidence.tier)}（${fmt(confidence.score, 2)}）`}
      />
      <Metric
        label="护栏状态"
        value={guardrailStatusLabel}
        note={`${asText(guardrail.name)} · 等级 ${asText(guardrail.level, '0')} · 动作 ${asText(guardrail.executed_action || guardrail.action)}`}
        tone={guardrailMetricTone}
      />
      <Metric
        label="组合回撤"
        value={snapshot.drawdown === null || snapshot.drawdown === undefined ? '不可用' : pct(snapshot.drawdown, 1)}
        note={`来源 ${asText(snapshot.drawdown_source)} · 市场回撤 ${snapshot.market_drawdown === null || snapshot.market_drawdown === undefined ? '—' : pct(snapshot.market_drawdown, 1)}`}
        tone={snapshot.drawdown === null || snapshot.drawdown === undefined ? 'warn' : 'default'}
      />
      <Metric
        label="现金基准"
        value={cashBasis.cash === null || cashBasis.cash === undefined ? '不可用' : fmt(cashBasis.cash, 2)}
        unit={cashBasis.cash === null || cashBasis.cash === undefined ? undefined : '元'}
        note={`${CASH_SOURCE[cashBasis.source] || asText(cashBasis.source)} · 账本最新 ${shortDate(cashBasis.latest_ledger_date)}`}
      />
    </div>

    <div className="panel">
      <div className="definition-list" style={{ marginTop: 0 }}>
        <div><span>快照日期</span><b>{asText(snapshot.as_of)}{snapshot.generated_at ? ` · 生成于 ${snapshot.generated_at}` : ''}</b></div>
        <div><span>当前核心权益仓位</span><b>{snapshot.current_equity === null || snapshot.current_equity === undefined ? '不可推导' : pct(snapshot.current_equity, 1)}（{asText(snapshot.current_equity_valuation)}，来源 {asText(snapshot.current_equity_source?.source)}）</b></div>
        <div><span>数据质量摘要</span><b>分析门禁 {dq.analysis_ready === undefined ? '—' : dq.analysis_ready ? '可用' : '阻断'} · 决策门禁 {dq.decision_ready === undefined ? '—' : dq.decision_ready ? '可用' : '阻断'} · 阻断 {dq.decision_blocker_count ?? qualityBlockers.length} / 警告 {dq.decision_warning_count ?? qualityWarnings.length}</b></div>
        <div><span>估值完整性</span><b>{valuation.any ? `不完整（核心 ${valuation.core ? '缺价' : '正常'} / 非核心 ${valuation.non_core ? '缺价' : '正常'}）` : '完整'}</b></div>
      </div>
    </div>

    <Panel title="四信号明细" subtitle="缺失不插补、不按可得权重归一化；数据年龄与原因逐项展示。">
      <DataTable responsiveCards rows={signalRows} rowKey={(row: any) => row.key} columns={[
        { key: 'label', label: '信号', render: (row: any) => `${row.label}（${row.key}）` },
        { key: 'weight', label: '权重', align: 'right', render: (row: any) => pct(row.weight, 0) },
        { key: 'status', label: '状态', render: (row: any) => <Status tone={signalTone(row.status)}>{signalStatusText(row.status)}</Status> },
        { key: 'score', label: '分数', align: 'right', render: (row: any) => fmt(row.score, 3) },
        { key: 'coverage', label: '覆盖率', align: 'right', render: (row: any) => pct(row.coverage, 0) },
        { key: 'age', label: '数据年龄', align: 'right', render: (row: any) => row.data_age_days === null || row.data_age_days === undefined ? '—' : `${row.data_age_days} 天` },
        { key: 'data_date', label: '数据日期', render: (row: any) => shortDate(row.data_date) },
        { key: 'reason', label: '原因', width: 320, render: (row: any) => messageList(row.reasons).join('；') || '—' },
      ]} />
      <div className="table-details">
        <DataTable responsiveCards rows={oddsIndicators} rowKey={(row: any) => row.key} columns={[
          { key: 'name', label: '赔率指标', render: (row: any) => <div><span>{asText(row.name, row.key)}</span><span className="dataset-key">{row.key}</span></div> },
          { key: 'status', label: '可用性', render: (row: any) => <Status tone={signalTone(row.status)}>{row.status === 'ok' ? '可用' : signalStatusText(row.status)}</Status> },
          { key: 'value', label: '当前值', align: 'right', render: (row: any) => row.value === null || row.value === undefined ? '—' : `${fmt(row.value, 2)}${row.unit || ''}` },
          { key: 'score', label: '分数', align: 'right', render: (row: any) => fmt(row.score, 3) },
          { key: 'coverage', label: '覆盖率', align: 'right', render: (row: any) => pct(row.coverage, 0) },
          { key: 'age_days', label: '数据年龄', align: 'right', render: (row: any) => row.age_days === null || row.age_days === undefined ? '—' : `${row.age_days} 天` },
          { key: 'reason', label: '原因', width: 280, render: (row: any) => asText(row.reason) },
        ]} />
        <p className="muted" style={{ marginTop: 10 }}>
          赔率可用 {odds.available_count ?? 0} / {odds.total_count ?? oddsIndicators.length} 项；缺失项：{oddsIndicators.filter((item: any) => item.status !== 'ok').map((item: any) => item.name || item.key).join('、') || '无'}。
        </p>
      </div>
      <JsonDetails data={signals} title="查看四信号原始数据" />
    </Panel>

    <Panel title="核心配置" subtitle="核心桶权重、ETF 目标与可投资产约束；requested 为策略目标，effective 为扣除不可投资产后封顶的有效目标。">
      <div className="definition-list" style={{ marginTop: 0 }}>
        <div><span>requested / effective 权益目标</span><b>{pct(alloc.requested_equity_target, 2)} / {pct(alloc.effective_equity_target, 2)}（执行 {pct(alloc.execution_target, 2)}）</b></div>
        <div><span>目标是否被可投资产封顶</span><b>{alloc.target_capped_by_investable ? '是' : '否'}</b></div>
        <div><span>总资产 / 可投资产</span><b>{fmt(alloc.total_assets, 2)} / {fmt(alloc.investable_assets, 2)} 元</b></div>
        <div><span>非核心市值 / 现金 / 持仓市值</span><b>{fmt(alloc.non_core_value, 2)} / {fmt(alloc.cash, 2)} / {fmt(alloc.holdings_value, 2)} 元</b></div>
        <div><span>分配规则</span><b>{asText(alloc.allocation_rule)}</b></div>
      </div>
      {valuation.any && <div className="notice warn" style={{ marginTop: 14 }}>
        估值不完整：核心缺价 {asText((valuation.core_missing_prices || []).join('、'), '无')}；非核心缺价 {asText((valuation.non_core_missing_prices || []).join('、'), '无')}。
      </div>}
      <div className="grid two-col" style={{ marginTop: 16, marginBottom: 0 }}>
        <div>
          <h3 className="section-heading">核心桶权重（含防御 / 海外 / 黄金）</h3>
          <DataTable responsiveCards rows={bucketRows} rowKey={(row: any) => row.id} columns={[
            { key: 'name', label: '桶', render: (row: any) => row.name || row.id },
            { key: 'target_weight', label: '目标权重', align: 'right', render: (row: any) => pct(row.target_weight, 2) },
            { key: 'configured_weight', label: '配置 / 上限', align: 'right', render: (row: any) => row.configured_weight === undefined ? '—' : `${pct(row.configured_weight, 1)} / ${pct(row.max_weight, 1)}` },
            { key: 'target_amount', label: '目标金额', align: 'right', render: (row: any) => fmt(row.target_amount, 0) },
            { key: 'current_value', label: '当前市值', align: 'right', render: (row: any) => fmt(row.current_value, 0) },
            { key: 'current_weight', label: '当前权重', align: 'right', render: (row: any) => pct(row.current_weight, 1) },
            { key: 'delta_amount', label: '差额', align: 'right', render: (row: any) => fmt(row.delta_amount, 0) },
          ]} />
        </div>
        <div>
          <h3 className="section-heading">核心 ETF 目标</h3>
          <DataTable responsiveCards rows={etfs} rowKey={(row: any) => row.code} columns={[
            { key: 'code', label: '代码' },
            { key: 'name', label: '名称' },
            { key: 'bucket', label: '桶' },
            { key: 'target_weight', label: '目标权重', align: 'right', render: (row: any) => pct(row.target_weight, 2) },
            { key: 'weight_in_bucket', label: '桶内权重', align: 'right', render: (row: any) => pct(row.weight_in_bucket, 1) },
            { key: 'target_amount', label: '目标金额', align: 'right', render: (row: any) => fmt(row.target_amount, 0) },
            { key: 'ref', label: '暴露', render: (row: any) => asText(row.ref) },
          ]} />
        </div>
      </div>
    </Panel>

    <Panel
      title="调仓建议单"
      subtitle={`${orders.length} 笔订单 · 执行日 ${asText(rebalance.trade_date)}（${asText(rebalance.settlement)}，${TRADE_SOURCE[rebalance.trade_date_source] || asText(rebalance.trade_date_source)}）· 再平衡窗口内：${rebalance.in_rebalance_window ? '是' : '否'}`}
    >
      <div className="definition-list" style={{ marginTop: 0, marginBottom: 14 }}>
        <div><span>再平衡窗口</span><b>{asText(windowInfo.window_start)} ~ {asText(windowInfo.window_end)}（锚点 {asText(windowInfo.nearest_anchor)}，距锚点 {asText(windowInfo.days_to_anchor)} 天）</b></div>
        <div><span>现金变化 / 费用</span><b>{fmt(rebalance.cash_before, 2)} → {fmt(rebalance.cash_after, 2)} 元 · 费用 {fmt(rebalance.total_fees, 2)} 元</b></div>
        <div><span>卖 / 买金额</span><b>{fmt(rebalance.sell_notional, 2)} / {fmt(rebalance.buy_notional, 2)} 元 · 允许买入：{rebalance.buys_allowed ? '是' : '否'}</b></div>
        <div><span>手数 / 最小交易额</span><b>{asText(rebalance.lot_size)} 份 / {fmt(rebalance.min_trade_amount, 2)} 元</b></div>
      </div>
      {orders.length ? (
        <DataTable responsiveCards rows={orders} rowKey={(row: any, index: number) => `${row.side}-${row.code}-${index}`} columns={[
          { key: 'side', label: '方向', render: (row: any) => <Status tone={row.side === 'buy' ? 'good' : 'warn'}>{row.side === 'buy' ? '买入' : '卖出'}</Status> },
          { key: 'code', label: '代码' },
          { key: 'name', label: '名称' },
          { key: 'bucket', label: '桶' },
          { key: 'shares', label: '份额', align: 'right', render: (row: any) => fmt(row.shares, 0) },
          { key: 'price', label: '价格', align: 'right', render: (row: any) => fmt(row.price, 4) },
          { key: 'notional', label: '金额', align: 'right', render: (row: any) => fmt(row.notional, 2) },
          { key: 'fee', label: '费用', align: 'right', render: (row: any) => fmt(row.fee, 2) },
          { key: 'trade_date', label: '执行日 / 来源', render: (row: any) => `${asText(row.trade_date)} · ${TRADE_SOURCE[row.trade_date_source] || asText(row.trade_date_source)}` },
          { key: 'reason', label: '原因', width: 300, render: (row: any) => asText(row.reason) },
        ]} />
      ) : (
        <div className="notice warn">
          <b>当前没有调仓单（0 笔）</b>
          <div className="advice-list" style={{ marginTop: 8 }}>
            {noOrderReasons.map((reason, index) => <div className="advice-item" key={index}><span>{String(index + 1).padStart(2, '0')}</span><p>{reason}</p></div>)}
          </div>
        </div>
      )}
      {skipped.length > 0 && (
        <div className="table-details">
          <div className="panel-head"><div><h3 className="section-heading">跳过的订单（{skipped.length}）</h3><p>包含不足一手、低于最小交易额、现金不足、数据质量阻断或配置冲突等原因。</p></div></div>
          <DataTable responsiveCards rows={skipped} rowKey={(row: any, index: number) => `${row.side}-${row.code}-${index}`} columns={[
            { key: 'code', label: '代码' },
            { key: 'side', label: '方向', render: (row: any) => row.side === 'buy' ? '买入' : row.side === 'sell' ? '卖出' : '全部' },
            { key: 'reason', label: '原因', width: 520 },
          ]} />
        </div>
      )}
      {rebalance.orders_blocked_reason && orders.length > 0 && <div className="notice warn" style={{ marginTop: 14 }}>部分订单被阻断：{rebalance.orders_blocked_reason}</div>}
    </Panel>

    <div className="grid two-col">
      <Panel title="护栏与首次建仓" subtitle="组合回撤护栏、执行动作与全新账户首次建仓临时上限。">
        <div className="definition-list" style={{ marginTop: 0 }}>
          <div><span>护栏状态</span><b><Status tone={guardrailTone(guardrail.status)}>{guardrailStatusLabel}</Status> · {asText(guardrail.name)}</b></div>
          <div><span>等级 / 动作</span><b>等级 {asText(guardrail.level, '0')} · 执行动作 {asText(guardrail.executed_action || guardrail.action)}（策略动作 {asText(guardrail.action)}）</b></div>
          <div><span>阈值 / 上限</span><b>{guardrail.threshold === null || guardrail.threshold === undefined ? '—' : pct(guardrail.threshold, 1)} / {guardrail.cap === null || guardrail.cap === undefined ? '—' : pct(guardrail.cap, 1)}</b></div>
          <div><span>允许新增买入 / 已应用</span><b>{guardrail.new_buys_allowed ? '是' : '否'} / {guardrail.applied ? '是' : '否'}{guardrail.forced_zero ? ' · 强制归零' : ''}</b></div>
          <div><span>需要当前仓位</span><b>{guardrail.requires_current_equity ? '是（需显式当前权益仓位）' : '否'}</b></div>
          <div><span>执行目标</span><b>{pct(guardrail.execution_target ?? control.execution_target ?? snapshot.execution_target, 1)}</b></div>
          <div><span>护栏原因</span><b>{asText(guardrail.reason)}</b></div>
          <div><span>控制说明</span><b>{asText(guardrail.control_reason || control.reason)}</b></div>
          <div><span>再入场 / 滞回</span><b>{asText(reentry.status)} · {asText(reentry.reason)}</b></div>
        </div>
        <div className="notice info" style={{ marginTop: 14 }}>
          当前权益仓位由账户交易与现金推导（{snapshot.current_equity === null || snapshot.current_equity === undefined ? '不可推导' : pct(snapshot.current_equity, 1)}）。如需在命令行显式指定，请使用 <span className="mono">python -m compass decide --current-equity 0.30</span>；Web 只读模式不接受覆盖参数。
        </div>
        {guardrail.requires_current_equity && <div className="notice warn">hard_constraint_mode=gradual 需要当前仓位计算逐月降仓步长，但当前仓位不可推导：请在 CLI 传入 <span className="mono">--current-equity</span>。</div>}
        <div className="definition-list">
          <div><span>首次建仓规则</span><b>{snapshot.initial_buildup ? '是（全新账户）' : '否'}</b></div>
          <div><span>首次建仓上限（cap）</span><b>{snapshot.initial_buildup_cap === null || snapshot.initial_buildup_cap === undefined ? `未触发（策略上限 ${pct(snapshot.initial_buildup_policy_cap, 0)}）` : pct(snapshot.initial_buildup_cap, 0)}</b></div>
          <div><span>已生成买单（executed）</span><b>{snapshot.initial_buildup_executed ? '是' : '否'}</b></div>
          <div><span>首次建仓说明</span><b>{asText(snapshot.initial_buildup_reason)}</b></div>
          <div><span>跳过原因</span><b>{asText(snapshot.orders_skipped_reason)}</b></div>
        </div>
        <p className="muted" style={{ marginTop: 10 }}>首次建仓上限由 decision_policy.json 的 initial_buildup.cap 控制（当前策略上限 {pct(snapshot.initial_buildup_policy_cap ?? snapshot.initial_buildup_cap, 0)}）；账户有组合净值或持仓历史后恢复 0–80% 常规范围。</p>
      </Panel>

      <Panel title="数据质量与配置冲突" subtitle="analysis_ready 与 decision_ready 分开显示；阻断原因优先列 blockers。">
        <div className="definition-list" style={{ marginTop: 0 }}>
          <div><span>分析门禁 analysis_ready</span><b><Status tone={dq.analysis_ready === false ? 'bad' : dq.analysis_ready === true ? 'good' : 'neutral'}>{dq.analysis_ready === false ? '阻断' : dq.analysis_ready === true ? '可用' : '未提供'}</Status></b></div>
          <div><span>决策门禁 decision_ready</span><b><Status tone={dq.decision_ready === false ? 'bad' : dq.decision_ready === true ? 'good' : 'neutral'}>{dq.decision_ready === false ? '阻断' : dq.decision_ready === true ? '可用' : '未提供'}</Status></b></div>
          <div><span>阻断 / 警告数量</span><b>{dq.decision_blocker_count ?? qualityBlockers.length} / {dq.decision_warning_count ?? qualityWarnings.length}（总问题 {asText(dq.issue_count, '0')}）</b></div>
          <div><span>检查失败 / allow_incomplete</span><b>{dq.check_failed ? '是' : '否'} / {dq.allow_incomplete ? '已传参' : '未传参'}{dq.allow_incomplete_applied ? '（已放行）' : ''}</b></div>
          <div><span>策略版本 / 指纹</span><b><span className="mono">{asText(snapshot.policy_version)}</span> · <span className="mono">{fingerprint}</span></b></div>
          <div><span>配置冲突</span><b>blocker {conflictBlockers.length} 项 / warning {conflictWarnings.length} 项{snapshot.config_conflicts_blocking ? '（存在阻断）' : ''}</b></div>
        </div>
        <details className="table-details">
          <summary>展开阻断原因 blockers（{qualityBlockers.length || qualityBlockingIssues.length}）</summary>
          {(qualityBlockers.length || qualityBlockingIssues.length) ? (
            <div className="advice-list">
              {(qualityBlockers.length ? qualityBlockers : qualityBlockingIssues).map((item: any, index: number) => (
                <div className="advice-item" key={`${item.code || 'blocker'}-${index}`}><span>{String(index + 1).padStart(2, '0')}</span><p>{asText(item.message)}</p></div>
              ))}
            </div>
          ) : <p className="muted">无阻断项。</p>}
        </details>
        <details className="table-details">
          <summary>展开警告 warnings（{qualityWarnings.length}）</summary>
          {qualityWarnings.length ? (
            <div className="advice-list">
              {qualityWarnings.map((item: any, index: number) => (
                <div className="advice-item" key={`${item.code || 'warning'}-${index}`}><span>{String(index + 1).padStart(2, '0')}</span><p>{asText(item.message)}</p></div>
              ))}
            </div>
          ) : <p className="muted">无警告项。</p>}
        </details>
        <details className="table-details" open={conflictBlockers.length > 0}>
          <summary>配置冲突 blocker（{conflictBlockers.length}）</summary>
          {conflictBlockers.length ? (
            <div className="advice-list">{conflictBlockers.map((item: any, index: number) => <div className="advice-item" key={index}><span>阻断</span><p>{asText(item.message)}</p></div>)}</div>
          ) : <p className="muted">无 blocker 级配置冲突。</p>}
        </details>
        <details className="table-details">
          <summary>配置冲突 warning（{conflictWarnings.length}）</summary>
          {conflictWarnings.length ? (
            <div className="advice-list">{conflictWarnings.map((item: any, index: number) => <div className="advice-item" key={index}><span>警告</span><p>{asText(item.message)}</p></div>)}</div>
          ) : <p className="muted">无 warning 级配置冲突。</p>}
        </details>
        <JsonDetails data={{ data_quality: dq, config_conflicts: conflicts, valuation_incomplete: valuation }} title="查看质量与配置原始数据" />
      </Panel>
    </div>

    <Panel title="决策依据与说明" subtitle={`共 ${(snapshot.reasons || []).length} 条可追溯原因；计算只读、不写库、不联网。`}>
      {(snapshot.reasons || []).length ? (
        <div className="advice-list">
          {(snapshot.reasons || []).map((reason: string, index: number) => (
            <div className="advice-item" key={index}><span>{String(index + 1).padStart(2, '0')}</span><p>{reason}</p></div>
          ))}
        </div>
      ) : <Empty title="暂无决策说明" />}
    </Panel>

    <footer className="disclaimer">仅用于个人记录与研究，不构成投资建议；调仓建议单不执行交易、不下发券商。</footer>
  </>
}
