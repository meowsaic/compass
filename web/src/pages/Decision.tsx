import { useEffect, useMemo, useState } from 'react'
import { api, fmtDate, fmtMoney, fmtNum, fmtPct, fmtSigned, fmtTime, statusTone } from '../api'
import { Badge, Card, EChart, ErrorBox, KeyValue, Loading, Progress, rangeZoom, Stat } from '../components'

// 向后端申请上限 300 个月，实际返回库内全部可得月末（约 264 个月）
const SIGNAL_HISTORY_MONTHS = 300

const SIGNAL_LABELS: Record<string, string> = {
  odds: '赔率位置',
  erp: 'ERP 估值锚',
  trend: '趋势确认',
  risk_state: '风险状态',
}

const BUCKET_COLORS: Record<string, string> = {
  a_share_broad: '#0e6a5c',
  overseas_broad: '#3d7ea6',
  gold_commodity: '#c49a3a',
  defensive: '#b8b0a0',
}

const BUCKET_LABELS: Record<string, string> = {
  a_share_broad: '沪深300',
  overseas_broad: '海外宽基（研究展示）',
  gold_commodity: '黄金商品（研究展示）',
  defensive: '防御现金/债券',
}

const TREND_COMPONENT_LABELS: Record<string, string> = {
  close_gt_ma20: '收盘 > MA20',
  close_gt_ma60: '收盘 > MA60',
  close_gt_ma200: '收盘 > MA200',
  ma60_gt_ma200: 'MA60 > MA200',
}

export default function DecisionPage() {
  const [data, setData] = useState<any>(null)
  const [history, setHistory] = useState<any[]>([])
  const [config, setConfig] = useState<any>(null)
  const [asOf, setAsOf] = useState('')
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const [toast, setToast] = useState('')
  const [sigHistory, setSigHistory] = useState<any>(null)
  const [sigLoading, setSigLoading] = useState(false)
  const [sigErr, setSigErr] = useState('')

  const loadSignalHistory = async (asOfValue: string) => {
    setSigLoading(true)
    setSigErr('')
    try {
      const params = new URLSearchParams({ months: String(SIGNAL_HISTORY_MONTHS) })
      if (asOfValue) params.set('as_of', asOfValue)
      setSigHistory(await api(`/api/decision/signal-history?${params.toString()}`))
    } catch (e: any) {
      setSigErr(e.message || '信号历史加载失败')
    } finally {
      setSigLoading(false)
    }
  }

  const load = async (reloadSignal = false) => {
    setErr('')
    try {
      const q = asOf ? `?as_of=${encodeURIComponent(asOf)}` : ''
      const [snap, hist, cfg] = await Promise.all([
        api(`/api/decision${q}`),
        api('/api/decision/history?limit=8'),
        api('/api/config'),
      ])
      setData(snap)
      setHistory(hist.snapshots || [])
      setConfig(cfg)
      if (reloadSignal || sigHistory) {
        await loadSignalHistory(asOf)
      }
    } catch (e: any) {
      setErr(e.message || '加载失败')
    }
  }

  useEffect(() => {
    load()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    loadSignalHistory('')
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const generate = async () => {
    setBusy(true)
    setToast('')
    try {
      await api('/api/decision/generate', { method: 'POST', body: { as_of: asOf || null } })
      setToast('已生成并写入决策日志')
      await load(true)
    } catch (e: any) {
      setErr(e.message || '生成失败')
    } finally {
      setBusy(false)
    }
  }

  const feedback = async (orderId: string, action: string) => {
    if (!data?.latest_run?.id) return
    try {
      await api('/api/decision/feedback', {
        method: 'POST',
        body: { run_id: data.latest_run.id, order_id: orderId, action, reason: '' },
      })
      setToast(`已记录 ${orderId} → ${action}`)
    } catch (e: any) {
      setErr(e.message || '反馈失败')
    }
  }

  const alloc = data?.core_allocations || {}
  const buckets = alloc.buckets || {}
  const etfs = alloc.etfs || []
  const orders = data?.orders || []
  const skipped = data?.skipped || []
  const quality = data?.data_quality || {}
  const guardrail = data?.guardrail || {}
  const reentry = data?.reentry || {}
  const budget = data?.budget || {}
  const signals = data?.signals || {}
  const rb = data?.rebalance || {}
  const rbWindow = rb.window || {}

  const donutOption = useMemo(() => {
    const items = Object.entries(buckets).map(([id, b]: [string, any]) => ({
      name: BUCKET_LABELS[id] || id,
      value: Math.max(0, Number(b.target_weight || 0)),
      itemStyle: { color: BUCKET_COLORS[id] || '#ccc' },
    }))
    return {
      tooltip: { trigger: 'item', formatter: (p: any) => `${p.name}<br/>目标 ${(p.value * 100).toFixed(1)}%` },
      series: [
        {
          type: 'pie',
          radius: ['62%', '84%'],
          center: ['50%', '50%'],
          avoidLabelOverlap: true,
          itemStyle: { borderColor: '#fffdf8', borderWidth: 3, borderRadius: 6 },
          label: { show: false },
          data: items,
        },
      ],
    }
  }, [data])

  const signalHistoryOption = useMemo(() => {
    const colors: Record<string, string> = {
      odds: '#0e6a5c',
      erp: '#b9652a',
      trend: '#3d7ea6',
      risk_state: '#8b5fbf',
      risk_score: '#1a2330',
    }
    const dates: string[] = sigHistory?.dates || []
    // 默认展示最近 24 个月，拖动底部时间条可查看全历史任意区间
    const start = dates.length > 24 ? ((dates.length - 24) / dates.length) * 100 : 0
    const series = (sigHistory?.series || []).map((item: any) => {
      const isCombined = item.key === 'risk_score'
      const color = colors[item.key] || '#6e7f8f'
      return {
        name: isCombined ? `${item.label}` : `${item.label}（${Math.round(Number(item.weight || 0) * 100)}%）`,
        type: 'line',
        showSymbol: false,
        connectNulls: false,
        data: (item.points || []).map((pt: any) => (pt.score == null ? null : Number(Number(pt.score).toFixed(4)))),
        lineStyle: isCombined
          ? { width: 2.6, color, type: 'solid' }
          : { width: 1.8, color, type: item.key === 'trend' ? 'dashed' : 'solid' },
        itemStyle: { color },
        z: isCombined ? 5 : 2,
      }
    })
    return {
      grid: { left: 48, right: 24, top: 44, bottom: 64 },
      tooltip: {
        trigger: 'axis',
        valueFormatter: (v: any) => (v == null ? '—' : Number(v).toFixed(3)),
      },
      legend: { top: 0, type: 'scroll', textStyle: { fontSize: 11, color: '#756f62' } },
      dataZoom: dates.length > 1 ? rangeZoom({ color: '#0e6a5c', start }) : undefined,
      xAxis: {
        type: 'category',
        data: dates,
        boundaryGap: false,
        axisLabel: { fontSize: 10, color: '#756f62', formatter: (v: string) => v.slice(0, 7) },
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: 1,
        name: '得分 [0,1]',
        nameTextStyle: { fontSize: 10, color: '#756f62' },
        axisLabel: { fontSize: 10, color: '#756f62' },
        splitLine: { lineStyle: { color: '#eee7da' } },
      },
      series: series.length
        ? series.map((s: any, idx: number) =>
            idx === series.length - 1
              ? {
                  ...s,
                  markLine: {
                    silent: true,
                    symbol: 'none',
                    data: [
                      {
                        yAxis: 0.5,
                        label: { formatter: '中性 0.5', fontSize: 10, color: '#8f897c', position: 'insideEndTop' },
                        lineStyle: { color: '#c9c1b2', type: 'dashed', width: 1 },
                      },
                    ],
                  },
                }
              : s,
          )
        : [],
    }
  }, [sigHistory])

  if (!data && !err) return <Loading text="正在加载核心决策…" />
  if (err && !data) return <ErrorBox message={err} onRetry={load} />

  const target = data?.execution_target ?? data?.equity_target
  const current = data?.current_equity
  const decisionReady = quality.decision_ready
  const statusText = quality.status === 'error' ? '数据阻断' : decisionReady === false ? '未就绪' : guardrail.status === 'unavailable' ? '护栏待补数据' : '可执行'
  const pageTone = quality.status === 'error' || decisionReady === false ? 'bad' : guardrail.status === 'unavailable' ? 'warn' : 'good'

  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <div className="eyebrow">DECISION SNAPSHOT</div>
          <h1>核心决策</h1>
          <p className="sub">
            数据截止 {fmtDate(data?.as_of)} · 生成于 {fmtTime(data?.generated_at)} · 策略 {data?.policy_version || '—'} · 配置指纹{' '}
            <span className="mono">{(config?.policy_hash || '').slice(0, 10)}</span>
          </p>
        </div>
        <div className="head-actions">
          <input className="input" type="date" value={asOf} onChange={(e) => setAsOf(e.target.value)} title="历史日期（可选）" />
          <button className="btn" onClick={() => load(true)}>刷新</button>
          <button className="btn btn-primary" onClick={generate} disabled={busy}>{busy ? '生成中…' : '生成并落库'}</button>
        </div>
      </div>

      {toast && <div className="info-box">{toast}</div>}
      {err && data && <ErrorBox message={err} onRetry={load} />}
      {data?.orders_blocked_reason && <div className="bad-box">订单阻断：{data.orders_blocked_reason}</div>}
      {guardrail.status === 'unavailable' && (
        <div className="warn-box">
          组合净值/外部资金流历史不足：护栏暂不可用，按「仅限制新增买入」处理；不使用市场指数回撤替代组合净值回撤。{guardrail.reason || ''}
        </div>
      )}

      <Card className="hero">
        <div className="hero-grid">
          <div className="hero-target">
            <div className="eyebrow">CORE EQUITY TARGET</div>
            <div className="big">{fmtPct(target)}</div>
            <div className="sub">
              决策目标 {fmtPct(data?.equity_target)} · 当前核心权益 {fmtPct(current)}
              {current !== null && current !== undefined && target !== null && target !== undefined && (
                <> · 偏离 {fmtPct(current - target)}</>
              )}
            </div>
            <div className="row" style={{ marginTop: 10 }}>
              <Badge tone={pageTone}>{statusText}</Badge>
              <Badge>风险分数 {fmtNum(data?.risk_score, 3)}</Badge>
              <Badge>信号覆盖 {fmtPct(data?.signal_coverage, 0)}</Badge>
            </div>
          </div>
          <div className="stat">
            <div className="stat-label">组合净值回撤</div>
            <div className="stat-value">{fmtPct(data?.drawdown)}</div>
            <div className="stat-sub">来源：{data?.drawdown_source || 'unavailable'} · 硬线 {fmtPct(config?.decision_policy?.core_equity?.max_drawdown ?? 0.25, 0)}</div>
          </div>
          <div className="stat">
            <div className="stat-label">护栏状态</div>
            <div className="stat-value" style={{ fontSize: 20 }}>{guardrail.name || guardrail.status || '—'}</div>
            <div className="stat-sub">
              {guardrail.status === 'triggered' ? `动作 ${guardrail.action || guardrail.executed_action || '—'}` : guardrail.status === 'unavailable' ? '仅限制新增买入' : '未触发'}
            </div>
          </div>
          <div className="stat">
            <div className="stat-label">建议单</div>
            <div className="stat-value">{orders.length} 笔</div>
            <div className="stat-sub">买 {orders.filter((o: any) => o.side === 'buy').length} · 卖 {orders.filter((o: any) => o.side === 'sell').length} · 跳过 {skipped.length}</div>
          </div>
        </div>
      </Card>

      <div className="grid grid-4">
        <div className="stat">
          <div className="stat-label">风险预算原始值</div>
          <div className="stat-value">{fmtPct(budget.raw_budget)}</div>
          <div className="stat-sub">0.8 × 风险分数 {fmtNum(budget.risk_score, 3)}</div>
        </div>
        <div className="stat">
          <div className="stat-label">压力容量</div>
          <div className="stat-value">{fmtPct(budget.stress_capacity)}</div>
          <div className="stat-sub">剩余回撤容量 {fmtPct(budget.remaining_drawdown_capacity)}</div>
        </div>
        <div className="stat">
          <div className="stat-label">当前核心权益</div>
          <div className="stat-value">{fmtPct(current)}</div>
          <div className="stat-sub">{data?.current_equity_valuation === 'upper_bound' ? '上限估计' : '账本实时估值'}</div>
        </div>
        <div className="stat">
          <div className="stat-label">再入场状态</div>
          <div className="stat-value" style={{ fontSize: 18 }}>{reentry.status || '—'}</div>
          <div className="stat-sub">本月执行目标 {fmtPct(data?.execution_target)}</div>
        </div>
      </div>

      <Card title="四信号读数" subtitle="权重固定 30/20/25/25；缺失不插补，按覆盖率与置信度合成并向中性收缩">
        <div className="grid grid-4">
          {['odds', 'erp', 'trend', 'risk_state'].map((key) => {
            const s = signals[key] || {}
            const score = Number(s.score)
            return (
              <div key={key} className="stat signal-card">
                <div className="signal-top">
                  <span className="signal-name">{SIGNAL_LABELS[key]}</span>
                  <Badge tone={statusTone(s.status === 'ok' ? 'ok' : s.status)}>{s.status || '—'}</Badge>
                </div>
                <div className="signal-score">{Number.isFinite(score) ? fmtNum(score, 3) : '—'}</div>
                <Progress value={Number.isFinite(score) ? score : null} tone={score >= 0.5 ? 'accent' : 'warn'} />
                <div className="signal-meta">
                  <span>权重 {fmtPct(s.weight, 0)}</span>
                  <span>覆盖 {fmtPct(s.coverage, 0)}</span>
                  <span>数据龄 {s.data_age_days ?? '—'} 天</span>
                </div>
              </div>
            )
          })}
        </div>
      </Card>

      <Card
        title="四信号历史趋势"
        subtitle={
          sigHistory
            ? `月末读数 · 全历史 ${sigHistory.months ?? '—'} 个月 · 拖动底部时间条选择任意区间 · 与实盘/回测共用同一 PIT 信号函数，缺失值留空不插补${sigHistory.as_of ? ` · 截至 ${fmtDate(sigHistory.as_of)}` : ''}`
            : '月末读数 · 与实盘/回测共用同一 PIT 信号函数，缺失值留空不插补'
        }
        actions={sigLoading && sigHistory ? <span className="small muted">计算中…</span> : undefined}
      >
        {sigLoading && !sigHistory ? (
          <Loading text="正在计算四信号全历史序列（首次回溯全部历史约需 1 分钟，之后走缓存）…" />
        ) : sigErr ? (
          <ErrorBox message={sigErr} onRetry={() => loadSignalHistory(asOf)} />
        ) : sigHistory?.dates?.length ? (
          <div className="stack" style={{ gap: 10 }}>
            <EChart option={signalHistoryOption} height={340} />
            <div className="small muted">
              默认展示最近 24 个月；拖动底部时间条或在图内滚轮缩放可查看 {sigHistory.months} 个月内任意区间。{sigHistory.note} 实线为各信号得分（虚线为趋势信号，浅色虚线为中性 0.5），深色粗线为按当前权重合成的风险分数；信号卡权重与当前正式配置一致。
            </div>
          </div>
        ) : (
          <div className="small muted">暂无历史信号数据。</div>
        )}
      </Card>

      <div className="grid grid-main">
        <Card title="核心资产配置" subtitle={`总资产 ${fmtMoney(alloc.total_assets)} · 现金 ${fmtMoney(alloc.cash)} · 可投资产 ${fmtMoney(alloc.investable_assets)}`}>
          <div className="grid grid-4" style={{ marginBottom: 16 }}>
            {Object.keys(BUCKET_LABELS).map((id) => {
              const b = buckets[id] || {}
              return (
                <div key={id} className="stat">
                  <div className="stat-label">{BUCKET_LABELS[id]}</div>
                  <div className="stat-value">{fmtPct(b.target_weight)}</div>
                  <div className="stat-sub">当前 {fmtPct(b.current_weight)} · 差额 {fmtMoney(b.delta_amount)}</div>
                  <div style={{ marginTop: 8 }}><Progress value={b.current_weight} max={Math.max(0.3, b.target_weight || 0.3)} tone="accent" /></div>
                </div>
              )
            })}
          </div>
          <div className="table-wrap">
            <table className="table compact">
              <thead>
                <tr>
                  <th>代码</th><th>核心 ETF</th><th>子仓</th><th className="num">目标权重</th><th className="num">目标金额</th>
                  <th className="num">现有敞口</th><th className="num">差额</th><th>替代标的</th>
                </tr>
              </thead>
              <tbody>
                {etfs.map((e: any) => (
                  <tr key={e.code}>
                    <td className="mono">{e.code}</td>
                    <td className="strong">{e.name}</td>
                    <td>{BUCKET_LABELS[e.bucket] || e.bucket}</td>
                    <td className="num">{fmtPct(e.target_weight)}</td>
                    <td className="num">{fmtMoney(e.target_amount)}</td>
                    <td className="num">{fmtMoney(e.current_exposure_value)}</td>
                    <td className="num">{fmtMoney(e.exposure_delta_amount)}</td>
                    <td className="mono small">{e.substitute_codes?.join(' / ') || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card title="目标权重结构" subtitle="以总资产为分母；权益 0–80%，现金与债券承接剩余">
          <EChart option={donutOption} height={220} />
          <div style={{ marginTop: 8 }}>
            <KeyValue
              items={[
                { label: '核心权益目标', value: fmtPct(data?.equity_target) },
                { label: '本月执行目标', value: fmtPct(data?.execution_target) },
                { label: '权益上限', value: fmtPct(data?.budget?.base_multiplier ?? 0.8, 0) },
                { label: '非核心持仓', value: fmtMoney(alloc.non_core_value) },
                { label: '非核心约束', value: alloc.target_capped_by_investable ? '已限制目标' : '未触发' },
              ]}
            />
          </div>
        </Card>
      </div>

      <Card
        title="核心层建议单"
        subtitle={`仅核心层 ETF；持仓感知、先卖后买、100 份取整、T+1 执行。成交日 ${data?.rebalance?.trade_date || '—'}（${data?.rebalance?.trade_date_source || '—'}）`}
        actions={
          data?.latest_run?.id ? (
            <span className="small muted">日志 #{data.latest_run.id} · {fmtTime(data.latest_run.generated_at)}</span>
          ) : (
            <span className="small muted">未落库（仅实时预览）</span>
          )
        }
      >
        <div className="grid grid-4" style={{ marginBottom: 16 }}>
          <div className="stat">
            <div className="stat-label">再平衡窗口</div>
            <div className="stat-value">{rb.in_rebalance_window ? '窗口内' : '窗口外'}</div>
            <div className="stat-sub">
              {rb.in_rebalance_window && rbWindow.window_start
                ? `${fmtDate(rbWindow.window_start)} ~ ${fmtDate(rbWindow.window_end)}`
                : '窗口外仅允许风险递减卖出'}
            </div>
          </div>
          <div className="stat">
            <div className="stat-label">执行日 / 结算</div>
            <div className="stat-value">{fmtDate(rb.trade_date)}</div>
            <div className="stat-sub">{rb.trade_date_source || '—'} · {rb.settlement || 'T+1'} · 手数 {rb.lot_size ?? '—'} 份</div>
          </div>
          <div className="stat">
            <div className="stat-label">卖出 / 买入金额</div>
            <div className="stat-value" style={{ fontSize: 18 }}>{fmtMoney(rb.sell_notional)} / {fmtMoney(rb.buy_notional)}</div>
            <div className="stat-sub">预计费用 {fmtMoney(rb.total_fees)} · {rb.orders_count ?? orders.length} 笔</div>
          </div>
          <div className="stat">
            <div className="stat-label">交易后现金</div>
            <div className="stat-value">{fmtMoney(rb.cash_after)}</div>
            <div className="stat-sub">交易前 {fmtMoney(rb.cash_before)} · 允许买入 {rb.buys_allowed ? '是' : '否'}</div>
          </div>
        </div>
        {orders.length === 0 ? (
          <div className="state-box state-empty">
            <div className="empty-title">本期无核心调仓建议单</div>
            <div className="empty-hint">
              {data?.orders_skipped_reason || (data?.rebalance?.in_rebalance_window ? '目标与持仓在带宽内，维持现有配置。' : '当前不在季度再平衡窗口内，窗口外仅允许风险递减卖出。')}
            </div>
          </div>
        ) : (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>方向</th><th>代码</th><th>名称</th><th className="num">份额</th><th className="num">参考价</th>
                  <th className="num">金额</th><th className="num">费用</th><th>执行</th><th>原因</th>
                  {data?.latest_run?.id && <th>反馈</th>}
                </tr>
              </thead>
              <tbody>
                {orders.map((o: any, idx: number) => (
                  <tr key={`${o.code}-${o.side}-${idx}`}>
                    <td><Badge tone={o.side === 'buy' ? 'good' : 'warn'}>{o.side === 'buy' ? '买入' : '卖出'}</Badge></td>
                    <td className="mono">{o.code}</td>
                    <td className="strong">{o.name}</td>
                    <td className="num">{Number(o.shares).toLocaleString('zh-CN')}</td>
                    <td className="num">{fmtNum(o.price, 4)}</td>
                    <td className="num">{fmtMoney(o.notional)}</td>
                    <td className="num">{fmtMoney(o.fee)}</td>
                    <td>{fmtDate(o.trade_date)}</td>
                    <td className="wrap small muted">{o.reason}</td>
                    {data?.latest_run?.id && (
                      <td>
                        <div className="row" style={{ gap: 4 }}>
                          <button className="btn btn-sm" onClick={() => feedback(o.code, 'executed')}>已执行</button>
                          <button className="btn btn-sm" onClick={() => feedback(o.code, 'deferred')}>暂缓</button>
                          <button className="btn btn-sm" onClick={() => feedback(o.code, 'skipped')}>跳过</button>
                        </div>
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {skipped.length > 0 && (
          <details style={{ marginTop: 12 }}>
            <summary className="small muted" style={{ cursor: 'pointer' }}>跳过项 {skipped.length} 条</summary>
            <div className="table-wrap" style={{ marginTop: 8 }}>
              <table className="table compact">
                <thead><tr><th>代码</th><th>方向</th><th>原因</th></tr></thead>
                <tbody>
                  {skipped.map((s: any, i: number) => (
                    <tr key={i}><td className="mono">{s.code}</td><td>{s.side}</td><td>{s.reason}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        )}
      </Card>

      <Card title="信号原始读数明细" subtitle="每个信号的输入值、分位/条件、数据日期与状态；缺失不插补，便于核对分数来源">
        <div className="grid grid-4">
          <div>
            <div className="section-title">赔率 6 项</div>
            <table className="table compact">
              <thead><tr><th>指标</th><th className="num">当前值</th><th className="num">分位分</th><th>状态</th></tr></thead>
              <tbody>
                {(signals.odds?.indicators || []).map((ind: any) => (
                  <tr key={ind.key}>
                    <td>
                      {ind.name}
                      <div className="small muted">{ind.dataset}/{ind.field} · {fmtDate(ind.data_date)}</div>
                    </td>
                    <td className="num">{ind.value == null ? '—' : `${fmtNum(ind.value, 2)}${ind.unit || ''}`}</td>
                    <td className="num">{fmtNum(ind.score, 3)}</td>
                    <td><Badge tone={statusTone(ind.status === 'ok' ? 'ok' : ind.status)}>{ind.status}</Badge></td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="small muted" style={{ marginTop: 6 }}>
              覆盖率 {fmtPct(signals.odds?.coverage, 0)} · 可用 {signals.odds?.available_count ?? '—'}/{signals.odds?.total_count ?? '—'} · 历史 {signals.odds?.usable_periods ?? '—'} 月
            </div>
          </div>
          <div>
            <div className="section-title">ERP 估值锚</div>
            <KeyValue
              items={[
                { label: 'ERP', value: `${fmtNum(signals.erp?.value, 2)}%` },
                { label: '沪深300 PE', value: fmtNum(signals.erp?.pe, 2) },
                { label: '10Y 国债', value: `${fmtNum(signals.erp?.y10, 3)}%` },
                { label: 'PE 来源', value: signals.erp?.pe_source === 'fallback' ? '乐咕静态 PE 兜底' : (signals.erp?.pe_source || '—') },
                { label: '可用月数 / 最少', value: `${signals.erp?.usable_periods ?? '—'} / ${signals.erp?.min_periods ?? '—'}` },
                { label: '数据日期 / 龄', value: `${fmtDate(signals.erp?.data_date)} · ${signals.erp?.age_days ?? '—'} 天` },
              ]}
            />
            <div className="small muted" style={{ marginTop: 6 }}>{(signals.erp?.reasons || []).join('；')}</div>
          </div>
          <div>
            <div className="section-title">趋势四条件</div>
            <KeyValue
              items={[
                { label: '指数', value: signals.trend?.index_ref || '—' },
                { label: '最新收盘', value: fmtNum(signals.trend?.latest_close, 2) },
              ]}
            />
            <div className="stack" style={{ gap: 4, marginTop: 6 }}>
              {(signals.trend?.components || []).map((comp: any, idx: number) => (
                <div key={idx} className="row between small">
                  <span>{TREND_COMPONENT_LABELS[comp.name] || comp.name}</span>
                  <span className="row" style={{ gap: 6 }}>
                    <span className="muted">
                      {comp.kind === 'ma_gt_ma'
                        ? `MA${comp.fast} ${fmtNum(comp.fast_ma, 1)} / MA${comp.slow} ${fmtNum(comp.slow_ma, 1)}`
                        : `MA${comp.window} ${fmtNum(comp.ma, 1)}`}
                    </span>
                    <Badge tone={comp.condition ? 'good' : 'muted'}>{comp.condition ? '成立' : '不成立'}</Badge>
                  </span>
                </div>
              ))}
            </div>
          </div>
          <div>
            <div className="section-title">风险状态</div>
            <KeyValue
              items={[
                { label: '市场回撤（252日）', value: fmtPct(signals.risk_state?.market_drawdown) },
                { label: '回撤得分', value: fmtNum(signals.risk_state?.market_drawdown_score, 3) },
                { label: '20日波动率（年化）', value: `${fmtNum(signals.risk_state?.volatility, 2)}%` },
                { label: '波动得分', value: fmtNum(signals.risk_state?.volatility_score, 3) },
                { label: '权重', value: `回撤 ${fmtPct(signals.risk_state?.weights?.drawdown, 0)} / 波动 ${fmtPct(signals.risk_state?.weights?.volatility, 0)}` },
                { label: '数据日期 / 龄', value: `${fmtDate(signals.risk_state?.data_date)} · ${signals.risk_state?.age_days ?? '—'} 天` },
              ]}
            />
            <div className="small muted" style={{ marginTop: 6 }}>{(signals.risk_state?.reasons || []).join('；')}</div>
          </div>
        </div>
      </Card>

      <div className="grid grid-main">
        <Card title="决策诊断与解释" subtitle="每条结论均可追溯到信号、预算、护栏与调仓约束">
          <details open>
            <summary className="small muted" style={{ cursor: 'pointer', marginBottom: 8 }}>原因链（{data?.reasons?.length || 0} 条）</summary>
            <div className="stack" style={{ gap: 6 }}>
              {(data?.reasons || []).map((r: string, i: number) => (
                <div key={i} className="small" style={{ padding: '4px 0', borderBottom: '1px dashed #ece6d9' }}>{r}</div>
              ))}
            </div>
          </details>
          {data?.valuation_incomplete?.any && (
            <div className="warn-box" style={{ marginTop: 12 }}>
              估值不完整：核心缺价 {data.valuation_incomplete.core_missing_prices?.join('、') || '无'}；非核心缺价 {data.valuation_incomplete.non_core_missing_prices?.join('、') || '无'}
            </div>
          )}
        </Card>

        <Card title="最近决策日志" subtitle="重新计算生成新快照，不改写历史记录">
          {history.length === 0 ? (
            <div className="small muted">尚无落库决策；点击「生成并落库」写入第一条快照。</div>
          ) : (
            <div className="table-wrap">
              <table className="table compact">
                <thead><tr><th>#</th><th>数据日</th><th>状态</th><th className="num">目标</th><th className="num">订单</th><th>生成时间</th></tr></thead>
                <tbody>
                  {history.map((h: any) => (
                    <tr key={h.id}>
                      <td className="mono">{h.id}</td>
                      <td>{fmtDate(h.as_of)}</td>
                      <td><Badge tone={statusTone(h.status)}>{h.status}</Badge></td>
                      <td className="num">{fmtPct(h.equity_target)}</td>
                      <td className="num">{h.orders_count}</td>
                      <td className="small muted">{fmtTime(h.generated_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>
    </div>
  )
}
