import { useEffect, useMemo, useState } from 'react'
import { api, fmtDate, fmtMoney, fmtNum, fmtPct, fmtSigned, fmtTime, statusTone } from '../api'
import { Badge, Card, EChart, ErrorBox, KeyValue, Loading, Progress, Stat } from '../components'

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
  a_share_broad: 'A股宽基',
  overseas_broad: '海外宽基（可选）',
  gold_commodity: '黄金商品（可选）',
  defensive: '防御现金/债券',
}

export default function DecisionPage() {
  const [data, setData] = useState<any>(null)
  const [history, setHistory] = useState<any[]>([])
  const [config, setConfig] = useState<any>(null)
  const [asOf, setAsOf] = useState('')
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const [toast, setToast] = useState('')

  const load = async () => {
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
    } catch (e: any) {
      setErr(e.message || '加载失败')
    }
  }

  useEffect(() => {
    load()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const generate = async () => {
    setBusy(true)
    setToast('')
    try {
      await api('/api/decision/generate', { method: 'POST', body: { as_of: asOf || null } })
      setToast('已生成并写入决策日志')
      await load()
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
          <button className="btn" onClick={load}>刷新</button>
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
            <div className="stat-sub">来源：{data?.drawdown_source || 'unavailable'} · 硬线 {fmtPct(budget?.soft_drawdown_limit ?? 0.25, 0)}</div>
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
