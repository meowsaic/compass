import { useEffect, useMemo, useState } from 'react'
import { api, fmtDate, fmtMoney, fmtNum, fmtPct, fmtTime } from '../api'
import { Badge, Card, EChart, EmptyState, ErrorBox, KeyValue, Loading, rangeZoom, Stat } from '../components'

const SEGMENTS = [
  { id: 'full', label: '全样本' },
  { id: 'design', label: '设计期' },
  { id: 'validation', label: '验证期' },
]

export default function BacktestPage() {
  const [payload, setPayload] = useState<any>(null)
  const [info, setInfo] = useState<any>(null)
  const [history, setHistory] = useState<any[]>([])
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const [taskMsg, setTaskMsg] = useState('')
  const [loaded, setLoaded] = useState(false)

  const load = async () => {
    setErr('')
    try {
      const data = await api('/api/backtest')
      setPayload(data.backtest)
      setInfo(data.info)
      setHistory(data.history || [])
      setLoaded(true)
    } catch (e: any) {
      setErr(e.message || '加载失败')
      setLoaded(true)
    }
  }

  useEffect(() => { load() }, [])

  const run = async () => {
    setBusy(true)
    setTaskMsg('正在提交回测任务…')
    try {
      let current = await api('/api/tasks/backtest', { method: 'POST' })
      for (let i = 0; i < 240; i += 1) {
        if (['completed', 'partial', 'failed'].includes(current.status)) break
        await new Promise((resolve) => setTimeout(resolve, 1500))
        current = await api(`/api/tasks/${current.id}`)
        const log = current.logs?.length ? current.logs[current.logs.length - 1]?.message : ''
        setTaskMsg(log || current.message || current.status)
      }
      if (current.status === 'failed') {
        setErr(current.error?.message || '回测失败')
      } else {
        setTaskMsg('回测完成')
        await load()
      }
    } catch (e: any) {
      setErr(e.message || '回测失败')
    } finally {
      setBusy(false)
    }
  }

  const navOption = useMemo(() => {
    const s = payload?.series
    if (!s) return {}
    const fmt = (v: number) => Number(v).toFixed(3)
    return {
      grid: { left: 56, right: 26, top: 36, bottom: 64 },
      tooltip: { trigger: 'axis', valueFormatter: (v: any) => Number(v).toFixed(3) },
      legend: { top: 0, textStyle: { fontSize: 11, color: '#756f62' } },
      dataZoom: s.dates?.length > 1 ? rangeZoom({ color: '#0e6a5c' }) : undefined,
      xAxis: { type: 'category', data: s.dates, axisLabel: { fontSize: 10, color: '#756f62', formatter: (v: string) => v.slice(0, 7) } },
      yAxis: { type: 'value', scale: true, axisLabel: { fontSize: 10, color: '#756f62' }, splitLine: { lineStyle: { color: '#eee7da' } } },
      series: [
        { name: '核心策略', type: 'line', showSymbol: false, data: s.nav.map(fmt), lineStyle: { color: '#0e6a5c', width: 2.2 }, z: 3 },
        { name: '沪深300全收益', type: 'line', showSymbol: false, data: s.benchmarks?.csi300?.nav?.map(fmt), lineStyle: { color: '#b9652a', width: 1.3 }, z: 1 },
        { name: '中债新综合', type: 'line', showSymbol: false, data: s.benchmarks?.bond?.nav?.map(fmt), lineStyle: { color: '#3d7ea6', width: 1.8 }, z: 2 },
        { name: '静态30/70', type: 'line', showSymbol: false, data: s.benchmarks?.static_30_70?.nav?.map(fmt), lineStyle: { color: '#8b5fbf', width: 1.3, type: 'dashed' }, z: 1 },
      ],
    }
  }, [payload])

  const ddOption = useMemo(() => {
    const s = payload?.series
    if (!s) return {}
    const limit = Number(payload?.constraints?.max_drawdown_limit || 0.25) * 100
    return {
      grid: { left: 52, right: 26, top: 24, bottom: 64 },
      tooltip: { trigger: 'axis', valueFormatter: (v: any) => `${Number(v).toFixed(2)}%` },
      dataZoom: s.dates?.length > 1 ? rangeZoom({ color: '#b03a32', soft: 'rgba(176,58,50,0.10)' }) : undefined,
      xAxis: { type: 'category', data: s.dates, axisLabel: { fontSize: 10, color: '#756f62', formatter: (v: string) => v.slice(0, 7) } },
      yAxis: { type: 'value', max: 0, axisLabel: { fontSize: 10, color: '#756f62', formatter: (v: any) => `${v}%` }, splitLine: { lineStyle: { color: '#eee7da' } } },
      series: [
        {
          name: '策略回撤',
          type: 'line',
          showSymbol: false,
          data: s.drawdown.map((v: number) => Number((-v * 100).toFixed(2))),
          lineStyle: { color: '#b03a32', width: 1.6 },
          areaStyle: { color: 'rgba(176,58,50,0.12)' },
          markLine: {
            silent: true,
            symbol: 'none',
            data: [{ yAxis: -limit, label: { formatter: `硬线 -${limit}%`, fontSize: 10, color: '#b03a32' }, lineStyle: { color: '#b03a32', type: 'dashed', width: 1.2 } }],
          },
        },
      ],
    }
  }, [payload])

  const equityOption = useMemo(() => {
    const s = payload?.series
    if (!s) return {}
    return {
      grid: { left: 52, right: 26, top: 20, bottom: 64 },
      tooltip: { trigger: 'axis', valueFormatter: (v: any) => `${Number(v).toFixed(1)}%` },
      dataZoom: s.dates?.length > 1 ? rangeZoom({ color: '#0e6a5c' }) : undefined,
      xAxis: { type: 'category', data: s.dates, axisLabel: { fontSize: 10, color: '#756f62', formatter: (v: string) => v.slice(0, 7), hideOverlap: true } },
      yAxis: { type: 'value', min: 0, max: 100, axisLabel: { fontSize: 10, color: '#756f62', formatter: (v: any) => `${v}%` }, splitLine: { lineStyle: { color: '#eee7da' } } },
      series: [
        {
          name: '核心权益仓位',
          type: 'line',
          showSymbol: false,
          data: s.equity_weight.map((v: number) => Number((v * 100).toFixed(2))),
          lineStyle: { color: '#0e6a5c', width: 1.6 },
          areaStyle: { color: 'rgba(14,106,92,0.12)' },
          markLine: {
            silent: true,
            symbol: 'none',
            data: [{ yAxis: 80, label: { formatter: '上限 80%', fontSize: 10, color: '#756f62' }, lineStyle: { color: '#cec4b1', type: 'dashed' } }],
          },
        },
      ],
    }
  }, [payload])

  if (!loaded) return <Loading text="正在加载核心回测…" />
  if (err && !payload) {
    return (
      <div className="stack">
        <ErrorBox message={err} onRetry={load} />
      </div>
    )
  }
  if (!payload) {
    return (
      <div className="stack">
        <div className="page-head">
          <div>
            <div className="eyebrow">CORE BACKTEST</div>
            <h1>核心回测</h1>
            <p className="sub">仅核心层场内 ETF + 现金；与实盘共用信号、预算、护栏与调仓领域函数；月末信号、T+1 执行、费用与手数完整模拟。</p>
          </div>
        </div>
        {err && <ErrorBox message={err} />}
        {taskMsg && <div className="info-box">{taskMsg}</div>}
        <Card>
          <EmptyState
            title="尚无核心回测结果"
            hint="点击运行将生成全样本 / 设计期 / 验证期指标，并与沪深300全收益、中债-新综合及静态股债组合对比；结果写入回测日志。"
            action={<button className="btn btn-primary" onClick={run} disabled={busy}>{busy ? '回测运行中…' : '运行核心回测'}</button>}
          />
        </Card>
      </div>
    )
  }

  const m = payload.metrics || {}
  const benchmarks = payload.benchmarks || {}
  const stats = payload.stats || {}
  const constraints = payload.constraints || {}
  const full = m.full || {}
  const validation = m.validation || {}

  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <div className="eyebrow">CORE BACKTEST</div>
          <h1>核心回测</h1>
          <p className="sub">
            区间 {fmtDate(payload.start)} ~ {fmtDate(payload.end)} · 生成于 {fmtTime(payload.generated_at)} · 策略指纹 <span className="mono">{String(payload.policy_fingerprint || '').slice(0, 10)}</span>
          </p>
        </div>
        <div className="head-actions">
          {taskMsg && <span className="small muted">{taskMsg}</span>}
          <button className="btn" onClick={load}>刷新</button>
          <button className="btn btn-primary" onClick={run} disabled={busy}>{busy ? '回测运行中…' : '重新运行'}</button>
        </div>
      </div>
      {err && <ErrorBox message={err} onRetry={load} />}

      <Card className="hero">
        <div className="hero-grid">
          <div className="hero-target">
            <div className="eyebrow">GATE CHECK · 回撤硬线 {fmtPct(constraints.max_drawdown_limit, 0)}</div>
            <div className="big">{constraints.gate_passed ? '通过' : '未通过'}</div>
            <div className="sub">
              策略为生门检查：全样本与验证期最大回撤均需 ≤ {fmtPct(constraints.max_drawdown_limit, 0)}，且无约束违规。
            </div>
            <div className="row" style={{ marginTop: 10 }}>
              <Badge tone={constraints.gate_passed ? 'good' : 'bad'}>{constraints.gate_passed ? '可进入默认入口' : '需调整参数'}</Badge>
              <Badge>实际最大回撤 {fmtPct(constraints.max_drawdown_realized)}</Badge>
            </div>
          </div>
          <div className="stat">
            <div className="stat-label">全样本年化</div>
            <div className="stat-value">{fmtPct(full.cagr)}</div>
            <div className="stat-sub">最大回撤 {fmtPct(full.max_drawdown)} · Sharpe {fmtNum(full.sharpe)}</div>
          </div>
          <div className="stat">
            <div className="stat-label">验证期年化</div>
            <div className="stat-value">{fmtPct(validation.cagr)}</div>
            <div className="stat-sub">最大回撤 {fmtPct(validation.max_drawdown)} · 平均权益 {fmtPct(validation.avg_equity_weight)}</div>
          </div>
          <div className="stat">
            <div className="stat-label">对照基准（全样本）</div>
            <div className="stat-value" style={{ fontSize: 19 }}>
              中债新综合 {fmtPct(benchmarks.bond?.metrics?.full?.cagr)}
            </div>
            <div className="stat-sub">
              沪深300全收益 {fmtPct(benchmarks.csi300?.metrics?.full?.cagr)} · 静态30/70 {fmtPct(benchmarks.static_30_70?.metrics?.full?.cagr)} · 50/50 {fmtPct(benchmarks.static_50_50?.metrics?.full?.cagr)}
            </div>
          </div>
        </div>
      </Card>

      {!constraints.gate_passed && (
        <div className="bad-box">生门未通过：{(constraints.gate_failures || []).join('；') || '存在约束违规'}</div>
      )}

      <div className="grid grid-4">
        <Stat label="成交笔数" value={stats.trades ?? '—'} sub={`未执行订单 ${stats.pending_unexecuted_orders ?? 0} · 跳过 ${stats.skipped_orders ?? 0}`} />
        <Stat label="累计费用" value={fmtMoney(stats.total_fees)} sub={`年化换手 ${fmtNum(stats.annual_turnover, 2)}x`} />
        <Stat label="护栏触发月份" value={stats.guardrail_active_months ?? 0} sub={`20%+ 硬约束月份 ${stats.breached_months ?? 0}`} tone={stats.guardrail_active_months > 0 ? 'warn' : undefined} />
        <Stat label="再入场次数" value={stats.reentry_count ?? 0} sub="满足滞回、分数与最小间隔后每月 ≤ +10pp" />
      </div>

      <div className="grid grid-2">
        <Card title="净值对比" subtitle="核心策略 vs 沪深300全收益（价格+固定股息） vs 中债-新综合财富指数 vs 静态 30/70（月初再平衡、无费用）；拖动底部时间条可缩放区间" className="chart-card">
          <EChart option={navOption} height={320} />
        </Card>
        <Card title="策略回撤路径" subtitle={`逐日组合净值回撤（资金流调整 TWR）；硬线 -${Math.round((constraints.max_drawdown_limit || 0.25) * 100)}%；拖动底部时间条可缩放区间`} className="chart-card">
          <EChart option={ddOption} height={320} />
        </Card>
      </div>

      <div className="grid grid-main">
        <Card title="核心权益仓位路径" subtitle="月末信号决定目标、T+1 执行；0–80% 约束由执行层逐笔校验；拖动底部时间条可缩放区间" className="chart-card">
          <EChart option={equityOption} height={280} />
        </Card>
        <Card title="分段指标对比" subtitle="全样本 / 设计期 / 验证期；验证期不参与调参">
          <div className="table-wrap">
            <table className="table compact">
              <thead>
                <tr><th>组合</th><th>区间</th><th className="num">CAGR</th><th className="num">波动</th><th className="num">Sharpe</th><th className="num">最大回撤</th><th className="num">Calmar</th></tr>
              </thead>
              <tbody>
                {SEGMENTS.map((seg) => {
                  const sm = m[seg.id] || {}
                  return (
                    <tr key={`s-${seg.id}`}>
                      <td className="strong" style={{ whiteSpace: 'nowrap' }}>核心策略</td><td style={{ whiteSpace: 'nowrap' }}>{seg.label}</td>
                      <td className="num">{fmtPct(sm.cagr)}</td><td className="num">{fmtPct(sm.vol)}</td>
                      <td className="num">{fmtNum(sm.sharpe)}</td><td className="num">{fmtPct(sm.max_drawdown)}</td><td className="num">{fmtNum(sm.calmar)}</td>
                    </tr>
                  )
                })}
                {Object.entries(benchmarks || {}).map(([key, b]: [string, any]) => {
                  const bench = b || {}
                  return SEGMENTS.map((seg, idx) => {
                    const bm = bench.metrics?.[seg.id] || {}
                    return (
                      <tr key={`${key}-${seg.id}`}>
                        {idx === 0 && <td rowSpan={3} className="strong" style={{ whiteSpace: 'nowrap' }}>{bench.name || key}</td>}
                        <td style={{ whiteSpace: 'nowrap' }}>{seg.label}</td>
                        <td className="num">{fmtPct(bm.cagr)}</td><td className="num">{fmtPct(bm.vol)}</td>
                        <td className="num">{fmtNum(bm.sharpe)}</td><td className="num">{fmtPct(bm.max_drawdown)}</td><td className="num">{fmtNum(bm.calmar)}</td>
                      </tr>
                    )
                  })
                })}
              </tbody>
            </table>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            策略平均权益：全样本 {fmtPct(full.avg_equity_weight)} · 验证期 {fmtPct(validation.avg_equity_weight)}；0% 仓位月份占比 {fmtPct(full.pct_months_zero_equity, 0)}，满仓 80% 月份占比 {fmtPct(full.pct_months_cap_equity, 0)}。
          </div>
        </Card>
      </div>

      <div className="grid grid-2">
        <Card title="策略年度收益" subtitle="按自然年复利；仅展示已完整经历年度或截至最新">
          <div className="table-wrap">
            <table className="table compact">
              <thead><tr><th>年度</th><th className="num">策略收益</th></tr></thead>
              <tbody>
                {Object.entries(full.yearly_returns || {}).map(([year, ret]: [string, any]) => (
                  <tr key={year}><td>{year}</td><td className={`num ${ret >= 0 ? 'tone-good' : 'tone-bad'}`}>{fmtPct(ret)}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        <Card title="假设与约束检查" subtitle="结果依赖以下口径；敏感性测试见策略探索报告">
          <div className="stack" style={{ gap: 10 }}>
            <div className={constraints.violations?.length ? 'bad-box' : 'info-box'}>
              约束违规：{constraints.violations?.length ? JSON.stringify(constraints.violations) : '无（无负现金、无卖超、权益仓位处于 0–80%）'}
            </div>
            <KeyValue
              items={[
                { label: '价格代理', value: payload.assumptions?.price_proxy },
                { label: '费率假设', value: `年化代理费 ${fmtPct(payload.assumptions?.proxy_fee_annual)} + 成交费率 ${fmtPct(payload.assumptions?.fee_rate, 2)} / 成本倍数 ${payload.assumptions?.cost_multiplier ?? 1}` },
                { label: '股息假设', value: payload.assumptions?.dividend_yield_basis || `固定年化 ${fmtPct(payload.assumptions?.dividend_yield_annual, 1)}` },
                { label: '现金收益', value: payload.assumptions?.cash_yield_basis ? `${payload.assumptions.cash_yield_basis}（期间均值 ${fmtPct(payload.assumptions?.cash_yield, 2)}）` : fmtPct(payload.assumptions?.cash_yield) },
                { label: '执行与结算', value: '月末收盘生成 → 下一交易日收盘执行（T+1）' },
                { label: '对照基准', value: payload.assumptions?.benchmarks },
                { label: '护栏来源', value: payload.assumptions?.drawdown_source },
                { label: '初始资金', value: fmtMoney(payload.initial_capital) },
              ]}
            />
            <details>
              <summary className="small muted" style={{ cursor: 'pointer' }}>数据口径说明（{payload.data_notes?.length || 0} 条）</summary>
              <ul className="small muted" style={{ margin: '8px 0 0', paddingLeft: 18 }}>
                {(payload.data_notes || []).map((n: string, i: number) => <li key={i}>{n}</li>)}
              </ul>
            </details>
          </div>
        </Card>
      </div>

      <Card title="月末决策轨迹（最近 14 期）" subtitle="每期记录风险分数、回撤、护栏、目标与执行目标；点击可查看完整 JSON 产物">
        <div className="table-wrap">
          <table className="table compact">
            <thead>
              <tr><th>决策日</th><th className="num">风险分数</th><th className="num">组合回撤</th><th>护栏</th><th className="num">预算目标</th><th className="num">执行目标</th><th className="num">当前权益</th><th className="num">订单</th><th>再入场</th></tr>
            </thead>
            <tbody>
              {(payload.decisions || []).slice(-14).reverse().map((d: any) => (
                <tr key={d.date}>
                  <td>{fmtDate(d.date)}</td>
                  <td className="num">{fmtNum(d.risk_score, 3)}</td>
                  <td className="num">{fmtPct(d.drawdown)}</td>
                  <td><Badge tone={d.guardrail_level > 0 ? 'bad' : d.guardrail_status === 'unavailable' ? 'warn' : 'good'}>{d.guardrail_status === 'ok' && !d.guardrail_level ? '正常' : d.guardrail_level ? `L${d.guardrail_level}` : d.guardrail_status}</Badge></td>
                  <td className="num">{fmtPct(d.budget_target)}</td>
                  <td className="num strong">{fmtPct(d.execution_target)}</td>
                  <td className="num">{fmtPct(d.current_equity)}</td>
                  <td className="num">{d.orders_count}</td>
                  <td className="small">{d.reentry_status}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card title="成交记录（最近 20 笔）" subtitle={`共 ${payload.trades?.length || 0} 笔；费用计入净值，卖出回款 T+1 可用`}>
        {(payload.trades || []).length ? (
          <div className="table-wrap">
            <table className="table compact">
              <thead><tr><th>日期</th><th>方向</th><th>代码</th><th className="num">份额</th><th className="num">价格</th><th className="num">金额</th><th className="num">费用</th><th>原因</th></tr></thead>
              <tbody>
                {payload.trades.slice(-20).reverse().map((t: any, i: number) => (
                  <tr key={i}>
                    <td>{fmtDate(t.date)}</td>
                    <td><Badge tone={t.side === 'buy' ? 'good' : 'warn'}>{t.side === 'buy' ? '买入' : '卖出'}</Badge></td>
                    <td className="mono">{t.code}</td>
                    <td className="num">{Number(t.shares).toLocaleString('zh-CN')}</td>
                    <td className="num">{fmtNum(t.price, 4)}</td>
                    <td className="num">{fmtMoney(t.notional)}</td>
                    <td className="num">{fmtMoney(t.fee)}</td>
                    <td className="small muted">{t.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : <div className="small muted">区间内没有成交。</div>}
      </Card>

      {history.length > 0 && (
        <Card title="回测日志" subtitle="每次运行写入 backtest_runs，不改写历史">
          <div className="table-wrap">
            <table className="table compact">
              <thead><tr><th>#</th><th>生成时间</th><th>数据截止</th><th>策略指纹</th></tr></thead>
              <tbody>
                {history.map((h: any) => (
                  <tr key={h.id}>
                    <td className="mono">{h.id}</td><td>{fmtTime(h.generated_at)}</td><td>{fmtDate(h.data_as_of)}</td>
                    <td className="mono small">{String(h.policy_hash || '').slice(0, 12)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  )
}
