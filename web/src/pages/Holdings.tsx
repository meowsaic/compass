import { useEffect, useMemo, useState } from 'react'
import { api, fmtDate, fmtMoney, fmtNum, fmtPct, fmtSigned, statusTone } from '../api'
import { Badge, Card, EChart, ErrorBox, KeyValue, Loading, Progress, Stat } from '../components'

const LAYER_LABELS: Record<string, string> = {
  core: '核心层',
  non_core: '非核心',
  unmapped: '无法映射',
}

const SLEEVE_LABELS: Record<string, string> = {
  a_share_broad: 'A股宽基',
  overseas_broad: '海外宽基',
  gold_commodity: '黄金商品',
  defensive: '防御',
}

const BUCKET_COLORS: Record<string, string> = {
  a_share_broad: '#0e6a5c',
  overseas_broad: '#3d7ea6',
  gold_commodity: '#c49a3a',
  defensive: '#b8b0a0',
  non_core: '#b9652a',
  unmapped: '#9a9385',
}

export default function HoldingsPage() {
  const [data, setData] = useState<any>(null)
  const [err, setErr] = useState('')
  const [msg, setMsg] = useState('')
  const [busy, setBusy] = useState(false)
  const [cashInput, setCashInput] = useState('')
  const [tx, setTx] = useState({ side: 'buy', code: '', name: '', shares: '', price: '', fee: '0', date: '', note: '' })
  const [flow, setFlow] = useState({ date: new Date().toISOString().slice(0, 10), amount: '', note: '' })

  const load = async () => {
    setErr('')
    try {
      const payload = await api('/api/holdings')
      setData(payload)
      setCashInput(String(payload.cash ?? 0))
    } catch (e: any) {
      setErr(e.message || '加载失败')
    }
  }

  useEffect(() => { load() }, [])

  const addTx = async () => {
    setMsg('')
    try {
      await api('/api/portfolio/transactions', {
        method: 'POST',
        body: {
          side: tx.side,
          code: tx.code.trim(),
          name: tx.name.trim(),
          shares: Number(tx.shares),
          price: Number(tx.price),
          fee: Number(tx.fee || 0),
          date: tx.date || null,
          note: tx.note,
          market: null,
          bucket: '',
        },
      })
      setTx({ side: 'buy', code: '', name: '', shares: '', price: '', fee: '0', date: '', note: '' })
      setMsg('交易已录入')
      await load()
    } catch (e: any) {
      setErr(e.message || '录入失败')
    }
  }

  const removeTx = async (id: string) => {
    setErr('')
    try {
      await api(`/api/portfolio/transactions/${encodeURIComponent(id)}`, { method: 'DELETE' })
      setMsg('交易已删除')
      await load()
    } catch (e: any) {
      setErr(e.message || '删除失败')
    }
  }

  const saveCash = async () => {
    setErr('')
    try {
      await api('/api/portfolio/cash', { method: 'PUT', body: { amount: Number(cashInput) } })
      setMsg('现金已更新')
      await load()
    } catch (e: any) {
      setErr(e.message || '现金更新失败')
    }
  }

  const addFlow = async () => {
    setErr('')
    try {
      await api('/api/portfolio/flows', {
        method: 'POST',
        body: { date: flow.date, amount: Number(flow.amount), note: flow.note },
      })
      setFlow({ date: new Date().toISOString().slice(0, 10), amount: '', note: '' })
      setMsg('外部资金流已记录')
      await load()
    } catch (e: any) {
      setErr(e.message || '记录失败')
    }
  }

  const removeFlow = async (id: number) => {
    try {
      await api(`/api/portfolio/flows/${id}`, { method: 'DELETE' })
      await load()
    } catch (e: any) {
      setErr(e.message || '删除失败')
    }
  }

  const refreshQuotes = async () => {
    setBusy(true)
    setMsg('正在刷新持仓行情…')
    try {
      const task = await api('/api/tasks/quotes', { method: 'POST' })
      let current = task
      for (let i = 0; i < 60; i += 1) {
        if (current.status === 'completed' || current.status === 'failed') break
        await new Promise((resolve) => setTimeout(resolve, 1000))
        current = await api(`/api/tasks/${current.id}`)
      }
      if (current.status === 'failed') setErr(current.error?.message || '刷新失败')
      else setMsg('行情已刷新')
      await load()
    } catch (e: any) {
      setErr(e.message || '刷新失败')
    } finally {
      setBusy(false)
    }
  }

  const donutOption = useMemo(() => {
    const buckets = data?.buckets || {}
    const items = [
      { name: 'A股宽基', value: Number(buckets.a_share_broad?.current_value || 0), itemStyle: { color: BUCKET_COLORS.a_share_broad } },
      { name: '海外宽基', value: Number(buckets.overseas_broad?.current_value || 0), itemStyle: { color: BUCKET_COLORS.overseas_broad } },
      { name: '黄金商品', value: Number(buckets.gold_commodity?.current_value || 0), itemStyle: { color: BUCKET_COLORS.gold_commodity } },
      { name: '防御/现金', value: Number(buckets.defensive?.current_value || 0), itemStyle: { color: BUCKET_COLORS.defensive } },
      { name: '非核心', value: Number(data?.non_core_value || 0), itemStyle: { color: BUCKET_COLORS.non_core } },
      { name: '无法映射', value: Number(data?.unmapped_value || 0), itemStyle: { color: BUCKET_COLORS.unmapped } },
    ].filter((x) => x.value > 0)
    return {
      tooltip: { trigger: 'item', formatter: (p: any) => `${p.name}<br/>${fmtMoney(p.value)} · ${p.percent}%` },
      legend: { bottom: 0, textStyle: { fontSize: 11, color: '#756f62' } },
      series: [
        {
          type: 'pie',
          radius: ['52%', '74%'],
          center: ['50%', '44%'],
          itemStyle: { borderColor: '#fffdf8', borderWidth: 2, borderRadius: 4 },
          label: { show: false },
          data: items.length ? items : [{ name: '暂无持仓', value: 1, itemStyle: { color: '#e6dfd2' } }],
        },
      ],
    }
  }, [data])

  if (!data && !err) return <Loading text="正在加载持仓…" />
  if (err && !data) return <ErrorBox message={err} onRetry={load} />

  const buckets = data?.buckets || {}
  const holdings = data?.holdings || []
  const orders = data?.orders || []
  const guardrail = data?.guardrail || {}
  const transactions = data?.transactions || []
  const flows = data?.flows || []

  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <div className="eyebrow">PORTFOLIO LEDGER</div>
          <h1>实盘持仓</h1>
          <p className="sub">交易账本 + 实时行情估值；核心 / 非核心 / 无法映射分层，非核心与未登记持仓只展示、不自动清仓。数据日 {fmtDate(data?.as_of)}</p>
        </div>
        <div className="head-actions">
          <button className="btn" onClick={refreshQuotes} disabled={busy}>{busy ? '刷新中…' : '刷新行情'}</button>
          <button className="btn" onClick={load}>刷新</button>
        </div>
      </div>

      {msg && <div className="info-box">{msg}</div>}
      {err && <ErrorBox message={err} onRetry={load} />}
      {!data?.has_account && (
        <div className="warn-box">尚未建立账户记录：可先在下方设置现金余额，再录入交易。</div>
      )}

      <div className="grid grid-4">
        <Stat label="总资产" value={fmtMoney(data?.total_assets)} sub={`持仓 ${fmtMoney(data?.holdings_value)} · 现金 ${fmtMoney(data?.cash)}`} />
        <Stat label="核心权益仓位" value={fmtPct(data?.equity_weight)} sub={`目标 ${fmtPct(data?.equity_target)} · 执行 ${fmtPct(data?.execution_target)}`} />
        <Stat label="组合净值回撤" value={fmtPct(data?.drawdown)} sub={`护栏 ${guardrail.status || 'unavailable'} · ${guardrail.name || ''}`} tone={guardrail.status === 'triggered' ? 'bad' : undefined} />
        <Stat label="非核心 / 无法映射" value={fmtMoney(data?.non_core_value)} sub={`无法映射 ${fmtMoney(data?.unmapped_value)}`} />
      </div>

      <div className="grid grid-main">
        <Card title="持仓明细" subtitle="核心层目标与当前偏离以最新决策快照为基准；同暴露替代持仓不强制换仓">
          {holdings.length === 0 ? (
            <div className="state-box state-empty">
              <div className="empty-title">暂无持仓</div>
              <div className="empty-hint">在下方录入第一笔买入交易或设置现金余额。</div>
            </div>
          ) : (
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th>分层</th><th>代码</th><th>名称</th><th className="num">份额</th><th className="num">成本</th>
                    <th className="num">现价</th><th className="num">市值</th><th className="num">权重</th><th className="num">盈亏</th>
                    <th className="num">目标权重</th><th className="num">偏离金额</th>
                  </tr>
                </thead>
                <tbody>
                  {holdings.map((h: any) => (
                    <tr key={h.code}>
                      <td>
                        <Badge tone={h.classification === 'core' ? 'accent' : h.classification === 'non_core' ? 'copper' : 'muted'}>
                          {LAYER_LABELS[h.classification] || h.classification}
                        </Badge>
                        {h.role === 'core_substitute' && <div className="small muted">同暴露替代</div>}
                      </td>
                      <td className="mono">{h.code}</td>
                      <td className="strong">{h.name}</td>
                      <td className="num">{Number(h.shares).toLocaleString('zh-CN')}</td>
                      <td className="num">{fmtNum(h.avg_cost, 4)}</td>
                      <td className="num">{h.price_missing ? <Badge tone="warn">缺价</Badge> : fmtNum(h.price, 4)}</td>
                      <td className="num">{fmtMoney(h.value)}</td>
                      <td className="num">{fmtPct(h.weight)}</td>
                      <td className={`num ${h.pnl != null ? (h.pnl >= 0 ? 'tone-good' : 'tone-bad') : ''}`}>{fmtSigned(h.pnl, 2)}</td>
                      <td className="num">{h.classification === 'core' ? fmtPct(h.target_weight) : '—'}</td>
                      <td className="num">{fmtMoney(h.deviation_amount)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="small muted" style={{ marginTop: 10 }}>
            分层规则：核心层含 A 股宽基 / 海外宽基（可选）/ 黄金商品（可选）/ 防御工具；建议层与观察标的为非核心；未登记标的为无法映射。缺价持仓不静默按成本价生成交易单。
          </div>
        </Card>

        <div className="stack">
          <Card title="当前资产结构" subtitle={`总资产 ${fmtMoney(data?.total_assets)}`}>
            <EChart option={donutOption} height={230} />
          </Card>
          <Card title="核心子仓 vs 目标">
            {Object.keys(SLEEVE_LABELS).map((id) => {
              const b = buckets[id] || {}
              return (
                <div key={id} className="bar-row">
                  <span className="bar-label">{SLEEVE_LABELS[id]}</span>
                  <Progress value={b.current_weight} max={Math.max(0.5, b.target_weight || 0.5)} />
                  <span className="bar-val">{fmtPct(b.current_weight)} / {fmtPct(b.target_weight)}</span>
                </div>
              )
            })}
            <div className="rule" />
            <KeyValue
              items={[
                { label: '核心持仓市值', value: fmtMoney(data?.core_value) },
                { label: '当前核心权益', value: fmtPct(data?.current_equity) },
                { label: '目标执行仓位', value: fmtPct(data?.execution_target) },
                { label: '权益估值完整性', value: data?.valuation_incomplete?.any ? '存在缺价' : '完整' },
              ]}
            />
          </Card>
        </div>
      </div>

      {orders.length > 0 && (
        <Card title="待执行核心建议单（来自最新决策）" subtitle="仅提示，不自动下单；执行后请在下方录入真实交易">
          <div className="table-wrap">
            <table className="table compact">
              <thead><tr><th>方向</th><th>代码</th><th>名称</th><th className="num">份额</th><th className="num">参考价</th><th className="num">金额</th><th>原因</th></tr></thead>
              <tbody>
                {orders.map((o: any, i: number) => (
                  <tr key={i}>
                    <td><Badge tone={o.side === 'buy' ? 'good' : 'warn'}>{o.side === 'buy' ? '买入' : '卖出'}</Badge></td>
                    <td className="mono">{o.code}</td><td>{o.name}</td>
                    <td className="num">{Number(o.shares).toLocaleString('zh-CN')}</td>
                    <td className="num">{fmtNum(o.price, 4)}</td>
                    <td className="num">{fmtMoney(o.notional)}</td>
                    <td className="small muted">{o.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      <div className="grid grid-2">
        <Card title="录入交易" subtitle="买入成本含费用；卖出按移动平均成本结转；账本会校验不会超卖">
          <div className="form-grid">
            <div className="field"><label>方向</label>
              <select className="input" value={tx.side} onChange={(e) => setTx({ ...tx, side: e.target.value })}>
                <option value="buy">买入</option><option value="sell">卖出</option>
              </select>
            </div>
            <div className="field"><label>代码</label><input className="input" value={tx.code} onChange={(e) => setTx({ ...tx, code: e.target.value })} placeholder="如 510300" /></div>
            <div className="field"><label>名称（可选）</label><input className="input" value={tx.name} onChange={(e) => setTx({ ...tx, name: e.target.value })} placeholder="自动从登记表识别" /></div>
            <div className="field"><label>份额</label><input className="input" type="number" value={tx.shares} onChange={(e) => setTx({ ...tx, shares: e.target.value })} /></div>
            <div className="field"><label>价格</label><input className="input" type="number" step="0.001" value={tx.price} onChange={(e) => setTx({ ...tx, price: e.target.value })} /></div>
            <div className="field"><label>费用</label><input className="input" type="number" value={tx.fee} onChange={(e) => setTx({ ...tx, fee: e.target.value })} /></div>
            <div className="field"><label>日期</label><input className="input" type="date" value={tx.date} onChange={(e) => setTx({ ...tx, date: e.target.value })} /></div>
            <div className="field"><label>备注</label><input className="input" value={tx.note} onChange={(e) => setTx({ ...tx, note: e.target.value })} /></div>
          </div>
          <div className="row" style={{ marginTop: 12 }}>
            <button className="btn btn-primary" onClick={addTx} disabled={!tx.code || !tx.shares || !tx.price}>保存交易</button>
            <span className="small muted">代码 6 位；交易日期留空则使用今天。</span>
          </div>

          <div className="rule" />
          <div className="form-grid" style={{ gridTemplateColumns: '1fr auto' }}>
            <div className="field"><label>账户现金余额</label><input className="input" type="number" value={cashInput} onChange={(e) => setCashInput(e.target.value)} /></div>
            <button className="btn" onClick={saveCash}>更新现金</button>
          </div>
        </Card>

        <Card title="交易记录" subtitle={`共 ${transactions.length} 笔；删除交易会重新校验账本`}>
          {transactions.length === 0 ? (
            <div className="small muted">暂无交易记录。</div>
          ) : (
            <div className="table-wrap" style={{ maxHeight: 320, overflowY: 'auto' }}>
              <table className="table compact">
                <thead><tr><th>日期</th><th>方向</th><th>代码</th><th className="num">份额</th><th className="num">价格</th><th className="num">费用</th><th>备注</th><th /></tr></thead>
                <tbody>
                  {transactions.map((t: any) => (
                    <tr key={t.id}>
                      <td>{fmtDate(t.date)}</td>
                      <td><Badge tone={t.side === 'buy' ? 'good' : 'warn'}>{t.side === 'buy' ? '买' : '卖'}</Badge></td>
                      <td className="mono">{t.code}</td>
                      <td className="num">{Number(t.shares).toLocaleString('zh-CN')}</td>
                      <td className="num">{fmtNum(t.price, 4)}</td>
                      <td className="num">{fmtNum(t.fee, 2)}</td>
                      <td className="small muted">{t.note}</td>
                      <td><button className="btn btn-sm btn-danger" onClick={() => removeTx(t.id)}>删除</button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>

      <Card title="外部资金流记录" subtitle="入金为正、出金为负；ETF 买卖属于内部交易不记入此表。用于未来计算资金流调整后的组合净值。">
        <div className="form-grid" style={{ gridTemplateColumns: '150px 150px 1fr auto' }}>
          <div className="field"><label>日期</label><input className="input" type="date" value={flow.date} onChange={(e) => setFlow({ ...flow, date: e.target.value })} /></div>
          <div className="field"><label>金额（+入金 / -出金）</label><input className="input" type="number" value={flow.amount} onChange={(e) => setFlow({ ...flow, amount: e.target.value })} /></div>
          <div className="field"><label>备注</label><input className="input" value={flow.note} onChange={(e) => setFlow({ ...flow, note: e.target.value })} /></div>
          <button className="btn" onClick={addFlow} disabled={!flow.date || !flow.amount}>记录资金流</button>
        </div>
        {flows.length > 0 && (
          <div className="table-wrap" style={{ marginTop: 12 }}>
            <table className="table compact">
              <thead><tr><th>日期</th><th className="num">金额</th><th>备注</th><th /></tr></thead>
              <tbody>
                {flows.map((f: any) => (
                  <tr key={f.id}>
                    <td>{fmtDate(f.date)}</td>
                    <td className="num">{fmtSigned(f.amount, 2)}</td>
                    <td>{f.note}</td>
                    <td><button className="btn btn-sm btn-danger" onClick={() => removeFlow(f.id)}>删除</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  )
}
