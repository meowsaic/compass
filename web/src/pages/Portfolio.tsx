import { useState } from 'react'
import { api, fmt, pct, shortDate, SNAPSHOT } from '../api'
import { DataTable, Drawer, ErrorBox, Loading, Metric, PageHeader, Panel, Status, usePolling } from '../components'

const emptyForm = { side: 'buy', code: '510300', shares: '', price: '', fee: '0', date: new Date().toISOString().slice(0, 10), name: '', note: '' }

export default function Portfolio() {
  const { data, error, loading, reload } = usePolling(() => api.get<any>('/api/portfolio'), [])
  const [form, setForm] = useState<any>(emptyForm)
  const [mode, setMode] = useState<'buy' | 'sell' | 'cash' | null>(null)
  const [cash, setCash] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [formError, setFormError] = useState('')
  const [toast, setToast] = useState('')
  const [deleteTarget, setDeleteTarget] = useState<any>(null)
  const totals = data?.totals || {}

  function open(side: 'buy' | 'sell') {
    setForm({ ...emptyForm, side, date: new Date().toISOString().slice(0, 10) })
    setFormError(''); setMode(side)
  }
  async function submitTx() {
    setSubmitting(true); setFormError('')
    try {
      await api.post('/api/portfolio/transactions', { ...form, shares: Number(form.shares), price: Number(form.price), fee: Number(form.fee || 0), name: form.name || undefined, note: form.note || undefined })
      setMode(null); setToast('交易已写入，持仓与成本已重算。'); reload()
    } catch (e) { setFormError(e instanceof Error ? e.message : String(e)) } finally { setSubmitting(false) }
  }
  async function submitCash() {
    setSubmitting(true); setFormError('')
    try { await api.put('/api/portfolio/cash', { amount: Number(cash) }); setMode(null); setToast('现金余额已保存。'); reload() }
    catch (e) { setFormError(e instanceof Error ? e.message : String(e)) } finally { setSubmitting(false) }
  }
  async function removeTx() {
    if (!deleteTarget) return
    setSubmitting(true)
    try { await api.del(`/api/portfolio/transactions/${deleteTarget.id}`); setDeleteTarget(null); setToast('交易已删除，相关持仓和盈亏已重算。'); reload() }
    catch (e) { alert(e instanceof Error ? e.message : String(e)) } finally { setSubmitting(false) }
  }
  async function refreshQuotes() {
    try {
      const task = await api.post<any>('/api/tasks/quotes')
      setToast(`行情任务已提交（${task.id}），可在任务中心查看。`)
    } catch (e) { alert(e instanceof Error ? e.message : String(e)) }
  }

  if (loading && !data) return <Loading />
  if (error) return <ErrorBox error={error} onRetry={reload} />
  return <>
    <PageHeader eyebrow={SNAPSHOT ? 'PORTFOLIO / 持仓快照' : 'PORTFOLIO / 实盘'} description="买入成本含费用，卖出按移动平均成本结转；无行情时按成本估值并明确标记。" actions={!SNAPSHOT && <><button className="button secondary" onClick={refreshQuotes}>刷新行情</button><button className="button secondary" onClick={() => { setCash(String(data?.cash ?? '')); setFormError(''); setMode('cash') }}>设置现金</button><button className="button primary" onClick={() => open('buy')}>录入买入</button></>} />
    {SNAPSHOT && <div className="notice info">以下为导出时的账户与持仓状态，不会随行情或交易更新；写入操作已停用。</div>}
    {toast && <div className="notice good" role="status">{toast}</div>}
    {!data?.has_account && <div className="notice warn">尚未建账。设置现金（可为 0）或录入第一笔交易后开始计算。</div>}
    <div className="metric-grid">
      <Metric label="总资产" value={fmt(totals.total_assets, 0)} unit="元" note={`持仓 ${fmt(totals.market_value, 0)} + 现金 ${fmt(totals.cash, 0)}`} />
      <Metric label="浮动盈亏" value={fmt(totals.pnl, 0)} unit="元" note={pct(totals.pnl_pct, 2, true)} tone={totals.pnl > 0 ? 'good' : totals.pnl < 0 ? 'bad' : 'default'} />
      <Metric label="已实现盈亏" value={fmt(totals.realized_pnl, 0)} unit="元" note={`累计费用 ${fmt(totals.fees, 0)} 元`} />
      <Metric label="权益仓位" value={pct(totals.equity_ratio, 1)} note={data?.has_account ? '不含债券、黄金、商品与现金' : '待建账'} />
      <Metric label="行情时间" value={shortDate(totals.quote_time)} note={totals.quote_missing?.length ? `${totals.quote_missing.length} 只按成本价估算` : '持仓行情完整'} tone={totals.quote_missing?.length ? 'warn' : 'default'} />
    </div>

    <Panel title="持仓明细" subtitle={`${data?.positions?.length || 0} 个持有标的。`}>
      <DataTable responsiveCards rows={data?.positions || []} rowKey={p => p.key} columns={[
        { key: 'code', label: '代码' }, { key: 'name', label: '名称' }, { key: 'bucket', label: '桶' },
        { key: 'shares', label: '份额', align: 'right', render: (p: any) => fmt(p.shares, 0) },
        { key: 'avg_cost', label: '成本价', align: 'right', render: (p: any) => fmt(p.avg_cost, 3) },
        { key: 'price', label: '现价/估值', align: 'right', render: (p: any) => <>{fmt(p.price, 3)}{p.quote_missing && <span className="mini-status">成本估算</span>}</> },
        { key: 'value', label: '市值(元)', align: 'right', render: (p: any) => fmt(p.value, 0) },
        { key: 'weight', label: '权重', align: 'right', render: (p: any) => pct(p.weight, 1) },
        { key: 'pnl', label: '浮盈(元)', align: 'right', render: (p: any) => <span className={p.pnl > 0 ? 'positive' : p.pnl < 0 ? 'negative' : ''}>{fmt(p.pnl, 0)}</span> },
      ]} />
    </Panel>

    <div className="grid two-one">
      <Panel title="桶偏离与建议" subtitle="±5 个百分点为季度复盘阈值。">
        <DataTable maxHeight={430} rows={data?.buckets || []} rowKey={b => b.id} columns={[
          { key: 'name', label: '桶' }, { key: 'target', label: '目标', align: 'right', render: (b: any) => pct(b.target, 1) },
          { key: 'current_weight', label: '实际', align: 'right', render: (b: any) => pct(b.current_weight, 1) },
          { key: 'deviation', label: '偏离', align: 'right', render: (b: any) => pct(b.deviation, 1, true) },
          { key: 'action', label: '动作', render: (b: any) => <Status tone={b.action === '买入' ? 'good' : b.action === '卖出' ? 'bad' : 'neutral'}>{b.action}</Status> },
          { key: 'amount', label: '金额(元)', align: 'right', render: (b: any) => b.amount ? fmt(b.amount, 0) : '—' },
        ]} />
      </Panel>
      <Panel title="本月新增资金" subtitle="优先补低配，金额只是分配草案。">
        {data?.monthly?.length ? <div className="advice-list">{data.monthly.map((m: any) => <div className="advice-item" key={m.id}><span>¥</span><div><b>{m.name}</b><p>约 {fmt(m.amount, 0)} 元</p></div></div>)}</div> : <p className="muted">暂无月结余或待分配缺口。可在总览设置每月新增金额。</p>}
      </Panel>
    </div>

    <Panel title="交易记录" subtitle={SNAPSHOT ? '只读历史成交，不提供修改或删除。' : '删除前会校验整个交易序列。'}>
      <DataTable maxHeight={420} rows={[...(data?.transactions || [])].reverse()} rowKey={t => t.id} columns={[
        { key: 'date', label: '日期' }, { key: 'side', label: '方向', render: (t: any) => <Status tone={t.side === 'buy' ? 'good' : 'bad'}>{t.side === 'buy' ? '买入' : '卖出'}</Status> },
        { key: 'code', label: '代码' }, { key: 'name', label: '名称' }, { key: 'shares', label: '份额', align: 'right', render: (t: any) => fmt(t.shares, 0) },
        { key: 'price', label: '价格', align: 'right', render: (t: any) => fmt(t.price, 3) }, { key: 'fee', label: '费用', align: 'right', render: (t: any) => fmt(t.fee, 2) },
        ...(!SNAPSHOT ? [{ key: 'id', label: '记录 ID' }, { key: 'actions', label: '', render: (t: any) => <button className="danger-text" onClick={() => setDeleteTarget(t)}>删除</button> }] : []),
      ]} />
    </Panel>

    {!SNAPSHOT && <Drawer open={mode !== null} title={mode === 'cash' ? '设置现金余额' : mode === 'sell' ? '录入卖出' : '录入买入'} onClose={() => setMode(null)}>
      {mode === 'cash' ? <div className="form-stack"><label>现金余额（元）<input autoFocus inputMode="decimal" value={cash} onChange={e => setCash(e.target.value)} /></label>{formError && <p className="form-error">{formError}</p>}<button className="button primary" disabled={submitting} onClick={submitCash}>保存现金</button></div> : <div className="form-stack">
        <div className="form-grid"><label>日期<input type="date" value={form.date} onChange={e => setForm({ ...form, date: e.target.value })} /></label><label>代码<input value={form.code} onChange={e => setForm({ ...form, code: e.target.value })} placeholder="510300 或 sh510300" /></label></div>
        <div className="form-grid"><label>份额<input inputMode="decimal" value={form.shares} onChange={e => setForm({ ...form, shares: e.target.value })} /></label><label>成交价<input inputMode="decimal" value={form.price} onChange={e => setForm({ ...form, price: e.target.value })} /></label></div>
        <label>费用（元）<input inputMode="decimal" value={form.fee} onChange={e => setForm({ ...form, fee: e.target.value })} /></label>
        <label>备注（可选）<input value={form.note} onChange={e => setForm({ ...form, note: e.target.value })} /></label>
        {formError && <div className="form-error" role="alert">{formError}</div>}
        <button className="button primary" disabled={submitting} onClick={submitTx}>{submitting ? '正在校验并写入…' : `确认${mode === 'sell' ? '卖出' : '买入'}`}</button>
      </div>}
    </Drawer>}
    {!SNAPSHOT && <Drawer open={deleteTarget !== null} title="确认删除交易记录" onClose={() => setDeleteTarget(null)}>
      {deleteTarget && <div className="form-stack"><p>将删除 <b>{deleteTarget.date} {deleteTarget.side === 'buy' ? '买入' : '卖出'} {deleteTarget.code}</b>，{fmt(deleteTarget.shares, 0)} 份 @ {fmt(deleteTarget.price, 3)}。</p><p className="muted">删除后会重算全部持仓、成本和已实现盈亏。</p><button className="button danger" disabled={submitting} onClick={removeTx}>确认删除并重新计算</button></div>}
    </Drawer>}
  </>
}
