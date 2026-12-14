import { useMemo, useState } from 'react'
import { api, fmt, pct, shortDate } from '../api'
import { DataTable, Empty, ErrorBox, Loading, PageHeader, Panel, Status, usePolling } from '../components'

export default function Industries() {
  const { data, error, loading, reload } = usePolling(() => api.get<any>('/api/industries'), [])
  const [query, setQuery] = useState('')
  const [kind, setKind] = useState('all')
  const [sort, setSort] = useState('score')
  const [selected, setSelected] = useState<any>(null)
  const rows = useMemo(() => {
    const all = [...(data?.industries || []).map((x: any) => ({ ...x, kind: '行业' })), ...(data?.indices || []).map((x: any) => ({ ...x, kind: '指数' }))]
    return all.filter(x => (kind === 'all' || x.kind === kind) && `${x.name} ${x.code}`.toLowerCase().includes(query.toLowerCase())).sort((a, b) => Number(b[sort] ?? -1) - Number(a[sort] ?? -1))
  }, [data, query, kind, sort])
  if (loading && !data) return <Loading />
  if (error) return <ErrorBox error={error} onRetry={reload} />
  return <>
    <PageHeader eyebrow="RESEARCH / 行业与指数" description="机会分由估值与确定性构成；正式策略仍按固定桶比例持有，只有极端估值对桶间相对权重做有限调整。" />
    <div className="notice info">数据截至：中证 {shortDate(data?.as_of?.cs)} · 申万 {shortDate(data?.as_of?.sw)}。分位基于各自历史窗口，历史长度和行业构成变化会影响可比性。</div>
    <Panel title="估值与确定性" subtitle={`${rows.length} 条记录；点击行查看原始指标。`} actions={<div className="toolbar"><input className="search" placeholder="搜索名称或代码" value={query} onChange={e => setQuery(e.target.value)} /><select value={kind} onChange={e => setKind(e.target.value)} aria-label="资产类型"><option value="all">全部</option><option value="行业">行业</option><option value="指数">指数</option></select><select value={sort} onChange={e => setSort(e.target.value)} aria-label="排序字段"><option value="score">机会分</option><option value="pe_pct">PE 分位</option><option value="pb_pct">PB 分位</option><option value="certainty_score">确定性</option></select></div>}>
      {rows.length ? <DataTable maxHeight={600} rows={rows} rowKey={r => r.ref || r.code} onRowClick={setSelected} columns={[
        { key: 'kind', label: '类型' }, { key: 'code', label: '代码' }, { key: 'name', label: '名称' },
        { key: 'score', label: '机会分', align: 'right', render: (r: any) => fmt(r.score, 1) },
        { key: 'temperature', label: '温度', render: (r: any) => <Status tone={r.score >= 60 ? 'good' : r.score < 45 ? 'bad' : 'neutral'}>{r.temperature || '—'}</Status> },
        { key: 'pe', label: 'PE', align: 'right', render: (r: any) => fmt(r.pe, 2) },
        { key: 'pe_pct', label: 'PE 分位', align: 'right', render: (r: any) => r.pe_pct == null ? '—' : `${fmt(r.pe_pct, 1)}%` },
        { key: 'pb', label: 'PB', align: 'right', render: (r: any) => fmt(r.pb, 2) },
        { key: 'pb_pct', label: 'PB 分位', align: 'right', render: (r: any) => r.pb_pct == null ? '—' : `${fmt(r.pb_pct, 1)}%` },
        { key: 'dy', label: '股息率', align: 'right', render: (r: any) => r.dy == null ? '—' : `${fmt(r.dy, 2)}%` },
        { key: 'certainty_score', label: '确定性', align: 'right', render: (r: any) => fmt(r.certainty_score, 0) },
        { key: 'certainty_cap', label: '单行业上限', align: 'right', render: (r: any) => r.certainty_cap == null ? '—' : pct(r.certainty_cap, 0) },
        { key: 'date', label: '日期', render: (r: any) => shortDate(r.date) },
      ]} /> : <Empty title="没有匹配记录" detail="调整搜索/筛选，或先运行本地重算。" />}
    </Panel>
    {selected && <Panel title={`${selected.name} · 原始指标`} actions={<button className="text-button" onClick={() => setSelected(null)}>关闭</button>}><pre className="code-block">{JSON.stringify(selected, null, 2)}</pre></Panel>}
    <Panel title="AI / 科技观察清单" subtitle="当前目标仓位为 0%。"><DataTable rows={data?.ai_assets || []} rowKey={r => r.ref} columns={[{ key: 'name', label: '名称' }, { key: 'score', label: '机会分', align: 'right' }, { key: 'temperature', label: '温度' }, { key: 'pe_pct', label: 'PE 分位', align: 'right' }, { key: 'pb_pct', label: 'PB 分位', align: 'right' }]} /></Panel>
  </>
}
