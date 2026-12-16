import { useMemo, useState } from 'react'
import { api, fmt, shortDate, type DataQualityPayload, type DatasetItem } from '../api'
import { DataTable, Empty, ErrorBox, Loading, PageHeader, Panel, Segmented, Status, usePolling } from '../components'

const CATEGORY_ORDER = ['核心估值', '市场与宏观', '资金面与 ETF', '基金持仓研究', '赔率与另类资产', '其他']

function freshnessOf(item: DatasetItem): string {
  if (item.freshness_status) return String(item.freshness_status)
  if (item.rows === 0) return 'empty'
  if (item.status === 'ok') return 'ok'
  if ((item.issues || []).some(issue => ['stale', 'stale_ref', 'stale_field'].includes(issue.code))) return 'stale'
  return item.status === 'error' ? 'stale' : 'warning'
}

function freshnessTone(value: string): 'good' | 'warn' | 'bad' | 'neutral' {
  if (value === 'ok') return 'good'
  if (value === 'warning') return 'warn'
  if (value === 'stale' || value === 'empty') return 'bad'
  return 'neutral'
}

function freshnessLabel(value: string): string {
  return { ok: '正常', warning: '注意', stale: '陈旧', empty: '缺失' }[value] || value
}

export default function DataSettings() {
  const { data, error, loading, reload } = usePolling(() => api.get<DataQualityPayload>('/api/data'), [])
  const [busy, setBusy] = useState('')
  const [message, setMessage] = useState('')
  const [taskId, setTaskId] = useState('')
  const [search, setSearch] = useState('')
  const [category, setCategory] = useState('all')
  const [freshness, setFreshness] = useState('all')
  const issues = data?.issues || []
  const datasets = useMemo(() => data?.datasets || [], [data?.datasets])
  const categories = useMemo(() => {
    const present = new Set(datasets.map(item => item.category || '其他'))
    const ordered = CATEGORY_ORDER.filter(name => present.has(name))
    for (const name of present) if (!ordered.includes(name)) ordered.push(name)
    return ordered
  }, [datasets])
  const freshCounts = useMemo(() => {
    const counts: Record<string, number> = { ok: 0, warning: 0, stale: 0, empty: 0 }
    for (const item of datasets) {
      const state = freshnessOf(item)
      counts[state] = (counts[state] || 0) + 1
    }
    return counts
  }, [datasets])
  const filteredDatasets = useMemo(() => {
    const query = search.trim().toLowerCase()
    return datasets.filter(item => {
      if (category !== 'all' && (item.category || '其他') !== category) return false
      if (freshness !== 'all' && freshnessOf(item) !== freshness) return false
      if (!query) return true
      const coverage = item.field_coverage
      const haystack = [
        item.key, item.title, item.provider, item.category, item.unit,
        ...(coverage?.present || []), ...(coverage?.missing || []),
      ].filter(Boolean).join(' ').toLowerCase()
      return haystack.includes(query)
    })
  }, [datasets, search, category, freshness])
  const grouped = useMemo(() => {
    const map = new Map<string, DatasetItem[]>()
    for (const item of filteredDatasets) {
      const name = item.category || '其他'
      if (!map.has(name)) map.set(name, [])
      map.get(name)!.push(item)
    }
    return categories
      .filter(name => map.has(name))
      .map(name => ({ category: name, rows: map.get(name)! }))
  }, [filteredDatasets, categories])

  async function action(kind: 'backup' | 'export' | 'verify') {
    setBusy(kind); setMessage('')
    try {
      const result = await api.post<any>(`/api/data/${kind}`)
      setMessage(kind === 'backup' ? `备份已生成：${result.path}（${fmt(result.bytes / 1024 / 1024, 1)} MB）` : kind === 'export' ? `已导出 ${result.count} 个文件到 ${result.paths?.[0] ? String(result.paths[0]).replace(/[^\\/]+$/, '') : 'data/exports'}` : result.ok ? 'SQLite、外键与序列统计检查通过。' : '校验发现问题，请查看下方详情。')
      reload()
    } catch (e) { setMessage(e instanceof Error ? e.message : String(e)) } finally { setBusy('') }
  }

  async function runTask(kind: 'update' | 'recalculate') {
    setBusy(kind); setMessage('')
    try {
      const task = await api.post<any>(`/api/tasks/${kind}`)
      setTaskId(task.id)
      for (let i = 0; i < 1800; i++) {
        await new Promise(r => setTimeout(r, 1000))
        const current = await api.get<any>(`/api/tasks/${task.id}`)
        setMessage(`${current.status} · ${current.message || ''}`)
        if (current.status === 'completed') { reload(); return }
        if (current.status === 'failed') throw new Error(current.error?.message || '任务失败')
      }
    } catch (e) { setMessage(e instanceof Error ? e.message : String(e)) } finally { setBusy(''); setTaskId('') }
  }

  if (loading && !data) return <Loading />
  if (error) return <ErrorBox error={error} onRetry={reload} />
  const verification = data?.verification || {}
  const analysisReady = data?.analysis_ready !== false
  const decisionReady = data?.decision_ready !== false
  const qualityBlockers = Array.isArray(data?.blockers) ? data!.blockers : []
  const qualityWarnings = Array.isArray(data?.warnings) ? data!.warnings : []
  const errorIssues = issues.filter((i: any) => i.severity === 'error')
  const analysisErrors = errorIssues.filter((i: any) => i.consumer !== 'decision')
  const decisionBlockerMessages = (qualityBlockers.length ? qualityBlockers : errorIssues).map((i: any) => i.message).filter(Boolean)
  const analysisBlockerMessages = (analysisErrors.length ? analysisErrors : errorIssues).map((i: any) => i.message).filter(Boolean)
  const warningMessages = (qualityWarnings.length ? qualityWarnings : issues.filter((i: any) => i.severity === 'warning')).map((i: any) => i.message).filter(Boolean)
  return <>
    <PageHeader eyebrow="DATA / 数据与维护" description="原始观测、抓取日志与派生结果分开保存。" actions={<><button className="button secondary" disabled={!!busy} onClick={() => runTask('recalculate')}>{busy === 'recalculate' ? '重算中…' : '仅本地重算'}</button><button className="button primary" disabled={!!busy} onClick={() => runTask('update')}>{busy === 'update' ? '更新中…' : '在线更新核心数据'}</button></>} />
    {message && <div className={`notice ${message.includes('失败') ? 'bad' : 'info'}`} role="status">{message}{taskId && <span className="mono"> · 任务 {taskId}</span>}</div>}
    {data?.analysis_ready === false && <div className="notice bad">分析门禁未通过（analysis_ready=false，阻断 {data?.blocking_issue_count ?? analysisBlockerMessages.length} 项）。{analysisBlockerMessages.slice(0, 10).join('；')}</div>}
    {data?.decision_ready === false && <div className="notice bad">决策门禁未通过（decision_ready=false，阻断 {data?.decision_blocker_count ?? qualityBlockers.length} 项）。{decisionBlockerMessages.slice(0, 10).join('；')}</div>}
    {data?.analysis_ready !== false && data?.decision_ready !== false && warningMessages.length > 0 && <div className="notice warn">数据门禁可用，但有 {data?.decision_warning_count ?? warningMessages.length} 项警告。{warningMessages.slice(0, 5).join('；')}</div>}
    <div className="metric-grid compact">
      <div className="mini-card">
        <span>门禁状态</span>
        <div style={{ display: 'grid', gap: 6 }}>
          <Status tone={data?.analysis_ready === undefined ? 'neutral' : analysisReady ? 'good' : 'bad'}>分析门禁：{data?.analysis_ready === undefined ? '未知' : analysisReady ? '可用' : '阻断'}</Status>
          <Status tone={data?.decision_ready === undefined ? 'neutral' : decisionReady ? 'good' : 'bad'}>决策门禁：{data?.decision_ready === undefined ? '未知' : decisionReady ? '可用' : '阻断'}</Status>
        </div>
        <small>阻断 {data?.decision_blocker_count ?? qualityBlockers.length} · 警告 {data?.decision_warning_count ?? qualityWarnings.length}</small>
      </div>
      <div className="mini-card"><span>质量问题</span><b>{data?.issue_count || 0}</b><small>{issues.filter((i: any) => i.severity === 'warning').length} 个警告</small></div>
      <div className="mini-card"><span>SQLite 完整性</span><Status tone={verification.checks?.integrity ? 'good' : 'bad'}>{verification.checks?.integrity ? 'ok' : '异常'}</Status></div>
      <div className="mini-card"><span>外键 / 元数据</span><Status tone={verification.ok ? 'good' : 'warn'}>{verification.ok ? '通过' : '有不一致'}</Status></div>
      <div className="mini-card"><span>Schema</span><b>v{verification.schema_version}</b><small>检查时间 {shortDate(data?.checked_at)}</small></div>
    </div>

    {issues.length > 0 && <Panel title="需要关注的数据问题"><DataTable rows={issues} rowKey={(i: any, n: number) => `${i.dataset}-${i.code}-${i.ref}-${n}`} columns={[
      { key: 'severity', label: '级别', render: (i: any) => <Status tone={i.severity === 'error' ? 'bad' : 'warn'}>{i.severity === 'error' ? '阻断' : '警告'}</Status> },
      { key: 'dataset', label: '数据集' }, { key: 'ref', label: '标的', render: (i: any) => i.ref || '—' }, { key: 'code', label: '问题代码' },
      { key: 'last_date', label: '最后日期', render: (i: any) => shortDate(i.last_date) }, { key: 'message', label: '说明', width: 420 },
    ]} /></Panel>}

    <Panel title="数据集目录与新鲜度" subtitle={`按类别分组 · 共 ${datasets.length} 个数据集：正常 ${freshCounts.ok} / 注意 ${freshCounts.warning} / 陈旧 ${freshCounts.stale} / 缺失 ${freshCounts.empty} · 行数为序列元数据统计`} actions={<button className="text-button" onClick={() => action('verify')} disabled={busy === 'verify'}>重新校验数据库</button>}>
      <div className="toolbar wrap">
        <input className="search" value={search} onChange={e => setSearch(e.target.value)} placeholder="搜索数据集 / 名称 / 来源 / 字段" aria-label="搜索数据集" />
        <select value={category} onChange={e => setCategory(e.target.value)} aria-label="筛选类别">
          <option value="all">全部类别</option>
          {categories.map(name => <option key={name} value={name}>{name}</option>)}
        </select>
        <Segmented value={freshness} onChange={setFreshness} label="按状态筛选" options={[
          { value: 'all', label: '全部' },
          { value: 'ok', label: '正常' },
          { value: 'warning', label: '注意' },
          { value: 'stale', label: '陈旧' },
          { value: 'empty', label: '缺失' },
        ]} />
        <span className="muted">显示 {filteredDatasets.length} / {datasets.length} 个</span>
      </div>
      {grouped.length ? grouped.map(group => (
        <div className="dataset-group" key={group.category}>
          <div className="dataset-group-head">
            <h3>{group.category}</h3>
            <span className="muted">
              {group.rows.length} 个 · 缺失 {group.rows.filter(item => freshnessOf(item) === 'empty').length} · 陈旧 {group.rows.filter(item => freshnessOf(item) === 'stale').length}
            </span>
          </div>
          <DataTable maxHeight={520} rows={group.rows} rowKey={(d: any) => d.key} columns={[
            {
              key: 'title', label: '数据集', sortable: true,
              render: (d: DatasetItem) => <div><span>{d.title}</span><span className="dataset-key">{d.key}</span></div>,
            },
            { key: 'provider', label: '来源', sortable: true, render: (d: DatasetItem) => d.provider || '—' },
            { key: 'frequency', label: '频率', render: (d: DatasetItem) => d.frequency || '—' },
            {
              key: 'rows', label: '行数', align: 'right', sortable: true,
              render: (d: DatasetItem) => d.rows === 0 ? <Status tone="bad">0 行</Status> : fmt(d.rows, 0),
            },
            { key: 'refs', label: '标的数', align: 'right', sortable: true, render: (d: DatasetItem) => d.refs ?? 0 },
            {
              key: 'field_coverage', label: '字段覆盖', sortable: true,
              sortValue: (d: DatasetItem) => d.field_coverage?.ratio ?? null,
              render: (d: DatasetItem) => {
                const coverage = d.field_coverage
                if (!coverage || coverage.expected === 0) return <span className="muted">未定义必填字段</span>
                return <span className="dataset-tags">
                  <span className={coverage.missing.length ? 'dataset-missing' : ''}>{coverage.present.length}/{coverage.expected}</span>
                  {coverage.missing.length > 0 && <Status tone="warn">缺 {coverage.missing.slice(0, 3).join('、')}{coverage.missing.length > 3 ? '…' : ''}</Status>}
                </span>
              },
            },
            {
              key: 'last_date', label: '最新观测', sortable: true,
              render: (d: DatasetItem) => d.last_date ? shortDate(d.last_date) : <Status tone="warn">无数据</Status>,
            },
            {
              key: 'age_days', label: '滞后天数', align: 'right', sortable: true,
              sortValue: (d: DatasetItem) => d.age_days ?? null,
              render: (d: DatasetItem) => d.age_days == null ? '—' : `${d.age_days} / ${d.max_age_days ?? '—'}`,
            },
            {
              key: 'status', label: '状态', sortable: true,
              sortValue: (d: DatasetItem) => freshnessOf(d),
              render: (d: DatasetItem) => {
                const state = freshnessOf(d)
                return <Status tone={freshnessTone(state)}>{freshnessLabel(state)}</Status>
              },
            },
            {
              key: 'affects_decision_ready', label: '影响 decision_ready', sortable: true,
              sortValue: (d: DatasetItem) => d.affects_decision_ready ? 2 : d.critical ? 1 : 0,
              render: (d: DatasetItem) => d.affects_decision_ready
                ? <Status tone="bad">是 · 阻断</Status>
                : d.critical
                  ? <Status tone="info">核心数据 · 当前不阻断</Status>
                  : <Status>否</Status>,
            },
            {
              key: 'issues', label: '问题 / 缺失说明', width: 340,
              render: (d: DatasetItem) => {
                const rows = d.issues || []
                if (!rows.length) return <Status tone="good">无</Status>
                return <div>
                  {rows.slice(0, 2).map((issue, index) => (
                    <div key={index} className={issue.severity === 'error' ? 'dataset-missing' : 'muted'}>
                      {issue.code === 'missing_required_field' && issue.field ? `缺字段 ${issue.field}（${issue.ref || '合计'}）` : issue.message}
                    </div>
                  ))}
                  {rows.length > 2 && <span className="muted">另 {rows.length - 2} 项</span>}
                </div>
              },
            },
          ]} />
        </div>
      )) : <Empty title="没有符合筛选条件的数据集" detail="调整搜索词、类别或状态筛选。" />}
    </Panel>

    <div className="grid two-one">
      <Panel title="备份与导出" subtitle="备份是 SQLite 一致性快照；CSV 为长表观测，JSON 为分析/回测产物。测试环境中的文件路径可能位于临时目录。">
        <div className="button-row"><button className="button secondary" disabled={!!busy} onClick={() => action('backup')}>{busy === 'backup' ? '备份中…' : '立即备份数据库'}</button><button className="button secondary" disabled={!!busy} onClick={() => action('export')}>{busy === 'export' ? '导出中…' : '导出 CSV + JSON'}</button></div>
        <div className="definition-list"><div><span>孤立序列元数据</span><b>{verification.orphan_series ?? '—'}</b></div><div><span>未注册观测</span><b>{verification.orphan_observations ?? '—'}</b></div><div><span>过期统计</span><b>{verification.stale_series_stats ?? '—'}</b></div><div><span>重复主键</span><b>{verification.duplicate_observations ?? '—'}</b></div></div>
      </Panel>
      <Panel title="当前产物"><DataTable maxHeight={300} rows={data?.artifacts || []} rowKey={(a: any) => a.name} columns={[{ key: 'name', label: '名称' }, { key: 'generated_at', label: '生成' }, { key: 'data_as_of', label: '数据截至' }, { key: 'config_hash', label: '指纹', render: (a: any) => <span className="mono">{String(a.config_hash || '—').slice(0, 10)}</span> }]} /></Panel>
    </div>

    <Panel title="最近抓取日志" subtitle="任一标的的最近失败都会在质量检查中体现；详细异常仅保存在本地数据库。">
      <DataTable maxHeight={420} rows={data?.fetch_log || []} rowKey={(l: any, i: number) => `${l.at}-${l.dataset}-${l.ref}-${i}`} columns={[{ key: 'at', label: '时间' }, { key: 'dataset', label: '数据集' }, { key: 'ref', label: '标的', render: (l: any) => l.ref || '—' }, { key: 'status', label: '状态', render: (l: any) => <Status tone={l.status === 'ok' ? 'good' : l.status === 'failed' ? 'bad' : 'warn'}>{l.status}</Status> }, { key: 'message', label: '信息', width: 420 }]} />
    </Panel>
  </>
}
