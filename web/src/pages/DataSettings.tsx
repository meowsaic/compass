import { useState } from 'react'
import { api, fmt, shortDate } from '../api'
import { DataTable, ErrorBox, Loading, PageHeader, Panel, Status, usePolling } from '../components'

export default function DataSettings() {
  const { data, error, loading, reload } = usePolling(() => api.get<any>('/api/data'), [])
  const [busy, setBusy] = useState('')
  const [message, setMessage] = useState('')
  const [taskId, setTaskId] = useState('')
  const issues = data?.issues || []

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
  return <>
    <PageHeader eyebrow="DATA / 数据与维护" description="原始观测、抓取日志与派生结果分开保存。" actions={<><button className="button secondary" disabled={!!busy} onClick={() => runTask('recalculate')}>{busy === 'recalculate' ? '重算中…' : '仅本地重算'}</button><button className="button primary" disabled={!!busy} onClick={() => runTask('update')}>{busy === 'update' ? '更新中…' : '在线更新核心数据'}</button></>} />
    {message && <div className={`notice ${message.includes('失败') ? 'bad' : 'info'}`} role="status">{message}{taskId && <span className="mono"> · 任务 {taskId}</span>}</div>}
    <div className="metric-grid compact">
      <div className="mini-card"><span>数据决策状态</span><Status tone={data.decision_ready ? 'good' : 'bad'}>{data.decision_ready ? '核心覆盖可用' : `${data.blocking_issue_count} 项阻断`}</Status></div>
      <div className="mini-card"><span>质量问题</span><b>{data.issue_count || 0}</b><small>{issues.filter((i: any) => i.severity === 'warning').length} 个警告</small></div>
      <div className="mini-card"><span>SQLite 完整性</span><Status tone={verification.checks?.integrity ? 'good' : 'bad'}>{verification.checks?.integrity ? 'ok' : '异常'}</Status></div>
      <div className="mini-card"><span>外键 / 元数据</span><Status tone={verification.ok ? 'good' : 'warn'}>{verification.ok ? '通过' : '有不一致'}</Status></div>
      <div className="mini-card"><span>Schema</span><b>v{verification.schema_version}</b><small>检查时间 {shortDate(data.checked_at)}</small></div>
    </div>

    {issues.length > 0 && <Panel title="需要关注的数据问题"><DataTable rows={issues} rowKey={(i: any, n: number) => `${i.dataset}-${i.code}-${i.ref}-${n}`} columns={[
      { key: 'severity', label: '级别', render: (i: any) => <Status tone={i.severity === 'error' ? 'bad' : 'warn'}>{i.severity === 'error' ? '阻断' : '警告'}</Status> },
      { key: 'dataset', label: '数据集' }, { key: 'ref', label: '标的', render: (i: any) => i.ref || '—' }, { key: 'code', label: '问题代码' },
      { key: 'last_date', label: '最后日期', render: (i: any) => shortDate(i.last_date) }, { key: 'message', label: '说明', width: 420 },
    ]} /></Panel>}

    <Panel title="数据集目录与新鲜度" subtitle="行数为序列元数据统计。" actions={<button className="text-button" onClick={() => action('verify')} disabled={busy === 'verify'}>重新校验数据库</button>}>
      <DataTable maxHeight={560} rows={data?.datasets || []} rowKey={(d: any) => d.key} columns={[
        { key: 'key', label: '数据集' }, { key: 'title', label: '名称' }, { key: 'provider', label: '来源' }, { key: 'frequency', label: '频率' },
        { key: 'rows', label: '行数', align: 'right', render: (d: any) => fmt(d.rows, 0) }, { key: 'refs', label: '标的数', align: 'right' },
        { key: 'first_date', label: '起始', render: (d: any) => shortDate(d.first_date) }, { key: 'last_date', label: '截止', render: (d: any) => shortDate(d.last_date) },
        { key: 'age_days', label: '滞后天数', align: 'right', render: (d: any) => d.age_days == null ? '—' : `${d.age_days} / ${d.max_age_days ?? '—'}` },
        { key: 'unit', label: '单位/口径' },
        { key: 'status', label: '状态', render: (d: any) => <Status tone={d.status === 'ok' ? 'good' : d.status === 'error' ? 'bad' : 'warn'}>{d.status === 'ok' ? '正常' : d.status === 'error' ? '异常' : '注意'}</Status> },
      ]} />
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
