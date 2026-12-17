import { useEffect, useMemo, useState } from 'react'
import { api, fmtDate, fmtNum, fmtTime, statusTone } from '../api'
import { Badge, Card, ErrorBox, KeyValue, Loading, Stat } from '../components'

const TASK_LABELS: Record<string, string> = {
  update: '刷新数据 + 重算决策',
  recalculate: '仅重算决策（不联网）',
  flows: '刷新资金面',
  backtest: '运行核心回测',
  quotes: '刷新持仓行情',
}

export default function DataPage() {
  const [data, setData] = useState<any>(null)
  const [tasks, setTasks] = useState<any[]>([])
  const [err, setErr] = useState('')
  const [msg, setMsg] = useState('')
  const [busy, setBusy] = useState('')
  const [search, setSearch] = useState('')
  const [category, setCategory] = useState('all')
  const [statusFilter, setStatusFilter] = useState('all')

  const load = async () => {
    setErr('')
    try {
      const [d, t] = await Promise.all([api('/api/data'), api('/api/tasks')])
      setData(d)
      setTasks(t.tasks || [])
    } catch (e: any) {
      setErr(e.message || '加载失败')
    }
  }

  useEffect(() => { load() }, [])

  const waitTask = async (task: any) => {
    let current = task
    for (let i = 0; i < 240; i += 1) {
      if (['completed', 'partial', 'failed'].includes(current.status)) break
      await new Promise((resolve) => setTimeout(resolve, 1500))
      current = await api(`/api/tasks/${current.id}`)
      const log = current.logs?.length ? current.logs[current.logs.length - 1]?.message : ''
      setMsg(log || current.message || current.status)
    }
    if (current.status === 'failed') {
      setErr(current.error?.message || '任务失败')
    } else {
      setMsg(`任务${current.status === 'partial' ? '部分完成' : '完成'}`)
      await load()
    }
  }

  const runTask = async (kind: 'update' | 'recalculate' | 'flows') => {
    setBusy(kind)
    setErr('')
    setMsg(`正在提交：${TASK_LABELS[kind]}`)
    try {
      const task = await api(`/api/tasks/${kind}`, { method: 'POST' })
      await waitTask(task)
    } catch (e: any) {
      setErr(e.message || '提交失败')
    } finally {
      setBusy('')
    }
  }

  const verifyDb = async () => {
    setBusy('verify')
    setErr('')
    try {
      const result = await api('/api/data/verify', { method: 'POST' })
      setMsg(`数据库校验：${result.ok ? '通过' : '存在问题'}（完整性 ${result.checks?.integrity ? 'ok' : '异常'}）`)
      await load()
    } catch (e: any) {
      setErr(e.message || '校验失败')
    } finally {
      setBusy('')
    }
  }

  const backupDb = async () => {
    setBusy('backup')
    setErr('')
    try {
      const result = await api('/api/data/backup', { method: 'POST' })
      setMsg(`已备份到 ${result.path}（${fmtNum(result.bytes / 1024 / 1024, 1)} MB）`)
    } catch (e: any) {
      setErr(e.message || '备份失败')
    } finally {
      setBusy('')
    }
  }

  const exportCsv = async () => {
    setBusy('export')
    setErr('')
    try {
      const result = await api('/api/data/export', { method: 'POST' })
      setMsg(`已导出 ${result.count} 个 CSV 到 data/exports`)
    } catch (e: any) {
      setErr(e.message || '导出失败')
    } finally {
      setBusy('')
    }
  }

  const categories = useMemo(() => Array.from(new Set((data?.datasets || []).map((d: any) => d.category))).filter(Boolean), [data])
  const datasets = useMemo(() => {
    const rows = data?.datasets || []
    return rows.filter((d: any) => {
      if (category !== 'all' && d.category !== category) return false
      if (statusFilter !== 'all' && d.status !== statusFilter) return false
      if (search) {
        const q = search.toLowerCase()
        if (!(`${d.key} ${d.title} ${d.provider}`.toLowerCase().includes(q))) return false
      }
      return true
    })
  }, [data, category, statusFilter, search])

  if (!data && !err) return <Loading text="正在评估数据质量…" />
  if (err && !data) return <ErrorBox message={err} onRetry={load} />

  const quality = data || {}
  const blockers = quality.blockers || []
  const warnings = quality.warnings || []
  const verification = quality.verification || {}
  const fingerprints = quality.config_fingerprints || {}

  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <div className="eyebrow">DATA QUALITY & OPERATIONS</div>
          <h1>数据质量</h1>
          <p className="sub">核心决策就绪门禁、缺失影响、数据集目录与维护操作；评估时间 {fmtTime(quality.checked_at)}</p>
        </div>
        <div className="head-actions">
          <button className="btn" onClick={load}>刷新</button>
          <button className="btn" onClick={verifyDb} disabled={!!busy}>{busy === 'verify' ? '校验中…' : '校验数据库'}</button>
          <button className="btn" onClick={backupDb} disabled={!!busy}>{busy === 'backup' ? '备份中…' : '备份数据库'}</button>
          <button className="btn" onClick={exportCsv} disabled={!!busy}>{busy === 'export' ? '导出中…' : '导出 CSV'}</button>
        </div>
      </div>

      {msg && <div className="info-box">{msg}</div>}
      {err && <ErrorBox message={err} onRetry={load} />}

      <Card className="hero">
        <div className="hero-grid">
          <div className="hero-target">
            <div className="eyebrow">DECISION READINESS</div>
            <div className="big">{quality.decision_ready ? '就绪' : '阻断'}</div>
            <div className="sub">决策状态 {quality.decision_status || '—'} · 阻断 {quality.decision_blocker_count ?? blockers.length} 项 · 警告 {quality.decision_warning_count ?? warnings.length} 项</div>
            <div className="row" style={{ marginTop: 10 }}>
              <Badge tone={statusTone(quality.decision_status)}>{quality.decision_status || 'unknown'}</Badge>
              <Badge>数据集 {quality.datasets?.length ?? 0} 个</Badge>
            </div>
          </div>
          <div className="stat">
            <div className="stat-label">数据库完整性</div>
            <div className="stat-value">{verification.ok ? '通过' : '异常'}</div>
            <div className="stat-sub">schema v{verification.schema_version ?? '—'} · {verification.read_mode || '—'}</div>
          </div>
          <div className="stat">
            <div className="stat-label">一致性检查</div>
            <div className="stat-value" style={{ fontSize: 18 }}>
              {Object.entries(verification.checks || {}).filter(([, v]) => v).length} / {Object.keys(verification.checks || {}).length || '—'} 通过
            </div>
            <div className="stat-sub">{verification.checks?.series_metadata ? '系列统计一致' : '检查 series_meta'} · {verification.checks?.dataset_registration ? '注册完整' : '注册异常'}</div>
          </div>
          <div className="stat">
            <div className="stat-label">当前策略指纹</div>
            <div className="stat-value" style={{ fontSize: 15, fontFamily: 'var(--font-mono)' }}>{String(fingerprints.overall || '').slice(0, 16) || '—'}</div>
            <div className="stat-sub">本地 configs/ 六域配置统一指纹</div>
          </div>
        </div>
      </Card>

      <div className="grid grid-2">
        <Card
          title="后台任务"
          subtitle="同一时间只运行一个写任务；更新数据会刷新核心决策并写入决策日志"
          actions={
            <div className="row">
              <button className="btn btn-sm btn-primary" onClick={() => runTask('update')} disabled={!!busy}>{busy === 'update' ? '更新中…' : '更新数据 + 决策'}</button>
              <button className="btn btn-sm" onClick={() => runTask('recalculate')} disabled={!!busy}>{busy === 'recalculate' ? '重算中…' : '仅重算决策'}</button>
              <button className="btn btn-sm" onClick={() => runTask('flows')} disabled={!!busy}>{busy === 'flows' ? '刷新中…' : '刷新资金面'}</button>
            </div>
          }
        >
          {tasks.length === 0 ? (
            <div className="small muted">尚无后台任务记录。</div>
          ) : (
            <div className="table-wrap" style={{ maxHeight: 240, overflowY: 'auto' }}>
              <table className="table compact">
                <thead><tr><th>类型</th><th>状态</th><th>信息</th><th>开始时间</th></tr></thead>
                <tbody>
                  {tasks.slice(0, 8).map((t: any) => (
                    <tr key={t.id}>
                      <td>{TASK_LABELS[t.kind] || t.kind}</td>
                      <td><Badge tone={statusTone(t.status)}>{t.status}</Badge></td>
                      <td className="small muted">{t.message || t.error?.message || '—'}</td>
                      <td className="small muted">{fmtTime(t.started_at || t.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>

        <Card title="配置与归档" subtitle="configs/ 按域拆分，ETF 登记表为唯一来源">
          <KeyValue
            items={[
              { label: '统一配置指纹', value: <span className="mono small">{fingerprints.overall || '—'}</span> },
              { label: 'decision 策略指纹', value: <span className="mono small">{fingerprints.domains?.decision?.slice(0, 16) || '—'}</span> },
              { label: 'etf_registry 指纹', value: <span className="mono small">{fingerprints.domains?.registry?.slice(0, 16) || '—'}</span> },
              { label: 'advisory 指纹', value: <span className="mono small">{fingerprints.domains?.advisory?.slice(0, 16) || '—'}</span> },
              { label: '冷归档', value: 'fund_holdings_sample 2014–2024（归档/数据冷库/）' },
              { label: '主库', value: 'data/compass.db（WAL，v10）' },
            ]}
          />
        </Card>
      </div>

      <Card title="核心决策门禁问题" subtitle="阻断项会阻止订单生成；警告项降低置信度但不一定阻断">
        {blockers.length === 0 && warnings.length === 0 ? (
          <div className="info-box">核心决策输入齐全，无阻断与警告。</div>
        ) : (
          <div className="stack" style={{ gap: 12 }}>
            {blockers.length > 0 && (
              <div>
                <div className="section-title">阻断项（{blockers.length}）</div>
                <div className="table-wrap">
                  <table className="table compact">
                    <thead><tr><th>数据集</th><th>代码</th><th>标的/字段</th><th>说明</th></tr></thead>
                    <tbody>
                      {blockers.map((b: any, i: number) => (
                        <tr key={i}>
                          <td className="mono">{b.dataset}</td><td>{b.code}</td>
                          <td className="mono small">{[b.ref, b.field].filter(Boolean).join(' / ') || '—'}</td>
                          <td className="wrap">{b.message}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
            {warnings.length > 0 && (
              <div>
                <div className="section-title">警告项（{warnings.length}）</div>
                <div className="table-wrap">
                  <table className="table compact">
                    <thead><tr><th>数据集</th><th>代码</th><th>标的/字段</th><th>说明</th></tr></thead>
                    <tbody>
                      {warnings.map((b: any, i: number) => (
                        <tr key={i}>
                          <td className="mono">{b.dataset}</td><td>{b.code}</td>
                          <td className="mono small">{[b.ref, b.field].filter(Boolean).join(' / ') || '—'}</td>
                          <td className="wrap">{b.message}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </Card>

      <Card
        title="数据集目录"
        subtitle="注册表 + 本地库元数据；点击状态筛选可快速定位空库、陈旧与部分缺失"
        actions={
          <div className="row">
            <input className="input" placeholder="搜索数据集 / 标题 / 来源" value={search} onChange={(e) => setSearch(e.target.value)} />
            <select className="input" value={category} onChange={(e) => setCategory(e.target.value)}>
              <option value="all">全部分类</option>
              {categories.map((c: any) => <option key={c} value={c}>{c}</option>)}
            </select>
            <select className="input" value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
              <option value="all">全部状态</option>
              <option value="ok">正常</option>
              <option value="warning">警告</option>
              <option value="error">错误</option>
            </select>
          </div>
        }
      >
        <div className="table-wrap">
          <table className="table compact">
            <thead>
              <tr>
                <th>数据集</th><th>标题</th><th>分类</th><th className="num">行数</th><th className="num">标的数</th>
                <th>起始日</th><th>最新日</th><th>状态</th><th>新鲜度</th><th className="num">问题</th>
              </tr>
            </thead>
            <tbody>
              {datasets.map((d: any) => (
                <tr key={d.key}>
                  <td className="mono strong">{d.key}</td>
                  <td>{d.title}</td>
                  <td className="small muted">{d.category}</td>
                  <td className="num">{Number(d.rows || 0).toLocaleString('zh-CN')}</td>
                  <td className="num">{d.refs ?? '—'}</td>
                  <td className="small">{fmtDate(d.first_date)}</td>
                  <td className="small">{fmtDate(d.last_date)}</td>
                  <td><Badge tone={statusTone(d.status)}>{d.status}</Badge></td>
                  <td className="small">{d.freshness_status || '—'}{d.age_days != null ? ` · ${d.age_days}天` : ''}</td>
                  <td className="num">{d.issues?.length ? <Badge tone={d.issues.some((i: any) => i.severity === 'error') ? 'bad' : 'warn'}>{d.issues.length}</Badge> : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {datasets.length === 0 && <div className="small muted" style={{ marginTop: 10 }}>当前筛选下无数据集。</div>}
        <div className="small muted" style={{ marginTop: 10 }}>
          完整字段与冷归档说明见根目录 <span className="mono">数据集说明.md</span>（由 <span className="mono">python -m compass docs</span> 自动生成）。
        </div>
      </Card>

      <Card title="最近抓取日志" subtitle="fetch_log 最近 150 条中的最新记录">
        {(quality.fetch_log || []).length === 0 ? (
          <div className="small muted">暂无抓取日志。</div>
        ) : (
          <div className="table-wrap" style={{ maxHeight: 280, overflowY: 'auto' }}>
            <table className="table compact">
              <thead><tr><th>时间</th><th>数据集</th><th>标的</th><th>状态</th><th>信息</th></tr></thead>
              <tbody>
                {(quality.fetch_log || []).slice(0, 30).map((log: any, i: number) => (
                  <tr key={i}>
                    <td className="small nowrap">{fmtTime(log.at)}</td>
                    <td className="mono">{log.dataset}</td>
                    <td className="mono small">{log.ref || '—'}</td>
                    <td><Badge tone={statusTone(log.status)}>{log.status}</Badge></td>
                    <td className="small muted wrap">{String(log.message || '').slice(0, 80)}</td>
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
