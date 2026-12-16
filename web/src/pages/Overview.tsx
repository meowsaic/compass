import { useMemo, useState } from 'react'
import { api, fmt, pct, readinessText, readinessTone, shortDate, signed, SNAPSHOT } from '../api'
import { DataTable, Empty, ErrorBox, JsonDetails, Loading, Metric, PageHeader, Panel, Status, usePolling } from '../components'

export default function Overview({ navigate }: { navigate: (page: string) => void }) {
  const { data, error, loading, reload } = usePolling(() => api.get<any>('/api/overview'), [])
  const [saving, setSaving] = useState(false)
  const [profileMsg, setProfileMsg] = useState('')
  const analysis = data?.analysis || {}
  const portfolio = data?.portfolio || {}
  const totals = portfolio.totals || {}
  const quality = data?.quality || {}
  const fresh = data?.freshness || {}
  const analysisStatus = data?.analysis_status || {}
  const analysisTask = analysisStatus.task || null
  const [capital, setCapital] = useState<string>('')
  const [monthly, setMonthly] = useState<string>('')
  const snapshots = usePolling(() => api.get<any>('/api/decision-snapshots'), [])
  const snapData = snapshots.data || {}

  const profile = analysis.profile || {}
  const capValue = capital === '' ? String(profile.capital ?? '') : capital
  const monthValue = monthly === '' ? String(profile.monthly ?? '') : monthly
  const actualBuckets = portfolio.buckets || []
  const buckets = (analysis.buckets || []).map((b: any) => {
    const actual = actualBuckets.find((x: any) => x.id === b.id)
    return actual ? { ...b, ...actual, name: b.name, target: b.target, target_amount: b.target_amount } : b
  })
  const instruments = analysis.instruments || []
  const actions = portfolio.advice || analysis.summary || []

  async function saveProfile() {
    setSaving(true); setProfileMsg('')
    try {
      await api.put('/api/config/profile', { capital: Number(capValue), monthly: Number(monthValue) })
      setProfileMsg('已保存，目标金额已按新本金重算。')
      reload()
    } catch (e) { setProfileMsg(e instanceof Error ? e.message : String(e)) } finally { setSaving(false) }
  }

  const analysisReadyLabel = readinessText(quality.analysis_ready)
  const decisionReadyLabel = readinessText(quality.decision_ready)
  const blockers = Array.isArray(quality.blockers) ? quality.blockers : []
  const warnings = Array.isArray(quality.warnings) ? quality.warnings : []
  const issueErrors = (quality.issues || []).filter((i: any) => i.severity === 'error')
  const issueWarnings = (quality.issues || []).filter((i: any) => i.severity === 'warning')
  const analysisBlockers = issueErrors.filter((i: any) => i.consumer !== 'decision')
  const blockerItems = blockers.length ? blockers : issueErrors
  const warningItems = issueWarnings.length ? issueWarnings : warnings
  const decisionBlockerMessages = blockerItems.map((i: any) => i.message).filter(Boolean)
  const decisionWarningMessages = warningItems.map((i: any) => i.message).filter(Boolean)
  const analysisBlockerMessages = (analysisBlockers.length ? analysisBlockers : issueErrors).map((i: any) => i.message).filter(Boolean)
  const warningCount = decisionWarningMessages.length
  const decisionGateText = quality.decision_ready === false
    ? `阻断 · ${quality.decision_blocker_count ?? blockerItems.length} 项`
    : quality.decision_ready === true
      ? (warningCount ? `可用 · ${warningCount} 项警告` : '可用')
      : (warningCount ? `${decisionReadyLabel} · ${warningCount} 项警告` : decisionReadyLabel)
  const warningGateText = quality.decision_ready === true ? '决策门禁可用' : `决策门禁${decisionReadyLabel}`
  if (loading && !data) return <Loading />
  if (error) return <ErrorBox error={error} onRetry={reload} />
  return <>
    <PageHeader
      eyebrow="DECISION DESK / 决策台"
      description="ERP 决定权益总预算，固定桶比例决定内部结构。"
      actions={<>
        <Status tone={readinessTone(quality.analysis_ready)}>分析门禁：{analysisReadyLabel}</Status>
        <Status tone={quality.decision_ready === true ? (warningCount ? 'warn' : 'good') : readinessTone(quality.decision_ready)}>决策门禁：{decisionGateText}</Status>
      </>}
    />
    {fresh.stale && <div className="notice warn">分析产物可能过期：{fresh.reasons?.length ? fresh.reasons.join('；') : `数据截至 ${shortDate(fresh.as_of)}`}。</div>}
    {analysisTask?.status === 'failed' && <div className="notice bad">最近一次分析任务失败：{analysisTask.error?.message || analysisTask.message || '未知错误'}。下方仍是上一轮结论（生成于 {analysisStatus.artifact_generated_at || '—'}），请修复后重算。</div>}
    {quality.analysis_ready === false && <div className="notice bad">分析门禁未通过（analysis_ready=false，阻断 {quality.blocking_issue_count ?? analysisBlockerMessages.length} 项）。{analysisBlockerMessages.join('；')}</div>}
    {quality.decision_ready === false && <div className="notice bad">决策门禁未通过（decision_ready=false，阻断 {quality.decision_blocker_count ?? blockerItems.length} 项）。{decisionBlockerMessages.slice(0, 10).join('；')}</div>}
    {quality.decision_ready !== false && warningCount > 0 && <div className="notice warn">{warningGateText}，有 {warningCount} 项警告。{decisionWarningMessages.slice(0, 5).join('；')}</div>}
    <div className="metric-grid">
      <Metric label="ERP · 盈利收益率 − 10Y" value={fmt(analysis.erp, 2)} unit="%" note={`国债 ${fmt(analysis.treasury, 2)}% · ${shortDate(analysis.as_of?.treasury)}`} />
      <Metric label="权益目标" value={pct(analysis.equity_target, 0)} note={`防御目标 ${pct(analysis.defensive_target, 0)}`} tone="good" />
      <Metric label="实际权益" value={portfolio.has_account ? pct(totals.equity_ratio, 1) : '待建账'} note={portfolio.has_account ? `总资产 ${fmt(totals.total_assets, 0)} 元` : '设置现金或录入交易后计算'} />
      <Metric label="整体机会温度" value={fmt(analysis.overall_score, 0)} note={`${analysis.overall_temperature || '—'}`} />
      <Metric label="数据截至" value={shortDate(analysis.as_of?.cs)} note={`申万 ${shortDate(analysis.as_of?.sw)}`} />
    </div>
    {analysis.erp_diagnostics?.confirmed === false && <div className="notice warn">ERP 盈利端未确认：{analysis.erp_diagnostics.note}</div>}

    <div className="grid two-one">
      <Panel title="桶目标与实际偏离" subtitle="实际偏离仅在有效建账后计算；现金计入防御桶。" actions={<button className="text-button" onClick={() => navigate('allocation')}>查看配置 →</button>}>
        <DataTable responsiveCards maxHeight={390} rows={buckets.filter((b: any) => b.target > 0 || b.base > 0)} rowKey={b => b.id} columns={[
          { key: 'name', label: '资产桶' },
          { key: 'target', label: '目标', align: 'right', render: b => pct(b.target, 1) },
          { key: 'target_amount', label: '目标金额', align: 'right', render: b => fmt(b.target_amount, 0) },
          { key: 'current_weight', label: '实际', align: 'right', render: b => portfolio.has_account ? pct(b.current_weight, 1) : '待建账' },
          { key: 'deviation', label: '偏离', align: 'right', render: b => !portfolio.has_account || b.deviation === undefined ? '—' : <span className={Math.abs(b.deviation) >= 0.05 ? 'negative' : ''}>{pct(b.deviation, 1, true)}</span> },
          { key: 'action', label: '动作', render: b => portfolio.has_account ? (b.action || '—') : '待建账' },
        ]} />
      </Panel>
      <Panel title="下一步">
        <div className="advice-list">{actions.length ? actions.slice(0, 7).map((line: string, i: number) => <div className="advice-item" key={i}><span>{String(i + 1).padStart(2, '0')}</span><p>{line}</p></div>) : <Empty title="暂无建议" detail="运行本地重算后生成。" />}</div>
        <button className="button primary full" onClick={() => navigate('portfolio')}>{SNAPSHOT ? '查看持仓与交易记录' : '进入持仓与交易记录'}</button>
      </Panel>
    </div>

    <div className="grid two-one">
      <Panel title="启用标的执行计划" subtitle="金额按当前本金生成；首月/后续计划以配置页为准。" actions={<button className="text-button" onClick={() => navigate('portfolio')}>实际持仓 →</button>}>
        <DataTable maxHeight={360} rows={instruments} rowKey={i => i.code} columns={[
          { key: 'code', label: '代码' }, { key: 'name', label: '名称' },
          { key: 'bucket_name', label: '桶' },
          { key: 'target_weight', label: '目标权重', align: 'right', render: i => pct(i.target_weight, 2) },
          { key: 'target_amount', label: '目标金额', align: 'right', render: i => fmt(i.target_amount, 0) },
          { key: 'price', label: '现价', align: 'right', render: i => fmt(i.price, 3) },
        ]} />
      </Panel>
      <Panel title="金额计划">
        {!SNAPSHOT && <div className="form-stack">
          <label>计划本金（元）<input inputMode="decimal" value={capValue} onChange={e => setCapital(e.target.value)} /></label>
          <label>每月新增（元）<input inputMode="decimal" value={monthValue} onChange={e => setMonthly(e.target.value)} /></label>
          <button className="button secondary" disabled={saving} onClick={saveProfile}>{saving ? '保存中…' : '保存金额计划'}</button>
          {profileMsg && <p className="form-message">{profileMsg}</p>}
        </div>}
        {SNAPSHOT && <div className="definition-list">
          <div><span>计划本金</span><b>{fmt(profile.capital, 0)} 元</b></div>
          <div><span>每月新增</span><b>{fmt(profile.monthly, 0)} 元</b></div>
          <div><span>模式</span><b>只读快照，参数不可修改</b></div>
        </div>}
        <div className="definition-list">
          <div><span>分析生成</span><b>{analysis.generated_at || '—'}</b></div>
          <div><span>配置版本</span><b>{analysis.config_version || '—'}</b></div>
          <div><span>配置指纹</span><b className="mono">{String(data.config_hash || '').slice(0, 12) || '—'}</b></div>
          <div><span>分析门禁</span><b>{analysisReadyLabel}</b></div>
          <div><span>决策门禁</span><b>{decisionReadyLabel}</b></div>
          <div><span>数据问题</span><b>{quality.issue_count || 0} 项</b></div>
        </div>
        <JsonDetails data={{ config_hash: data.config_hash, freshness: data.freshness, quality: data.quality }} />
      </Panel>
    </div>
    <Panel title="决策快照" subtitle={`最近 ${(snapData.snapshots || []).length} 次日级分析快照；只有与上一次不同时才列出变化。`}>
      {(snapData.snapshots || []).length < 2
        ? <Empty title="暂无可对比的快照" detail="每次本地重算后按日保留一条快照，有第二次之后即可对比。" />
        : <>
          {(snapData.changes || []).length || (snapData.bucket_changes || []).length ? <div className="advice-list">
            {(snapData.changes || []).map((c: any) => <div className="advice-item" key={c.field}><span>Δ</span><p>{c.label} 由 {fmt(c.from, 2)} 变为 {fmt(c.to, 2)}（{signed(c.delta, 2)}）</p></div>)}
            {(snapData.bucket_changes || []).map((c: any) => <div className="advice-item" key={c.id}><span>桶</span><p>{c.name} 目标权重 {pct(c.from, 1)} → {pct(c.to, 1)}（{signed(c.delta * 100, 1)}pp）</p></div>)}
          </div> : <div className="notice info">与上一次快照一致：ERP、权益目标与各桶目标都没有变化。</div>}
          <DataTable maxHeight={300} rows={snapData.snapshots} rowKey={(r: any) => r.id} columns={[
            { key: 'generated_at', label: '生成时间', render: (r: any) => String(r.generated_at || '').slice(0, 16) },
            { key: 'data_as_of', label: '数据截至', render: (r: any) => shortDate(r.data_as_of) },
            { key: 'erp', label: 'ERP(%)', align: 'right', render: (r: any) => fmt(r.erp, 2) },
            { key: 'equity_target', label: '权益目标', align: 'right', render: (r: any) => pct(r.equity_target, 0) },
          ]} />
        </>}
    </Panel>
    <footer className="disclaimer">仅用于个人记录与研究，不构成投资建议。</footer>
  </>
}
