import { lazy, Suspense, useEffect, useState } from 'react'
import { api, SNAPSHOT } from './api'
import { Drawer, Loading, Status } from './components'

const Overview = lazy(() => import('./pages/Overview'))
const Decision = lazy(() => import('./pages/Decision'))
const Advisory = lazy(() => import('./pages/Advisory'))
const Allocation = lazy(() => import('./pages/Allocation'))
const Portfolio = lazy(() => import('./pages/Portfolio'))
const Industries = lazy(() => import('./pages/Industries'))
const Flows = lazy(() => import('./pages/Flows'))
const Backtest = lazy(() => import('./pages/Backtest'))
const DataSettings = lazy(() => import('./pages/DataSettings'))

const PAGES = [
  { id: 'overview', label: '总览', key: '1', group: '决策' },
  { id: 'decision', label: '决策', key: '8', group: '决策' },
  { id: 'advisory', label: '建议', key: '9', group: '研究' },
  { id: 'allocation', label: '配置', key: '2', group: '决策' },
  { id: 'portfolio', label: '持仓', key: '3', group: '执行' },
  { id: 'industries', label: '行业', key: '4', group: '研究' },
  { id: 'flows', label: '资金面', key: '5', group: '研究' },
  { id: 'backtest', label: '回测', key: '6', group: '研究' },
  { id: 'data', label: '数据', key: '7', group: '系统' },
].filter(page => !SNAPSHOT || page.id !== 'data')

function currentPage() {
  const hash = window.location.hash.replace('#/', '')
  return PAGES.some(p => p.id === hash) ? hash : 'overview'
}

export default function App() {
  const [page, setPage] = useState(currentPage)
  const [tasksOpen, setTasksOpen] = useState(false)
  const [tasks, setTasks] = useState<any[]>([])
  const [health, setHealth] = useState<any>(null)
  const [navOpen, setNavOpen] = useState(false)

  function navigate(id: string) {
    window.location.hash = `/${id}`
    setPage(id)
    setNavOpen(false)
    window.scrollTo({ top: 0, behavior: 'instant' })
  }

  async function loadTasks() {
    if (SNAPSHOT) return
    try {
      const result = await api.get<any>('/api/tasks')
      const next = result.tasks || []
      // 每 3 秒轮询一次；内容没变时保持旧引用，避免整棵页面树（含图表实例）
      // 无谓重渲染，否则用户的图表交互状态（如图例筛选）会被反复重置。
      const nextJson = JSON.stringify(next)
      setTasks(prev => JSON.stringify(prev) === nextJson ? prev : next)
    } catch { /* 健康状态会显示连接问题 */ }
  }
  useEffect(() => {
    const onHash = () => setPage(currentPage())
    window.addEventListener('hashchange', onHash)
    api.get<any>('/api/health').then(setHealth).catch(() => setHealth({ ok: false }))
    if (!SNAPSHOT) loadTasks()
    const timer = SNAPSHOT ? 0 : window.setInterval(loadTasks, 3000)
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName) || e.metaKey || e.ctrlKey || e.altKey) return
      const found = PAGES.find(p => p.key === e.key)
      if (found) navigate(found.id)
      if (!SNAPSHOT && e.key.toLowerCase() === 'l') setTasksOpen(true)
    }
    window.addEventListener('keydown', onKey)
    return () => { window.removeEventListener('hashchange', onHash); window.removeEventListener('keydown', onKey); window.clearInterval(timer) }
  }, [])

  const running = tasks.some(t => ['running', 'queued'].includes(t.status))
  const failed = tasks.some(t => t.status === 'failed')
  const partial = tasks.some(t => t.status === 'partial')
  const snapshotDate = String(health?.analysis_generated_at || health?.generated_at || '').slice(0, 16)
  return <div className="app-shell">
    <aside className={`sidebar ${navOpen ? 'open' : ''}`}>
      <div className="brand"><span className="brand-mark" aria-hidden="true" /><div><b>投资罗盘</b><small>{SNAPSHOT ? 'READ-ONLY SNAPSHOT' : 'COMPASS · LOCAL'}</small></div></div>
      <nav aria-label="主导航">
        {['决策', '执行', '研究', '系统'].map(group => {
          const pages = PAGES.filter(p => p.group === group)
          if (!pages.length) return null
          return <div className="nav-group" key={group}><div className="nav-label">{group}</div>{pages.map(p => <button key={p.id} className={page === p.id ? 'active' : ''} aria-current={page === p.id ? 'page' : undefined} onClick={() => navigate(p.id)}><span>{p.label}</span><kbd>{p.key}</kbd></button>)}</div>
        })}
      </nav>
      <div className="sidebar-foot"><div className="privacy-dot" /><span>{SNAPSHOT ? '静态只读快照 · 不自动更新' : '数据仅存本机 · 不自动交易'}</span><small>v{health?.version || '6.0.0'}{SNAPSHOT && snapshotDate ? ` · ${snapshotDate.slice(0, 10)}` : ''}</small></div>
    </aside>
    {navOpen && <button className="nav-scrim" aria-label="关闭导航" onClick={() => setNavOpen(false)} />}
    <main>
      <header className="topbar">
        <button className="mobile-menu" onClick={() => setNavOpen(v => !v)} aria-label="打开导航">☰</button>
        <div className="breadcrumb">个人投资罗盘 <span>/</span> {PAGES.find(p => p.id === page)?.label}</div>
        <div className="topbar-actions">{SNAPSHOT
          ? <Status tone="info">只读快照{snapshotDate ? ` · ${snapshotDate}` : ''}</Status>
          : <><Status tone={health?.ok === false ? 'bad' : running ? 'info' : failed || partial ? 'warn' : 'good'}>{health?.ok === false ? '服务未连接' : running ? '后台任务运行中' : failed ? '最近任务失败' : partial ? '部分数据更新失败' : '本地服务正常'}</Status><button className="task-button" onClick={() => setTasksOpen(true)}>任务日志 {tasks.length > 0 && <span>{tasks.length}</span>}</button></>}
        </div>
      </header>
      <div className="page-content">
        {SNAPSHOT && <div className="notice info snapshot-notice">这是基于本机数据生成的静态只读快照，不会自动刷新；交易、现金与策略参数均不能在此修改。所有金额仅用于个人记录与研究，不构成投资建议。</div>}
        <Suspense fallback={<Loading />}>
          {page === 'overview' && <Overview navigate={navigate} />}
          {page === 'decision' && <Decision />}
          {page === 'advisory' && <Advisory />}
          {page === 'allocation' && <Allocation />}
          {page === 'portfolio' && <Portfolio />}
          {page === 'industries' && <Industries />}
          {page === 'flows' && <Flows />}
          {page === 'backtest' && <Backtest />}
          {page === 'data' && !SNAPSHOT && <DataSettings />}
        </Suspense>
      </div>
    </main>
    {!SNAPSHOT && <Drawer open={tasksOpen} title="后台任务与本地日志" onClose={() => setTasksOpen(false)}>
      <div className="task-list">{tasks.length ? tasks.map(t => <details key={t.id} className="task-item" open={t.status === 'running'}><summary><Status tone={t.status === 'completed' ? 'good' : t.status === 'failed' ? 'bad' : t.status === 'partial' ? 'warn' : 'info'}>{t.status}</Status><b>{t.kind}</b><time>{t.created_at?.slice(11, 19)}</time></summary><p>{t.message}</p>{t.error && <pre className="error-text">{JSON.stringify(t.error, null, 2)}</pre>}<pre className="task-log">{(t.logs || []).map((l: any) => `${l.at?.slice(11, 19)} ${l.message}`).join('\n') || '暂无日志'}</pre></details>) : <p className="muted">还没有后台任务。更新、回测和行情刷新会在这里保留结果。</p>}</div>
    </Drawer>}
  </div>
}
