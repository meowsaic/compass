import { useEffect, useState } from 'react'
import DecisionPage from './pages/Decision'
import ResearchPage from './pages/Research'
import HoldingsPage from './pages/Holdings'
import BacktestPage from './pages/Backtest'
import DataPage from './pages/Data'

const PAGES = [
  { id: 'decision', index: '01', label: '决策', en: 'DECISION', title: '核心决策', component: DecisionPage },
  { id: 'research', index: '02', label: '研究', en: 'RESEARCH', title: '研究与资金面', component: ResearchPage },
  { id: 'holdings', index: '03', label: '持仓', en: 'HOLDINGS', title: '实盘持仓', component: HoldingsPage },
  { id: 'backtest', index: '04', label: '回测', en: 'BACKTEST', title: '核心回测', component: BacktestPage },
  { id: 'data', index: '05', label: '数据', en: 'DATA', title: '数据质量', component: DataPage },
] as const

type PageId = (typeof PAGES)[number]['id']

function pageFromHash(): PageId {
  const hash = window.location.hash.replace(/^#\/?/, '')
  const hit = PAGES.find((p) => p.id === hash)
  return hit ? hit.id : 'decision'
}

export default function App() {
  const [page, setPage] = useState<PageId>(pageFromHash())

  useEffect(() => {
    const onHash = () => setPage(pageFromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const navigate = (id: PageId) => {
    window.location.hash = `#/${id}`
    setPage(id)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const current = PAGES.find((p) => p.id === page) || PAGES[0]
  const Page = current.component

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand-block">
          <div className="brand-mark">
            <span className="brand-dot" />
            <span>投资罗盘</span>
          </div>
          <div className="brand-sub">COMPASS · DECISION DESK</div>
        </div>
        <nav className="nav">
          {PAGES.map((item) => (
            <button
              key={item.id}
              className={`nav-item ${item.id === page ? 'active' : ''}`}
              onClick={() => navigate(item.id)}
            >
              <span className="nav-index">{item.index}</span>
              <span className="nav-label">{item.label}</span>
              <span className="nav-en">{item.en}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div>个人投资罗盘 v7.0.0</div>
          <div>核心决策 · 建议层 · 核心回测</div>
        </div>
      </aside>
      <main className="main">
        <Page />
      </main>
    </div>
  )
}
