export const SNAPSHOT = import.meta.env.MODE === 'snapshot'

export interface DataBasis {
  basis: string
  is_confirmed_holding: boolean
  frequency?: string
  note?: string
}

export interface ConfirmedHoldingsSummary extends DataBasis {
  as_of?: string | null
  report_period_as_of?: string | null
  available_as_of?: string | null
  etf_count: number
  shares_yi?: number | null
  value_yi?: number | null
  priced_count?: number
  missing_price_count?: number
  publish_date_known_count?: number
  periods?: Record<string, number>
  oldest_period?: string | null
  mixed_periods?: boolean
}

export interface MonthlyFlowRow {
  month: string
  net_yi: number | null
}

export interface ShareFlowProxySummary extends DataBasis {
  scope?: string
  scope_label?: string
  scope_count?: number
  configured_count?: number
  as_of?: string | null
  etf_count?: number
  priced_count?: number
  missing_price_count?: number
  stale_count?: number
  shares_yi?: number | null
  value_yi?: number | null
  net_20d_yi?: number | null
  net_20d_coverage?: string | null
  monthly_flow?: MonthlyFlowRow[]
}

export interface MarginYoy {
  delta: number | null
  pct: number | null
  base_date: string | null
  base: number | null
}

export interface MarginView {
  as_of?: string
  rows?: number
  start?: string
  latest?: Record<string, number | null>
  pct_all?: Record<string, number | null>
  pct_3y?: Record<string, number | null>
  change?: Record<string, Record<string, number | null>>
  yoy?: Record<string, MarginYoy>
  implied?: Record<string, number | null>
  series?: Record<string, any>[]
  trend?: Record<string, any>[]
  trend_start?: string | null
  trend_end?: string | null
  range_change?: Record<string, number | null>
  metrics?: string[]
  [key: string]: any
}

export interface NationalTeamView {
  range_change?: Record<string, number | null>
  price_coverage?: Record<string, number>
  as_of?: { shares?: string | null; prices?: string | null; holders?: string | null; view?: string }
  windows?: number[]
  groups?: Record<string, any>[]
  etfs?: Record<string, any>[]
  broad?: Record<string, any>
  total?: Record<string, any>
  configured_count?: number
  missing_codes?: string[]
  series?: Record<string, any>[]
  monthly_flow?: MonthlyFlowRow[]
  trend?: Record<string, any>[]
  trend_basis?: string
  trend_note?: string
  trend_etf_count?: number
  trend_start?: string | null
  split_days?: number
  holders?: Record<string, any>[]
  holders_total?: Record<string, any>
  data_basis?: Record<string, DataBasis>
  confirmed_holdings?: ConfirmedHoldingsSummary
  share_flow_proxy?: ShareFlowProxySummary
  index_aggregates?: Record<string, any>[]
  universe?: Record<string, any>
  broad_index_trend?: Record<string, any>
  empty_reason?: string
  [key: string]: any
}

export interface FlowsPayload {
  margin?: MarginView
  national_team?: NationalTeamView
  fund_position?: Record<string, any>
  fund_industry?: Record<string, any>
  summary?: { label: string; value: string; note?: string }[]
  trend_range?: string
  granularity?: string
  [key: string]: any
}

export interface FieldCoverage {
  expected: number
  present: string[]
  missing: string[]
  ratio: number | null
}

export interface DatasetIssue {
  code: string
  severity: 'error' | 'warning' | string
  message: string
  dataset?: string
  ref?: string
  field?: string
  last_date?: string | null
}

export interface DatasetItem {
  key: string
  title: string
  category?: string
  provider?: string
  frequency?: string
  unit?: string
  rows: number
  refs: number
  fields: number
  first_date?: string | null
  last_date?: string | null
  age_days?: number | null
  max_age_days?: number | null
  status?: 'ok' | 'warning' | 'error' | string
  freshness_status?: 'ok' | 'warning' | 'stale' | 'empty' | string
  critical?: boolean
  affects_decision_ready?: boolean
  in_database?: boolean
  field_coverage?: FieldCoverage
  issues?: DatasetIssue[]
  last_fetch?: Record<string, any> | null
  [key: string]: any
}

export interface DataQualityPayload {
  checked_at?: string
  analysis_ready?: boolean
  decision_ready?: boolean
  blockers?: DatasetIssue[]
  warnings?: DatasetIssue[]
  decision_issues?: DatasetIssue[]
  status?: string
  analysis_status?: string
  decision_status?: string
  issue_count?: number
  blocking_issue_count?: number
  decision_blocker_count?: number
  decision_warning_count?: number
  issues?: DatasetIssue[]
  datasets?: DatasetItem[]
  definitions?: Record<string, any>
  readiness_note?: Record<string, string>
  fetch_log?: Record<string, any>[]
  artifacts?: Record<string, any>[]
  verification?: Record<string, any>
  [key: string]: any
}

const SNAPSHOT_FILES: Record<string, string> = {
  '/api/health': 'health',
  '/api/overview': 'overview',
  '/api/config': 'config',
  '/api/industries': 'industries',
  '/api/portfolio': 'portfolio',
  '/api/backtest': 'backtest',
  '/api/decision': 'decision',
  '/api/advisory': 'advisory',
  '/api/decision-snapshots': 'decision-snapshots',
  '/api/industry-position': 'industry-position',
  '/api/source-health': 'source-health',
}

function snapshotFile(path: string): string | null {
  const [pathname, query = ''] = path.split('?', 2)
  if (pathname === '/api/flows') {
    const params = new URLSearchParams(query)
    return `flows-${params.get('range') || '3y'}-${params.get('granularity') || 'week'}`
  }
  return SNAPSHOT_FILES[pathname] || null
}

export class ApiError extends Error {
  code: string
  details?: unknown
  constructor(message: string, code = 'request_failed', details?: unknown) {
    super(message)
    this.code = code
    this.details = details
  }
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const method = options.method || 'GET'
  if (SNAPSHOT && method !== 'GET') {
    throw new ApiError('静态快照为只读模式，不支持修改或运行任务', 'snapshot_readonly')
  }
  const headers = new Headers(options.headers)
  if (method !== 'GET') headers.set('X-Compass-Request', '1')
  if (options.body) headers.set('Content-Type', 'application/json')
  const file = SNAPSHOT ? snapshotFile(path) : null
  if (SNAPSHOT && (!file || !/^[a-z0-9-]+$/.test(file))) {
    throw new ApiError('该功能未包含在静态快照中', 'snapshot_unavailable')
  }
  const url = file ? `${import.meta.env.BASE_URL}snapshot/${file}.json` : path
  const response = await fetch(url, { ...options, headers })
  const body = await response.json().catch(() => ({}))
  if (!response.ok) {
    const error = body?.error || {}
    const detail = Array.isArray(error.details)
      ? error.details.map((x: { msg?: string; loc?: string[] }) => `${(x.loc || []).slice(1).join('.')}: ${x.msg || ''}`).join('；')
      : ''
    throw new ApiError(detail || error.message || `请求失败 (${response.status})`, error.code, error.details)
  }
  return body as T
}

export const api = {
  get: <T>(path: string) => request<T>(path),
  put: <T>(path: string, body: unknown) => request<T>(path, { method: 'PUT', body: JSON.stringify(body) }),
  post: <T>(path: string, body?: unknown) => request<T>(path, { method: 'POST', body: body === undefined ? undefined : JSON.stringify(body) }),
  del: <T>(path: string) => request<T>(path, { method: 'DELETE' }),
}

export const fmt = (value: unknown, digits = 2, empty = '—') => {
  const n = Number(value)
  return value === null || value === undefined || value === '' || !Number.isFinite(n) ? empty : n.toLocaleString('zh-CN', { minimumFractionDigits: digits, maximumFractionDigits: digits })
}
export const pct = (value: unknown, digits = 1, signed = false) => {
  const n = Number(value)
  if (value === null || value === undefined || !Number.isFinite(n)) return '—'
  const sign = signed && n > 0 ? '+' : ''
  return `${sign}${(n * 100).toFixed(digits)}%`
}
export const signed = (value: unknown, digits = 1) => {
  const n = Number(value)
  if (value === null || value === undefined || !Number.isFinite(n)) return '—'
  return `${n > 0 ? '+' : ''}${n.toFixed(digits)}`
}
export const shortDate = (value: unknown) => value ? String(value).slice(0, 10) : '—'
export const readinessText = (value: unknown) => value === true ? '可用' : value === false ? '阻断' : '未知（旧快照未提供）'
export const readinessTone = (value: unknown): 'good' | 'bad' | 'neutral' => value === true ? 'good' : value === false ? 'bad' : 'neutral'
