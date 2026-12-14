export const SNAPSHOT = import.meta.env.MODE === 'snapshot'

const SNAPSHOT_FILES: Record<string, string> = {
  '/api/health': 'health',
  '/api/overview': 'overview',
  '/api/config': 'config',
  '/api/industries': 'industries',
  '/api/portfolio': 'portfolio',
  '/api/backtest': 'backtest',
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
