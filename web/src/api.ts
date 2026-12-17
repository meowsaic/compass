export async function api<T = any>(path: string, opts?: { method?: string; body?: any }): Promise<T> {
  const method = opts?.method || 'GET'
  const headers: Record<string, string> = {}
  if (opts?.body !== undefined) headers['Content-Type'] = 'application/json'
  if (method !== 'GET') headers['x-compass-request'] = '1'
  const res = await fetch(path, {
    method,
    headers,
    body: opts?.body !== undefined ? JSON.stringify(opts.body) : undefined,
  })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    const message = data?.error?.message || `请求失败（HTTP ${res.status}）`
    throw new Error(message)
  }
  return data as T
}

export const isNum = (v: any): v is number => typeof v === 'number' && Number.isFinite(v)

export const fmtPct = (v: any, digits = 1): string => {
  if (!isNum(v)) return '—'
  return `${(v * 100).toFixed(digits)}%`
}

export const fmtPctRaw = (v: any, digits = 1): string => {
  if (!isNum(v)) return '—'
  return `${v.toFixed(digits)}%`
}

export const fmtNum = (v: any, digits = 2): string => {
  if (!isNum(v)) return '—'
  return v.toFixed(digits)
}

export const fmtMoney = (v: any, digits = 2): string => {
  if (!isNum(v)) return '—'
  return v.toLocaleString('zh-CN', { minimumFractionDigits: digits, maximumFractionDigits: digits })
}

export const fmtSigned = (v: any, digits = 2): string => {
  if (!isNum(v)) return '—'
  return `${v >= 0 ? '+' : ''}${v.toFixed(digits)}`
}

export const fmtYi = (v: any, digits = 1): string => {
  if (!isNum(v)) return '—'
  return `${v.toLocaleString('zh-CN', { maximumFractionDigits: digits, minimumFractionDigits: digits })} 亿`
}

export const fmtDate = (v: any): string => {
  if (!v) return '—'
  return String(v).slice(0, 10)
}

export const fmtTime = (v: any): string => {
  if (!v) return '—'
  return String(v).replace('T', ' ').slice(0, 19)
}

export const stanceTone = (stance?: string): string => {
  if (stance === '关注') return 'good'
  if (stance === '暂不关注') return 'bad'
  if (stance === '数据不足') return 'muted'
  return 'warn'
}

export const statusTone = (status?: string): string => {
  const s = String(status || '').toLowerCase()
  if (['ready', 'ok', 'completed', 'healthy', 'none'].includes(s)) return 'good'
  if (['degraded', 'warning', 'partial', 'unavailable', 'triggered'].includes(s)) return 'warn'
  if (['blocked', 'error', 'failed', 'breached'].includes(s)) return 'bad'
  return 'muted'
}
