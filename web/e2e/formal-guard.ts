import { createHash } from 'node:crypto'
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const root = resolve(here, '../..')
const formalDb = resolve(root, 'data/compass.db')
const configsDir = resolve(root, 'configs')

/** 正式文件：E2E 期间必须逐字节不变；configs 六域与 WAL/SHM 一并守卫。 */
export function formalFiles(): string[] {
  const files: string[] = [formalDb]
  if (existsSync(configsDir)) {
    for (const name of readdirSync(configsDir).filter((item) => item.endsWith('.json')).sort()) {
      files.push(join(configsDir, name))
    }
  }
  for (const suffix of ['-wal', '-shm']) {
    const file = `${formalDb}${suffix}`
    if (existsSync(file)) files.push(file)
  }
  return files.filter(existsSync)
}

export const SNAPSHOT_FILE = join(tmpdir(), 'compass-e2e-formal-before.json')

export function snapshotFormal(): Record<string, string> {
  const result: Record<string, string> = {}
  for (const file of formalFiles()) {
    result[file] = createHash('sha256').update(readFileSync(file)).digest('hex')
  }
  return result
}

/** 在配置加载阶段（webServer 启动之前）落盘，供 globalTeardown 对照。 */
export function writeFormalSnapshot(): void {
  writeFileSync(SNAPSHOT_FILE, JSON.stringify(snapshotFormal()), 'utf-8')
}

export function readFormalSnapshot(): Record<string, string> {
  return JSON.parse(readFileSync(SNAPSHOT_FILE, 'utf-8')) as Record<string, string>
}

export function assertFormalUnchanged(before: Record<string, string>): void {
  const after = snapshotFormal()
  const files = new Set([...Object.keys(before), ...Object.keys(after)])
  const changed = [...files].filter((file) => before[file] !== after[file])
  if (changed.length > 0) {
    throw new Error(`E2E 改动了正式文件：${changed.join(', ')}`)
  }
}
