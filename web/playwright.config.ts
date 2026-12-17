import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from '@playwright/test'
import { writeFormalSnapshot } from './e2e/formal-guard'

// 配置加载发生在 webServer 启动之前：此处记录正式文件哈希，globalTeardown 再核对。
writeFormalSnapshot()

const here = path.dirname(fileURLToPath(import.meta.url))
const evidence = path.resolve(here, 'test-results/e2e-evidence')
fs.mkdirSync(evidence, { recursive: true })
const python = process.env.COMPASS_E2E_PYTHON ?? (process.platform === 'win32' ? 'python' : 'python3')

export default defineConfig({
  testDir: './e2e',
  // 资金面冷启动在隔离库上实测 13–25 秒，且本地重算会再次令缓存失效；
  // 90 秒总预算会在两次冷启动后耗尽，这里按实际耗时放宽。
  timeout: 180_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  // 证据目录与 Playwright 输出目录分开，避免每次运行被清空。
  outputDir: './test-results/playwright',
  globalTeardown: './e2e/global-teardown.ts',
  reporter: [['list'], ['json', { outputFile: path.join(evidence, 'playwright-results.json') }]],
  use: {
    baseURL: 'http://127.0.0.1:8766',
    headless: true,
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
  },
  webServer: {
    command: `${python} e2e/start-server.py`,
    url: 'http://127.0.0.1:8766/api/health',
    reuseExistingServer: false,
    // 本机环境完整导入 pandas 与 Web 服务实测约 60–90 秒，30 秒会误判启动失败。
    timeout: 240_000,
    env: {
      ...process.env,
      COMPASS_E2E_PORT: '8766',
      PYTHONUTF8: '1',
    },
  },
})
