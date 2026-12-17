import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import type { Locator, Page } from '@playwright/test'

const here = path.dirname(fileURLToPath(import.meta.url))

export const formalDb = process.env.COMPASS_E2E_DB
  ? path.resolve(process.env.COMPASS_E2E_DB)
  : path.resolve(here, '../../data/compass.db')
export const hasData = fs.existsSync(formalDb)
export const missingData = `缺少 ${formalDb}：E2E 需要本地正式库的只读副本（可用 COMPASS_E2E_DB 指向 r3 副本），请先恢复数据；本次显式 skip`

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/** 按面板 h2 标题定位 Panel，避免依赖页面顺序。 */
export function panelByTitle(page: Page, title: string): Locator {
  return page.locator('.panel').filter({ has: page.getByRole('heading', { name: title, exact: true }) })
}

/** 定位 definition-list 的某一项右侧值（第一个 b）。 */
export function definitionField(scope: Locator, label: string): Locator {
  return scope.locator('.definition-list > div').filter({ hasText: label }).locator('b')
}

/** 按 Metric 的 label 精确匹配指标卡片。 */
export function metricByLabel(page: Page, label: string): Locator {
  return page.locator('.metric').filter({
    has: page.locator('.metric-label', { hasText: new RegExp(`^${escapeRegExp(label)}$`) }),
  })
}
