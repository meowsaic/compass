import { test, expect } from '@playwright/test'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const here = path.dirname(fileURLToPath(import.meta.url))
const evidence = path.resolve(here, '../test-results/e2e-evidence')
const formalDb = process.env.COMPASS_E2E_DB
  ? path.resolve(process.env.COMPASS_E2E_DB)
  : path.resolve(here, '../../data/compass.db')
const hasData = fs.existsSync(formalDb)
const missingData = `缺少 ${formalDb}：E2E 需要本地正式库的只读副本，请先运行 python -m compass update；本次显式 skip`
fs.mkdirSync(evidence, { recursive: true })
const errors: string[] = []

test.beforeEach(async ({ page }) => {
  page.on('pageerror', e => errors.push(e.message))
})

test('键盘导航、焦点与图表文本等价信息', async ({ page }) => {
  test.skip(!hasData, missingData)
  await page.goto('/')
  await expect(page.locator('.eyebrow').filter({ hasText: 'DECISION DESK' })).toBeVisible()
  await page.keyboard.press('5')
  await expect(page.locator('.eyebrow').filter({ hasText: 'LIQUIDITY' })).toBeVisible()
  await page.getByRole('button', { name: '显示数值表' }).focus()
  await page.keyboard.press('Enter')
  await expect(page.getByRole('table').filter({ hasText: '期末日期' }).first()).toBeVisible()
  const focused = await page.evaluate(() => ({ tag: document.activeElement?.tagName, text: document.activeElement?.textContent?.trim() }))
  expect(focused.tag).toBe('BUTTON')
  const chartImg = page.getByRole('img', { name: /两融|余额/ }).first()
  await expect(chartImg).toBeVisible()
  const chartAria = await chartImg.getAttribute('aria-label')
  expect(chartAria).toBeTruthy()
  const tableText = await page.getByRole('table').filter({ hasText: '期末日期' }).first().textContent()
  expect(tableText).toContain('两融余额')
  fs.writeFileSync(path.join(evidence, 'keyboard-a11y.json'), JSON.stringify({ passed: true, focused, chartCount: await page.locator('canvas').count(), numericTableVisible: true, chartAria }, null, 2))
})

test('七页渲染、资金趋势、交易闭环与窄屏', async ({ page }) => {
  test.skip(!hasData, missingData)
  await page.setViewportSize({ width: 1440, height: 1000 })
  await page.goto('/')
  await expect(page.locator('.eyebrow').filter({ hasText: 'DECISION DESK' })).toBeVisible({ timeout: 15000 })
  await page.screenshot({ path: path.join(evidence, '01-overview.png'), fullPage: true })
  expect(await page.locator('.metric').count()).toBeGreaterThanOrEqual(5)

  const pages = [
    ['配置', 'ALLOCATION'],
    ['持仓', 'PORTFOLIO'],
    ['行业', 'RESEARCH'],
    ['资金面', 'LIQUIDITY'],
    ['回测', 'BACKTEST'],
    ['数据', 'DATA'],
  ]
  for (const [nav, eyebrow] of pages) {
    await page.getByRole('button', { name: new RegExp(`^${nav}`) }).first().click()
    // 资金面首屏要冷启动聚合基金仓位/行业视图（隔离库无缓存，实测约 13 秒），
    // 10 秒会稳定误判为“页面没渲染”。
    await expect(page.locator('.eyebrow').filter({ hasText: eyebrow })).toBeVisible({ timeout: 25000 })
    await expect(page.locator('.error-box')).toHaveCount(0)
  }

  await page.getByRole('button', { name: /^数据/ }).first().click()
  const exportResponse = page.waitForResponse(r => r.url().includes('/api/data/export') && r.request().method() === 'POST')
  await page.getByRole('button', { name: '导出 CSV + JSON' }).click()
  const exported = await (await exportResponse).json()
  expect(exported.count).toBeGreaterThan(0)
  for (const file of exported.paths) {
    expect(fs.statSync(file).size).toBeGreaterThan(0)
  }
  await expect(page.locator('.notice').filter({ hasText: '已导出' })).toBeVisible()

  const recalcResponse = page.waitForResponse(r => r.url().includes('/api/tasks/recalculate'))
  await page.getByRole('button', { name: '仅本地重算' }).click()
  const recalcTask = await (await recalcResponse).json()
  let finalTask: any
  for (let i = 0; i < 60; i++) {
    finalTask = await (await page.request.get(`/api/tasks/${recalcTask.id}`)).json()
    if (['completed', 'partial', 'failed'].includes(finalTask.status)) break
    await page.waitForTimeout(250)
  }
  expect(finalTask.status).toBe('completed')

  await page.getByRole('button', { name: /^资金面/ }).first().click()
  // 本地重算会改写 artifacts、令全部帧缓存失效，资金面必须冷启动重算一次。
  await expect(page.getByRole('heading', { name: '两融历史趋势' })).toBeVisible({ timeout: 45000 })
  await expect(page.locator('canvas').first()).toBeVisible()
  await page.getByRole('button', { name: '1年', exact: true }).click()
  await page.getByRole('button', { name: '月', exact: true }).click()
  await page.getByLabel('两融指标').selectOption('balance_ratio')
  await expect(page.locator('.range-summary').filter({ hasText: '区间变化' })).toContainText('最新')
  await page.getByRole('button', { name: '显示数值表' }).click()
  await expect(page.locator('.table-wrap').filter({ hasText: '期末日期' }).first()).toBeVisible()
  // 历史不足 5 年时也必须按可得样本出图，不能退化为空态。
  const fiveYear = page.waitForResponse(r => r.url().includes('/api/flows') && r.url().includes('range=5y'))
  await page.getByRole('button', { name: '5年', exact: true }).click()
  await fiveYear
  await expect(page.getByText('暂无宽基 ETF 趋势')).toHaveCount(0)
  await expect(page.getByRole('heading', { name: '宽基 ETF 份额与净申赎' })).toBeVisible()
  // 默认按宽基拆分：各宽基的份额与市值必须同时可见。
  await expect(page.getByRole('table').filter({ hasText: '最新市值(亿元)' }).first()).toBeVisible()
  await page.locator('.panel').filter({ hasText: '宽基 ETF 份额与净申赎' }).first().screenshot({ path: path.join(evidence, '02-flows-index-split.png') })
  await page.getByRole('button', { name: '全部合计', exact: true }).click()
  await page.getByRole('button', { name: '累计净申购', exact: true }).click()
  await page.locator('summary').filter({ hasText: '查看 ETF 趋势数值表' }).click()
  // 完整累计与“已知累计”必须同时可见，缺口不能被参考线顶替。
  await expect(page.getByRole('table').filter({ hasText: '已知累计(非完整)' }).first()).toBeVisible()
  await page.screenshot({ path: path.join(evidence, '02-flows-trends.png'), fullPage: true })

  await page.getByRole('button', { name: /^持仓/ }).first().click()
  await page.getByRole('button', { name: '录入买入' }).click()
  const dialog = page.getByRole('dialog', { name: '录入买入' })
  await expect(dialog).toBeVisible()
  // 非法输入必须留在表单内并给出可读错误，不能静默关闭。
  await dialog.getByLabel('代码').fill('bad')
  await dialog.getByLabel('份额').fill('0')
  await dialog.getByLabel('成交价').fill('0')
  await dialog.getByRole('button', { name: '确认买入' }).click()
  await expect(dialog.getByRole('alert')).toBeVisible()
  await expect(dialog).toBeVisible()
  await dialog.getByLabel('代码').fill('510300')
  await dialog.getByLabel('份额').fill('100')
  await dialog.getByLabel('成交价').fill('4.000')
  await dialog.getByLabel('费用（元）').fill('1')
  await dialog.getByRole('button', { name: '确认买入' }).click()
  await expect(dialog).toHaveCount(0)
  await expect(page.getByText('交易已写入，持仓与成本已重算。')).toBeVisible()
  await expect(page.locator('tbody').filter({ hasText: '510300' }).first()).toBeVisible()

  await page.getByRole('button', { name: '设置现金' }).click()
  const cashDialog = page.getByRole('dialog', { name: '设置现金余额' })
  await cashDialog.getByLabel('现金余额（元）').fill('10000')
  await cashDialog.getByRole('button', { name: '保存现金' }).click()
  await expect(cashDialog).toHaveCount(0)
  await expect(page.getByText('现金余额已保存。')).toBeVisible()
  await page.screenshot({ path: path.join(evidence, '03-portfolio-test-tx.png'), fullPage: true })

  // 刷新后交易仍在：确认写入落到 SQLite，而不是仅存在前端状态。
  await page.reload()
  await expect(page.getByRole('button', { name: /^持仓/ }).first()).toBeVisible({ timeout: 15000 })
  await page.getByRole('button', { name: /^持仓/ }).first().click()
  await expect(page.locator('tbody').filter({ hasText: '510300' }).first()).toBeVisible()

  // 删除测试交易，确保隔离库最终无测试持仓。
  const txRow = page.locator('table tbody tr').filter({ hasText: '510300' }).last()
  await txRow.getByRole('button', { name: '删除' }).click()
  const confirm = page.getByRole('dialog', { name: '确认删除交易记录' })
  await confirm.getByRole('button', { name: '确认删除并重新计算' }).click()
  await expect(confirm).toHaveCount(0)
  await expect(page.getByText('交易已删除，相关持仓和盈亏已重算。')).toBeVisible()

  await page.getByRole('button', { name: /^总览/ }).first().click()
  await page.getByLabel('计划本金（元）').fill('120000')
  await page.getByLabel('每月新增（元）').fill('800')
  await page.getByRole('button', { name: '保存金额计划' }).click()
  await expect(page.getByText('已保存，目标金额已按新本金重算。')).toBeVisible()
  await expect(page.locator('.panel').filter({ hasText: '桶目标与实际偏离' }).getByText('36,000').first()).toBeVisible()

  await page.setViewportSize({ width: 390, height: 844 })
  await page.reload()
  await expect(page.locator('.eyebrow').filter({ hasText: 'DECISION DESK' })).toBeVisible()
  const dimensions = await page.evaluate(() => ({ scrollWidth: document.documentElement.scrollWidth, innerWidth }))
  expect(dimensions.scrollWidth).toBeLessThanOrEqual(dimensions.innerWidth + 1)
  await page.screenshot({ path: path.join(evidence, '04-overview-mobile.png'), fullPage: true })
  await page.getByRole('button', { name: '打开导航' }).click()
  await expect(page.getByRole('navigation', { name: '主导航' })).toBeVisible()
  await page.getByRole('button', { name: /^资金面/ }).first().click()
  await expect(page.locator('.eyebrow').filter({ hasText: 'LIQUIDITY' })).toBeVisible()
  await page.screenshot({ path: path.join(evidence, '05-flows-mobile.png'), fullPage: true })

  expect(errors, errors.join('\n')).toEqual([])
  fs.writeFileSync(path.join(evidence, 'e2e-result.json'), JSON.stringify({ passed: true, console_page_errors: errors, mobile: dimensions, tested_at: new Date().toISOString() }, null, 2))
})

test('行业配置图例筛选不被轮询与重绘重置', async ({ page, request }) => {
  test.skip(!hasData, missingData)
  const flowsResponse = await request.get('/api/flows?range=3y&granularity=day')
  const flows = flowsResponse.ok() ? await flowsResponse.json() : {}
  const industryTrend = flows?.fund_industry?.trend || []
  test.skip(industryTrend.length < 2, '当前库无主动权益行业配置趋势数据（r3 仅含公开市场数据），跳过图例交互回归')
  await page.setViewportSize({ width: 1440, height: 1000 })
  await page.goto('/')
  await page.getByRole('button', { name: /^资金面/ }).first().click()
  const panel = page.locator('.panel').filter({ hasText: '主动权益行业配置' }).last()
  const chart = panel.locator('.chart').first()
  await expect(chart).toBeVisible({ timeout: 15000 })
  await chart.scrollIntoViewIfNeeded()
  await page.waitForTimeout(1200)
  const box = await chart.boundingBox()
  expect(box).toBeTruthy()
  const scanY = Math.round(box!.y + 12)
  const canvas = chart.locator('canvas').first()
  // 图例由 canvas 绘制：zrender 命中项时把 cursor 置为 pointer，据此定位每一项。
  const runs: number[][] = []
  for (let x = Math.round(box!.x + 6); x < Math.round(box!.x + box!.width - 6); x += 4) {
    await page.mouse.move(x, scanY)
    await page.waitForTimeout(5)
    if (await canvas.evaluate(el => getComputedStyle(el).cursor) === 'pointer') {
      const last = runs[runs.length - 1]
      if (last && x - last[last.length - 1] <= 5) last.push(x)
      else runs.push([x])
    }
  }
  expect(runs.length).toBeGreaterThanOrEqual(3)

  // 逐个取消其余行业，只保留第一个
  for (const run of runs.slice(1)) {
    await page.mouse.click(Math.round((run[0] + run[run.length - 1]) / 2), scanY)
    await page.waitForTimeout(250)
  }
  await page.mouse.move(10, 10)
  await page.waitForTimeout(900)
  const kept = await chart.screenshot({ path: path.join(evidence, '06-industry-legend-only-first.png') })

  // 超过 App 任务轮询周期（3s × 2）后，图例选择不得被重置回全选
  await page.waitForTimeout(6500)
  await page.mouse.move(10, 10)
  await page.waitForTimeout(300)
  expect(await chart.screenshot()).toEqual(kept)

  // 切换趋势窗口会重建图表 option，用户选择仍须保留
  const windowSelect = panel.locator('select[aria-label="行业配置趋势区间"]')
  if (await windowSelect.count()) {
    await windowSelect.selectOption('20')
    await page.waitForTimeout(1500)
    await page.mouse.move(10, 10)
    await page.waitForTimeout(300)
    expect(await chart.screenshot()).not.toEqual(kept)
    await windowSelect.selectOption('0')
    await page.waitForTimeout(1500)
    await page.mouse.move(10, 10)
    await page.waitForTimeout(300)
    expect(await chart.screenshot()).toEqual(kept)
  }
})

test('数据页表头支持键盘排序且空值始终置底', async ({ page }) => {
  test.skip(!hasData, missingData)
  test.skip(!fs.existsSync(path.resolve(here, '../dist/index.html')), '缺少 web/dist 构建产物')
  await page.setViewportSize({ width: 1440, height: 1000 })
  await page.goto('/#/data')
  await expect(page.locator('.eyebrow').filter({ hasText: 'DATA' })).toBeVisible({ timeout: 20000 })
  const group = page.locator('.dataset-group').filter({ hasText: '核心估值' }).first()
  const header = group.getByRole('columnheader', { name: '滞后天数' })
  await header.focus()
  await page.keyboard.press('Enter')
  await expect(header).toHaveAttribute('aria-sort', 'descending')
  const rows = group.locator('tbody tr')
  const count = await rows.count()
  expect(count).toBeGreaterThan(1)
  // 降序：有滞后天数的排前面，缺失值（—）保持最后。
  expect((await rows.nth(count - 1).innerText())).toContain('—')
  expect((await rows.nth(0).innerText())).not.toContain('—')
  await page.keyboard.press('Enter')
  await expect(header).toHaveAttribute('aria-sort', 'ascending')
  expect((await rows.nth(count - 1).innerText())).toContain('—')
  expect((await rows.nth(0).innerText())).not.toContain('—')
})
