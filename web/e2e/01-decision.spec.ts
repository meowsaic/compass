import { test, expect } from '@playwright/test'
import { definitionField, hasData, metricByLabel, missingData, panelByTitle } from './support'

test.describe('决策页 Decision（r3 已知数据）', () => {
  test.beforeEach(async ({ page }) => {
    test.skip(!hasData, missingData)
    await page.setViewportSize({ width: 1440, height: 1000 })
  })

  test('默认快照、首次建仓/无账户提示与质量门禁展示', async ({ page }) => {
    const pageErrors: string[] = []
    page.on('pageerror', error => pageErrors.push(error.message))

    await page.goto('/#/decision')
    await expect(page.locator('.eyebrow').filter({ hasText: 'DECISION / 决策建议' })).toBeVisible({ timeout: 30000 })

    // 默认快照：r3 数据截至 2026-12-16，风险分 0.431、权益目标 34.5%。
    await expect(metricByLabel(page, '权益目标 / 执行目标')).toContainText('34.5%')
    await expect(metricByLabel(page, '风险分')).toContainText('0.431')
    await expect(metricByLabel(page, '护栏状态').locator('.metric-value')).toHaveText('不可用')
    await expect(metricByLabel(page, '护栏状态')).toContainText('guardrail unavailable')
    await expect(metricByLabel(page, '组合回撤').locator('.metric-value')).toHaveText('不可用')
    await expect(metricByLabel(page, '现金基准')).toContainText('0.00')

    const summaryPanel = page.locator('.panel').filter({ hasText: '数据质量摘要' }).first()
    await expect(definitionField(summaryPanel, '快照日期')).toContainText('2026-12-16')
    await expect(definitionField(summaryPanel, '数据质量摘要')).toContainText('分析门禁 可用 · 决策门禁 可用 · 阻断 0 / 警告 0')
    await expect(definitionField(summaryPanel, '估值完整性')).toContainText('完整')

    const signalsPanel = panelByTitle(page, '四信号明细')
    const signalRows = signalsPanel.locator('table').first().locator('tbody tr')
    await expect(signalRows).toHaveCount(4)
    await expect(signalRows.filter({ hasText: '赔率（odds）' })).toContainText('可用')
    await expect(signalRows.filter({ hasText: 'ERP（erp）' })).toContainText('可用')
    await expect(signalRows.filter({ hasText: '趋势（trend）' })).toContainText('可用')
    await expect(signalRows.filter({ hasText: '风险状态（risk_state）' })).toContainText('可用')
    await expect(signalsPanel).toContainText('赔率可用 6 / 6 项；缺失项：无。')

    const corePanel = panelByTitle(page, '核心配置')
    await expect(corePanel).toContainText('沪深300ETF华泰柏瑞')
    await expect(corePanel).toContainText('510300')
    await expect(corePanel).toContainText('防御现金/债券')

    // 默认无账户、0 订单：展示无账户原因，且没有跳过的订单表。
    const orderPanel = panelByTitle(page, '调仓建议单')
    await expect(orderPanel).toContainText('0 笔订单')
    await expect(orderPanel).toContainText('再平衡窗口内：否')
    const emptyNotice = orderPanel.locator('.notice.warn')
    await expect(emptyNotice).toContainText('当前没有调仓单（0 笔）')
    await expect(emptyNotice).toContainText('不在再平衡窗口（最近锚点 2026-12-31，窗口 2026-12-21 ~ 2027-01-10，窗口外仅允许风险递减卖出）')
    await expect(emptyNotice).toContainText('护栏动作 restrict_new_buys：guardrail unavailable')
    await expect(emptyNotice).toContainText('当前账户无持仓且无现金（总资产为 0），无需生成调仓单')
    await expect(orderPanel.getByText('跳过的订单')).toHaveCount(0)

    const guardPanel = panelByTitle(page, '护栏与首次建仓')
    await expect(definitionField(guardPanel, '允许新增买入 / 已应用')).toContainText('否 / 否')
    await expect(definitionField(guardPanel, '首次建仓规则')).toHaveText('否')
    await expect(definitionField(guardPanel, '首次建仓上限（cap）')).toHaveText('未触发（策略上限 40%）')
    await expect(definitionField(guardPanel, '已生成买单（executed）')).toHaveText('否')
    await expect(definitionField(guardPanel, '首次建仓说明')).toHaveText('—')
    await expect(definitionField(guardPanel, '跳过原因')).toHaveText('—')
    await expect(guardPanel).toContainText('当前权益仓位由账户交易与现金推导（不可推导）')

    const qualityPanel = panelByTitle(page, '数据质量与配置冲突')
    await expect(definitionField(qualityPanel, '分析门禁 analysis_ready')).toContainText('可用')
    await expect(definitionField(qualityPanel, '决策门禁 decision_ready')).toContainText('可用')
    await expect(definitionField(qualityPanel, '阻断 / 警告数量')).toContainText('0 / 0（总问题 9）')
    await expect(definitionField(qualityPanel, '配置冲突')).toContainText('blocker 0 项 / warning 8 项')
    await qualityPanel.locator('summary').filter({ hasText: '展开阻断原因 blockers（0）' }).click()
    await expect(qualityPanel.getByText('无阻断项。')).toBeVisible()
    await qualityPanel.locator('summary').filter({ hasText: '展开警告 warnings（0）' }).click()
    await expect(qualityPanel.getByText('无警告项。')).toBeVisible()
    await qualityPanel.locator('summary').filter({ hasText: '配置冲突 blocker（0）' }).click()
    await expect(qualityPanel.getByText('无 blocker 级配置冲突。')).toBeVisible()
    await qualityPanel.locator('summary').filter({ hasText: '配置冲突 warning（8）' }).click()
    await expect(qualityPanel.locator('details').filter({ hasText: '配置冲突 warning（8）' }).locator('.advice-item')).toHaveCount(8)

    const reasonsPanel = panelByTitle(page, '决策依据与说明')
    await expect(reasonsPanel).toContainText('共 16 条可追溯原因')
    await expect(reasonsPanel.locator('.advice-item')).toHaveCount(16)

    // 无账户提示：持仓页显式提示尚未建账。
    await page.getByRole('navigation', { name: '主导航' }).getByRole('button', { name: /^持仓/ }).click()
    await expect(page.locator('.eyebrow').filter({ hasText: 'PORTFOLIO' })).toBeVisible({ timeout: 15000 })
    await expect(page.getByText('尚未建账。设置现金（可为 0）或录入第一笔交易后开始计算。')).toBeVisible()
    await expect(metricByLabel(page, '权益仓位')).toContainText('待建账')
    expect(pageErrors).toEqual([])
  })

  test('历史 as_of 切换后按该日重算，并可恢复最新', async ({ page }) => {
    await page.goto('/#/decision')
    await expect(page.locator('.eyebrow').filter({ hasText: 'DECISION / 决策建议' })).toBeVisible({ timeout: 30000 })

    await page.getByLabel('决策日期 as_of').fill('2026-09-30')
    const historicalResponse = page.waitForResponse(
      response => response.url().includes('/api/decision?as_of=2026-09-30') && response.request().method() === 'GET',
    )
    await page.getByRole('button', { name: '应用日期' }).click()
    await historicalResponse

    const summaryPanel = page.locator('.panel').filter({ hasText: '数据质量摘要' }).first()
    await expect(definitionField(summaryPanel, '快照日期')).toContainText('2026-09-30')
    // r3 在该历史日期的已知结果：风险分 0.368、权益目标 29.4%。
    await expect(metricByLabel(page, '风险分')).toContainText('0.368')
    await expect(metricByLabel(page, '权益目标 / 执行目标')).toContainText('29.4%')
    await expect(page.getByRole('button', { name: '恢复最新' })).toBeVisible()

    const latestResponse = page.waitForResponse(
      response => /\/api\/decision(\?|$)/.test(response.url()) && !response.url().includes('as_of') && response.request().method() === 'GET',
    )
    await page.getByRole('button', { name: '恢复最新' }).click()
    await latestResponse

    await expect(definitionField(summaryPanel, '快照日期')).toContainText('2026-12-16')
    await expect(metricByLabel(page, '风险分')).toContainText('0.431')
    await expect(page.getByRole('button', { name: '恢复最新' })).toHaveCount(0)
  })
})
