import { test, expect } from '@playwright/test'
import { definitionField, hasData, metricByLabel, missingData, panelByTitle } from './support'

test.describe('资金面页 Flows（r3 已知数据）', () => {
  test.beforeEach(async ({ page }) => {
    test.skip(!hasData, missingData)
    await page.setViewportSize({ width: 1440, height: 1000 })
  })

  test('两融、宽基 ETF、国家队确认持仓与份额流代理关键区块', async ({ page }) => {
    const pageErrors: string[] = []
    page.on('pageerror', error => pageErrors.push(error.message))

    await page.goto('/#/flows')
    await expect(page.locator('.eyebrow').filter({ hasText: 'LIQUIDITY / 资金面' })).toBeVisible({ timeout: 45000 })

    await expect(metricByLabel(page, '两融余额')).toContainText('22,311')
    await expect(metricByLabel(page, '维持担保比例')).toContainText('254.1')
    await expect(metricByLabel(page, '宽基 ETF 份额')).toContainText('7,456')
    await expect(metricByLabel(page, '已识别国家队持仓')).toContainText('13,057')

    // 两融：概览与历史趋势。
    const marginPanel = panelByTitle(page, '两融杠杆概览：余额变化、同比与维持担保比例')
    await expect(marginPanel).toContainText('数据截止 2026-12-15')
    await expect(marginPanel).toContainText('22,013 / 298 亿元')
    await expect(marginPanel).toContainText('254.1%')

    const marginTrendPanel = panelByTitle(page, '两融历史趋势')
    await expect(marginTrendPanel).toContainText('2023-12-15 → 2026-12-15')
    await expect(marginTrendPanel.getByRole('img', { name: '两融余额历史趋势' })).toBeVisible()
    await expect(marginTrendPanel.locator('.range-summary')).toContainText('最新 22,311 亿元')
    await marginTrendPanel.getByRole('button', { name: '显示数值表' }).click()
    const marginTable = marginTrendPanel.locator('table')
    await expect(marginTable.locator('thead')).toContainText('期末日期')
    await expect(marginTable.locator('thead')).toContainText('两融余额 (亿元)')
    await expect(marginTable.locator('tbody tr').first()).toContainText('2026-12-15')
    await expect(marginTable.locator('tbody tr').first()).toContainText('22,311')

    // ETF：按宽基拆分与全市场聚合。
    const etfPanel = panelByTitle(page, '宽基 ETF 份额与净申赎')
    await expect(etfPanel).toContainText('当前粒度：日')
    await expect(etfPanel).toContainText('按配置池跟踪标的归并为 8 个宽基')
    await expect(etfPanel.getByRole('img', { name: '各宽基 ETF 份额与市值趋势' })).toBeVisible()
    const starRow = etfPanel.locator('tbody tr').filter({ hasText: '科创50' })
    await expect(starRow).toHaveCount(1)
    await expect(starRow).toContainText('1,963.9')
    await expect(starRow).toContainText('2,689')
    await expect(starRow).toContainText('2023-01-03')
    await expect(etfPanel.locator('tbody tr').filter({ hasText: '中证A500' })).toContainText('2024-10-14')
    await etfPanel.getByRole('button', { name: '全部合计', exact: true }).click()
    await expect(etfPanel.getByRole('img', { name: '宽基 ETF 份额和净申购趋势' })).toBeVisible()
    await etfPanel.getByRole('button', { name: '按宽基', exact: true }).click()
    await expect(etfPanel.locator('tbody tr').filter({ hasText: '科创50' })).toBeVisible()

    const aggregatePanel = panelByTitle(page, '宽基指数全市场聚合')
    const aggregateRow = aggregatePanel.locator('tbody tr').filter({ hasText: '科创50' })
    await expect(aggregateRow).toHaveCount(1)
    await expect(aggregateRow).toContainText('18')
    await expect(aggregateRow).toContainText('2,112.2')
    await expect(aggregateRow).toContainText('93.0%')

    const etfDetailPanel = panelByTitle(page, 'ETF 明细')
    await expect(etfDetailPanel.locator('tbody tr')).toHaveCount(58)
    const hs300Row = etfDetailPanel.locator('tbody tr').filter({ hasText: '510300' })
    await expect(hs300Row).toContainText('沪深300ETF华泰柏瑞')
    await expect(hs300Row).toContainText('599.32')
    await expect(hs300Row).toContainText('4.071')
    await expect(hs300Row).toContainText('2,439.8')
    await expect(hs300Row).toContainText('完整')

    // 国家队：定期报告确认持仓（是真持仓，非实时）。
    const confirmedPanel = panelByTitle(page, '确认持仓 · 国家队 ETF（定期报告口径）')
    await expect(confirmedPanel).toContainText('报告期 2026-06-30 · 可用日 2026-08-31 · 覆盖 26 只')
    await expect(confirmedPanel).toContainText('is_confirmed_holding = true')
    await expect(confirmedPanel).toContainText('确认持仓包含多个报告期')
    await expect(confirmedPanel).toContainText('2026-06-30: 21 只')
    await expect(definitionField(confirmedPanel, '口径 basis')).toHaveText('report_period')
    await expect(definitionField(confirmedPanel, '最新报告期（数据截止）')).toHaveText('2026-06-30')
    await expect(definitionField(confirmedPanel, '数据可用日')).toHaveText('2026-08-31')
    await expect(definitionField(confirmedPanel, '覆盖数量')).toContainText('26 只 · 含多报告期（最早 2020-12-31）')
    await expect(definitionField(confirmedPanel, '识别持仓份额')).toContainText('3,696.03 亿份')
    await expect(definitionField(confirmedPanel, '估算市值（报告期份额 × 最新价）')).toContainText('13,056.9 亿元')
    await expect(definitionField(confirmedPanel, '已计价 / 缺价')).toContainText('26 / 0 只')

    // 国家队：份额流只是代理，不能当作确认持仓。
    const proxyPanel = panelByTitle(page, '份额流代理 · ETF 份额（日频口径）')
    await expect(proxyPanel).toContainText('作用域 broad · 数据截止 2026-12-15 · 覆盖 44 / 44 只')
    await expect(proxyPanel).toContainText('is_confirmed_holding = false')
    await expect(definitionField(proxyPanel, '口径 basis')).toHaveText('daily_share_flow_proxy')
    await expect(definitionField(proxyPanel, '代理作用域')).toContainText('broad（宽基 ETF（配置池 kind=broad））')
    await expect(definitionField(proxyPanel, '数据截止日')).toHaveText('2026-12-15')
    await expect(definitionField(proxyPanel, '覆盖数量')).toContainText('44 / 44 只（作用域 broad；配置池总计 58 只）')
    await expect(definitionField(proxyPanel, '近 20 日净流入（代理）')).toContainText('+3158.9 亿元 · 覆盖 44/44')
    const monthlyFlow = proxyPanel.locator('details').filter({ hasText: '月度净流入（展示最近 6 期）' })
    await expect(monthlyFlow.locator('tbody tr')).toHaveCount(6)
    await expect(monthlyFlow.locator('tbody tr').first()).toContainText('2026-12')
    await expect(monthlyFlow.locator('tbody tr').first()).toContainText('+702.6')

    const holdersPanel = panelByTitle(page, '已识别持有人记录')
    await expect(holdersPanel.locator('tbody tr')).toHaveCount(26)
    const firstHolder = holdersPanel.locator('tbody tr').filter({ hasText: '510300' }).filter({ hasText: '2026-06-30' }).first()
    await expect(firstHolder).toContainText('735.13')
    await expect(firstHolder).toContainText('2,992.7')

    expect(pageErrors).toEqual([])
  })
})
