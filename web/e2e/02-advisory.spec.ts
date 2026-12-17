import { test, expect } from '@playwright/test'
import { definitionField, hasData, metricByLabel, missingData, panelByTitle } from './support'

test.describe('研究建议页 Advisory（r3 已知数据）', () => {
  test.beforeEach(async ({ page }) => {
    test.skip(!hasData, missingData)
    await page.setViewportSize({ width: 1440, height: 1000 })
  })

  test('10 个暴露、作用域边界、无交易按钮与数据不足项', async ({ page }) => {
    const pageErrors: string[] = []
    page.on('pageerror', error => pageErrors.push(error.message))

    await page.goto('/#/advisory')
    await expect(page.locator('.eyebrow').filter({ hasText: 'ADVISORY / 研究建议' })).toBeVisible({ timeout: 30000 })

    await expect(page.getByRole('note')).toContainText('只给研究建议，不占核心权重、不进核心回测、不生成订单')

    const scopePanel = page.locator('.panel').filter({ hasText: '范围声明' }).first()
    await expect(definitionField(scopePanel, '范围声明')).toHaveText(
      'produces_orders=false · affects_core_weight=false · enters_core_backtest=false',
    )

    await expect(metricByLabel(page, '白名单标的').locator('.metric-value')).toHaveText('10')
    await expect(metricByLabel(page, '关注').locator('.metric-value')).toHaveText('2')
    await expect(metricByLabel(page, '观察').locator('.metric-value')).toHaveText('5')
    await expect(metricByLabel(page, '暂不关注').locator('.metric-value')).toHaveText('1')
    await expect(metricByLabel(page, '数据不足').locator('.metric-value')).toHaveText('2')

    const listPanel = panelByTitle(page, '建议列表')
    const rows = listPanel.locator('tbody tr')
    await expect(rows).toHaveCount(10)
    await expect(rows.filter({ hasText: '半导体' })).toContainText('512480')
    await expect(rows.filter({ hasText: '银行' })).toContainText('512800')
    await expect(rows.filter({ hasText: '人工智能（观察名单）' })).toContainText('数据不足')
    await expect(rows.filter({ hasText: '机器人（观察名单）' })).toContainText('数据不足')

    // 无任何交易/下单按钮，只有筛选、日期与展开收起。
    const tradeActionPattern = /买入|卖出|下单|确认交易|执行交易|提交订单/
    const buttonTexts = await page.getByRole('button').allTextContents()
    expect(buttonTexts.filter(text => tradeActionPattern.test(text))).toEqual([])
    await expect(page.getByRole('button', { name: tradeActionPattern })).toHaveCount(0)

    const warnings = page.locator('.notice.warn').filter({ hasText: '数据提示（7）' })
    await expect(warnings).toContainText('人工智能（观察名单） 覆盖不完整（coverage=0.15')
    await expect(warnings).toContainText('机器人（观察名单） 无合格主选 ETF')

    const groupSwitch = page.getByRole('group', { name: '分组筛选' })
    await groupSwitch.getByRole('button', { name: '主题（3）', exact: true }).click()
    await expect(rows).toHaveCount(3)
    await rows.filter({ hasText: '机器人（观察名单）' }).click()

    const detail = panelByTitle(page, '组件明细 · 机器人（观察名单）')
    await expect(detail).toBeVisible()
    const componentTable = detail.locator('table').first()
    await expect(componentTable.locator('tbody tr')).toHaveCount(4)
    await expect(componentTable).toContainText('估值缺失：无基准的主题只进观察名单，不强行映射')
    await expect(detail).toContainText('无合格主选 ETF。')
    await expect(detail).toContainText('valuation_missing、trend_missing、relative_strength_missing、flow_missing、vehicle_missing')

    expect(pageErrors).toEqual([])
  })
})
