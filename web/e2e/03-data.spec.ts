import { test, expect } from '@playwright/test'
import { hasData, missingData, panelByTitle } from './support'

test.describe('数据与维护页 DataSettings（r3 已知数据）', () => {
  test.beforeEach(async ({ page }) => {
    test.skip(!hasData, missingData)
    await page.setViewportSize({ width: 1440, height: 1000 })
  })

  test('门禁就绪状态、数据集搜索、类别/新鲜度筛选', async ({ page }) => {
    const pageErrors: string[] = []
    page.on('pageerror', error => pageErrors.push(error.message))

    await page.goto('/#/data')
    await expect(page.locator('.eyebrow').filter({ hasText: 'DATA / 数据与维护' })).toBeVisible({ timeout: 30000 })

    const gateCard = page.locator('.mini-card').filter({ hasText: '门禁状态' })
    await expect(gateCard).toContainText('分析门禁：可用')
    await expect(gateCard).toContainText('决策门禁：可用')
    await expect(gateCard).toContainText('阻断 0 · 警告 9')
    await expect(page.locator('.notice.warn').filter({ hasText: '决策门禁可用' })).toContainText('有 9 项警告')
    await expect(page.locator('.mini-card').filter({ hasText: 'Schema' })).toContainText('v9')

    const issuesPanel = panelByTitle(page, '需要关注的数据问题')
    await expect(issuesPanel.locator('tbody tr')).toHaveCount(9)
    await expect(issuesPanel).toContainText('cs_pe_level_jump')
    await expect(issuesPanel).toContainText('short_pe_history')

    const catalog = panelByTitle(page, '数据集目录与新鲜度')
    await expect(catalog).toContainText('共 39 个数据集：正常 28 / 注意 2 / 陈旧 0 / 缺失 9')
    const displayCount = page.getByText(/^显示 \d+ \/ 39 个$/)
    const rowByKey = (key: string) =>
      page.locator('.dataset-group tbody tr').filter({
        has: page.locator('.dataset-key', { hasText: new RegExp(`^${key}$`) }),
      })
    await expect(displayCount).toHaveText('显示 39 / 39 个')

    // 搜索：按数据集 key 精确命中 1 个，并验证新鲜度/滞后天数展示。
    const search = page.getByLabel('搜索数据集')
    await search.fill('sw_monthly')
    await expect(displayCount).toHaveText('显示 1 / 39 个')
    await expect(page.locator('.dataset-group tbody tr')).toHaveCount(1)
    const monthlyRow = rowByKey('sw_monthly')
    await expect(monthlyRow).toContainText('申万一级行业月度估值')
    await expect(monthlyRow).toContainText('2026-11-30')
    await expect(monthlyRow).toContainText('17 / 50')
    await expect(monthlyRow).toContainText('正常')
    await search.fill('不存在的关键字xyz')
    await expect(displayCount).toHaveText('显示 0 / 39 个')
    await expect(page.getByText('没有符合筛选条件的数据集')).toBeVisible()
    await search.fill('')

    // 类别筛选：核心估值共 9 个数据集。
    const categorySelect = page.getByLabel('筛选类别')
    await categorySelect.selectOption('核心估值')
    await expect(displayCount).toHaveText('显示 9 / 39 个')
    await expect(page.locator('.dataset-group')).toHaveCount(1)
    await expect(page.locator('.dataset-group h3')).toHaveText('核心估值')
    await expect(page.locator('.dataset-group tbody tr')).toHaveCount(9)
    await categorySelect.selectOption('all')
    await expect(displayCount).toHaveText('显示 39 / 39 个')

    // 新鲜度筛选：注意 2 个（中证指数历史/长历史），缺失 9 个。
    const freshness = page.getByRole('group', { name: '按状态筛选' })
    await freshness.getByRole('button', { name: '注意', exact: true }).click()
    await expect(displayCount).toHaveText('显示 2 / 39 个')
    await expect(rowByKey('cs_index')).toContainText('中证指数历史')
    await expect(rowByKey('cs_index')).toContainText('注意')
    await expect(rowByKey('cs_index')).toContainText('000688 PE 在 2026-12-14')
    await expect(rowByKey('cs_index_long')).toContainText('中证指数长历史')
    await expect(rowByKey('cs_index_long')).toContainText('注意')

    await freshness.getByRole('button', { name: '缺失', exact: true }).click()
    await expect(displayCount).toHaveText('显示 9 / 39 个')
    await expect(rowByKey('erp_history')).toContainText('ERP 历史（日频）')
    await expect(rowByKey('erp_history')).toContainText('0 行')
    await expect(rowByKey('erp_history')).toContainText('缺失')
    await expect(rowByKey('fund_positions')).toContainText('主动权益基金股票仓位')
    await expect(page.locator('.dataset-group h3').filter({ hasText: '基金持仓研究' })).toBeVisible()

    await freshness.getByRole('button', { name: '全部', exact: true }).click()
    await expect(displayCount).toHaveText('显示 39 / 39 个')
    expect(pageErrors).toEqual([])
  })
})
