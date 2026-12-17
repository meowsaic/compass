import { expect, test } from '@playwright/test'

test.describe('个人投资罗盘 v7 五页面', () => {
  test('侧边导航与五个主页面可加载', async ({ page }) => {
    await page.goto('/')
    await expect(page.getByRole('heading', { name: '核心决策' })).toBeVisible({ timeout: 30_000 })
    const nav = page.locator('.sidebar .nav-item')
    await expect(nav).toHaveCount(5)
    for (const label of ['决策', '研究', '持仓', '回测', '数据']) {
      await expect(nav.filter({ hasText: label })).toBeVisible()
    }
  })

  test('决策页展示目标仓位、四信号与风险预算', async ({ page }) => {
    await page.goto('/#/decision')
    await expect(page.getByText('CORE EQUITY TARGET')).toBeVisible({ timeout: 30_000 })
    await expect(page.getByText('四信号读数')).toBeVisible()
    await expect(page.getByRole('heading', { name: '四信号历史趋势' })).toBeVisible({ timeout: 30_000 })
    await expect(page.getByText('核心资产配置')).toBeVisible()
    await expect(page.getByText('核心层建议单')).toBeVisible()
    await expect(page.getByRole('heading', { name: '信号原始读数明细' })).toBeVisible()
  })

  test('研究页三类视图可切换且声明建议层边界', async ({ page }) => {
    await page.goto('/#/research')
    await expect(page.getByText('建议层只给研究建议').first()).toBeVisible({ timeout: 30_000 })
    await page.getByRole('button', { name: /资金面/ }).click()
    await expect(page.getByRole('heading', { name: '宽基 ETF 份额与金额趋势' })).toBeVisible({ timeout: 30_000 })
    await expect(page.getByRole('button', { name: '按宽基' })).toBeVisible()
    await expect(page.getByRole('button', { name: '全部合计' })).toBeVisible()
    await expect(page.getByText('宽基 ETF 份额流（国家队专题池）')).toBeVisible({ timeout: 30_000 })
    await page.getByRole('button', { name: /主动基金行业配置/ }).click()
    await expect(page.getByText('机构配置最高行业 Top 14')).toBeVisible({ timeout: 30_000 })
    await expect(page.getByRole('heading', { name: '各行业配置趋势' })).toBeVisible({ timeout: 30_000 })
    await expect(page.getByRole('heading', { name: '拥挤度与超配概览' })).toBeVisible()
    await expect(page.getByText('拥挤度 = 配置占比（A 股口径归一）÷ 中证全指行业市值权重')).toBeVisible()
  })

  test('持仓页展示账本与录入表单', async ({ page }) => {
    await page.goto('/#/holdings')
    await expect(page.getByRole('heading', { name: '实盘持仓' })).toBeVisible({ timeout: 30_000 })
    await expect(page.getByRole('heading', { name: '录入交易' })).toBeVisible()
    await expect(page.getByRole('heading', { name: '外部资金流记录' })).toBeVisible()
  })

  test('回测页展示生门与图表或空态入口', async ({ page }) => {
    await page.goto('/#/backtest')
    await expect(page.getByRole('heading', { name: '核心回测' })).toBeVisible({ timeout: 30_000 })
    const gate = page.getByText('GATE CHECK · 回撤硬线 25%')
    const empty = page.getByText('尚无核心回测结果')
    await expect(gate.or(empty)).toBeVisible({ timeout: 30_000 })
  })

  test('数据页展示门禁与数据集目录', async ({ page }) => {
    await page.goto('/#/data')
    await expect(page.getByRole('heading', { name: '数据质量' })).toBeVisible({ timeout: 30_000 })
    await expect(page.getByText('决策门禁', { exact: false }).first()).toBeVisible()
    await expect(page.getByRole('heading', { name: '数据集目录' })).toBeVisible({ timeout: 30_000 })
  })
})
