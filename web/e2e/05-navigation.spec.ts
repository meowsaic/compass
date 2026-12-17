import { test, expect } from '@playwright/test'
import { hasData, missingData } from './support'

test.describe('导航烟测（r3 已知数据）', () => {
  test('全部九个页面可切换、当前项高亮且无错误盒子', async ({ page }) => {
    test.skip(!hasData, missingData)
    const pageErrors: string[] = []
    page.on('pageerror', error => pageErrors.push(error.message))
    await page.setViewportSize({ width: 1440, height: 1000 })

    await page.goto('/')
    await expect(page.locator('.eyebrow').filter({ hasText: 'DECISION DESK' })).toBeVisible({ timeout: 45000 })

    const nav = page.getByRole('navigation', { name: '主导航' })
    await expect(nav.getByRole('button')).toHaveCount(9)
    const pages = [
      ['总览', 'DECISION DESK', 'DECISION DESK / 决策台'],
      ['决策', 'DECISION / 决策建议', 'DECISION / 决策建议'],
      ['建议', 'ADVISORY / 研究建议', 'ADVISORY / 研究建议'],
      ['配置', 'ALLOCATION', 'ALLOCATION / 配置'],
      ['持仓', 'PORTFOLIO', 'PORTFOLIO / 实盘'],
      ['行业', 'RESEARCH', 'RESEARCH / 行业与指数'],
      ['资金面', 'LIQUIDITY', 'LIQUIDITY / 资金面'],
      ['回测', 'BACKTEST', 'BACKTEST'],
      ['数据', 'DATA / 数据与维护', 'DATA / 数据与维护'],
    ] as const

    for (const [label, eyebrow, eyebrowText] of pages) {
      const button = nav.getByRole('button', { name: new RegExp(`^${label}`) })
      await button.click()
      await expect(button).toHaveAttribute('aria-current', 'page')
      const header = page.locator('.page-header .eyebrow')
      await expect(header).toBeVisible({ timeout: 45000 })
      await expect(header).toContainText(eyebrowText)
      await expect(header).toContainText(eyebrow)
      await expect(page.locator('.breadcrumb')).toContainText(`/ ${label}`)
      await expect(page.locator('.error-box')).toHaveCount(0)
    }

    await expect(page.getByText('本地服务正常')).toBeVisible()
    expect(pageErrors).toEqual([])
  })
})
