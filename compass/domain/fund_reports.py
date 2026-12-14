"""公募基金定期报告的披露节奏：报告期（数据所属）与可用日（数据可知）是两件事。

基金按《公开募集证券投资基金信息披露管理办法》披露：年报在会计年度结束后 90 日内、
半年报在上半年结束后 60 日内、季报在季度结束后 15 个工作日内。报告期与可用日
相差 1-5 个月，因此“最新一期持仓”既不能当成当日持仓，也不能在披露截止前当成
完整样本：披露初期只有少数基金上报，且早披露的基金在规模与风格上并不随机，
提前纳入会系统性偏移行业结论（前视偏差）。

15 个工作日无法用日历精确表达（国庆、春节会移动），这里按“次月下旬”给出保守上界：
宁可比实际披露晚几天，也不能提前——提前就是用当时还不存在的信息做判断。
"""
from __future__ import annotations

from datetime import date, timedelta

# 季报：季度结束后 15 个工作日。一季度无长假，按 4 月下旬；三季度遇到国庆，
# 15 个工作日会推到 10 月下旬（实测多在 10 月 26-28 日），因此多留 3 天。
Q1_DEADLINE_DAY = 25
Q3_DEADLINE_DAY = 28
# 非常规报告期（基金转型/合并后的一次性披露）不适用固定规则，按最长的年报时限兜底。
FALLBACK_LAG_DAYS = 120


def disclosure_deadline(period: date) -> date:
    """报告期 -> 法定披露截止日（保守上界，视为“数据完整可用日”）。"""
    if (period.month, period.day) == (12, 31):
        return date(period.year + 1, 3, 31)
    if (period.month, period.day) == (6, 30):
        # 法定为结束后 60 日（8 月 29 日前后），取月末更保守。
        return date(period.year, 8, 31)
    if (period.month, period.day) == (3, 31):
        return date(period.year, 4, Q1_DEADLINE_DAY)
    if (period.month, period.day) == (9, 30):
        return date(period.year, 10, Q3_DEADLINE_DAY)
    return period + timedelta(days=FALLBACK_LAG_DAYS)


def is_disclosed(period: date, as_of: date) -> bool:
    """period 这一期的数据在 as_of 当日是否已到法定披露截止日。"""
    return disclosure_deadline(period) <= as_of
