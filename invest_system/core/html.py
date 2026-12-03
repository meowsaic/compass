# -*- coding: utf-8 -*-
"""HTML / Markdown 表格工具：唯一实现。"""
from __future__ import annotations


def table(headers: list[str], rows: list[list[str]], highlight: int | None = None) -> str:
    out = ["<table><thead><tr>"]
    out += [f"<th>{h}</th>" for h in headers]
    out += ["</tr></thead><tbody>"]
    for i, row in enumerate(rows):
        cls = ' class="hl"' if highlight is not None and i == highlight else ""
        out.append(f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    a = align or ["---"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(a) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)
