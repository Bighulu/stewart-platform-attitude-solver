# -*- coding: utf-8 -*-
"""数值计算结果 → Word(.docx) 导出工具。

与 CSV 导出的区别：每个数据字段都附一行「计算公式 / 说明」，
公式直接取自 hints.py 的 HINTS（软件问号里的同一份来源），
保证导出的文档与软件界面说明一致，不重复维护第二套公式。

依赖：python-docx（缺失时调用方回退 CSV，不让导出功能整体失效）。
"""

from __future__ import annotations

import html
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor

try:
    from hints import HINTS
except Exception:                                    # pragma: no cover
    HINTS = {}


# ---------------------------------------------------------------- 公式文本化
_SUB = dict(zip("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ",
                "0123456789+-=()aeoxhklmnpst"))
_SUP = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ",
                "0123456789+-=()ni"))


def html_to_text(fragment: str) -> str:
    """把 hints.py 里的 HTML 公式片段转成 Word 可显示的纯文本。

    保留数学结构：sub→下标字符、sup→上标字符、<div class="eq">→独立行。
    <opt> 是软件问号里的高亮标记，这里去掉标签保留文字。
    """
    if not fragment:
        return ""
    s = fragment
    s = re.sub(r"<br\s*/?>", "  ", s, flags=re.I)
    s = re.sub(r"</(div|p)>", "\n", s, flags=re.I)
    s = re.sub(r"<div[^>]*>", "", s, flags=re.I)
    s = re.sub(r"<p[^>]*>", "", s, flags=re.I)
    s = re.sub(r"</?(?:opt|span|b|i|em|strong)[^>]*>", "", s, flags=re.I)
    # sub/sup 转成 Unicode 上下标，保留数学位置关系（如 Σᵢ₌₁⁶ 而非 Σi=16）
    to_sub = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
    to_sup = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
    def _sub(m):
        inner = m.group(1)
        # 数字/符号用 Unicode 下标；字母保留并用 _ 标记，避免生僻字形缺字
        return "".join(ch.translate(to_sub) if ch in "0123456789+-=()" else ch
                       for ch in inner)
    def _sup(m):
        inner = m.group(1)
        return "".join(ch.translate(to_sup) if ch in "0123456789+-=()ni" else ch
                       for ch in inner)
    s = re.sub(r"<sub[^>]*>(.*?)</sub>", _sub, s, flags=re.I | re.S)
    s = re.sub(r"<sup[^>]*>(.*?)</sup>", _sup, s, flags=re.I | re.S)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    # 把数学符号统一成可读 Unicode（Word 字体支持）
    s = (s.replace("&nbsp;", " ").replace("\u00a0", " ")
           .replace("‖", "|").replace("√", "√")
           .replace("Σ", "Σ").replace("≤", "<=").replace("≥", ">="))
    s = s.translate(_SUB).translate(_SUP)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in s.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def formula_for(key: str) -> tuple[str, str]:
    """返回 (公式文本, 一句话说明)；未找到时返回空串。"""
    h = HINTS.get(key)
    if h is None:
        return "", ""
    return html_to_text(h.formula), html_to_text(h.note or h.plain)


# ---------------------------------------------------------------- 文档骨架
def new_document(title: str, subtitle: str = "") -> Document:
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Microsoft YaHei"
    st.font.size = Pt(10)
    # 中文字体需单独设置 East Asia
    from docx.oxml.ns import qn
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    p = doc.add_heading(title, level=0)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if subtitle:
        q = doc.add_paragraph(subtitle)
        q.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in q.runs:
            r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
            r.font.size = Pt(9)
    return doc


def add_formula_table(doc: Document, rows: list[tuple[str, str, str]]) -> None:
    """添加「数据 / 数值 / 计算公式」三列表。

    rows: [(字段标题, 数值, 公式或空串), ...]
    公式为空的行不显示公式列内容，但保留结构便于阅读。
    """
    t = doc.add_table(rows=1, cols=3)
    t.style = "Light Grid Accent 1"
    hdr = t.rows[0].cells
    hdr[0].text, hdr[1].text, hdr[2].text = "数据项", "数值", "计算公式 / 说明"
    for row in rows:
        cells = t.add_row().cells
        cells[0].text = str(row[0])
        cells[1].text = str(row[1])
        cells[2].text = str(row[2]) if len(row) > 2 else ""
    for r in t.rows:
        for c in r.cells:
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9)
    return t


def add_formula_block(doc: Document, key: str, label: str = "") -> None:
    """把一个 hint 条目的公式单独成段写进文档（用于附录统一列出公式）。"""
    formula, note = formula_for(key)
    if not formula:
        return
    doc.add_heading(f"{label or key}", level=3)
    for line in formula.splitlines():
        p = doc.add_paragraph(line)
        p.paragraph_format.space_after = Pt(2)
        for r in p.runs:
            r.font.name = "Consolas"
            r.font.size = Pt(9)
    if note:
        q = doc.add_paragraph(note)
        for r in q.runs:
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
