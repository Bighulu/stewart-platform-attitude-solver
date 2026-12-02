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


# ---------------------------------------------------------------- 符号数字化
def status_code(text: str) -> str:
    """把界面状态符号转成阿拉伯数字等级（不加颜色）。

    0 = 正常/通过，1 = 警告（超速/超限/未收敛），2 = 错误/失败。
    """
    s = str(text or "")
    if any(t in s for t in ("✗", "失败", "错误", "FAILED")):
        return "2"
    if any(t in s for t in ("⚠", "警告", "超速", "超限", "未收敛", "未连接")):
        return "1"
    if any(t in s for t in ("✓", "正常", "通过", "收敛", "已连接")):
        return "0"
    return ""      # 纯数值/无状态含义的字符保持原样


def concretize(formula: str, index: int, mapping: dict[str, str] | None = None) -> str:
    """把公式里的循环下标按具体序号改成阿拉伯数字。

    例如第 3 缸：Lᵢ → L3、bᵢ → b3、pᵢ → p3、xᵢ → x3、qₖ → q3。
    只替换「明确的循环变量下标」；数学常量下标（如 R_z、R_31、q0）
    和约定符号保持不变，避免改变公式含义。mapping 可追加自定义替换。
    """
    s = formula
    n = max(1, int(index))
    # html_to_text 输出的下标字母是紧跟形式（Li/pi/bi），用正则按词边界精确替换。
    # 只动明确的循环变量；Rz/R31/q01 等常量下标不动。
    variables = ["L", "l", "b", "p", "x", "y", "z", "u", "r", "q", "v", "a", "θ", "d"]
    def repl(m):
        return f"{m.group(1)}{n}"
    pattern = r"(?<![A-Za-z0-9])([" + "".join(variables) + r"])([ijk])?(?![A-Za-z])"
    # 两轮：先替换带下标的（Li→L3），用占位符保护，再处理其他
    for var in variables:
        s = re.sub(rf"(?<![A-Za-z0-9])({re.escape(var)})([ijk])(?![A-Za-z0-9])",
                   lambda m, v=var: f"{v}{n}", s)
    # 复合下标 xbi / ybi / zbi → xb3 等
    for axis in ("x", "y", "z"):
        s = re.sub(rf"(?<![A-Za-z0-9])({axis})bi(?![A-Za-z0-9])", rf"\1b{n}", s)
    if mapping:
        for old, new in mapping.items():
            s = s.replace(old, new)
    return s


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


def dump_dict_docx(path: str, title: str, sections: dict,
                   subtitle: str = "") -> None:
    """把 {分类: {字段: 值}} 结构写成 Word 报告（用于计算档案/全部数据）。

    包含公式节时单独成章；状态符号自动转数字等级；值里的字母下标按字段序号数字化。
    """
    doc = new_document(title, subtitle)
    for section, kv in sections.items():
        if not isinstance(kv, dict):
            continue
        if section in ("公式", "转换公式", "formulas"):
            doc.add_heading(section, level=1)
            for k, v in kv.items():
                doc.add_heading(str(k), level=3)
                doc.add_paragraph(str(v))
            continue
        doc.add_heading(str(section), level=1)
        rows = []
        for i, (k, v) in enumerate(kv.items(), 1):
            txt = status_code(v) or str(v)
            rows.append((f"{i} {k}", txt, ""))
        add_formula_table(doc, rows)
    doc.save(path)
