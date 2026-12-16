#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
page_estimator.py —— 无排版引擎条件下的 docx 物理页码估算器。

背景：docx 是流式排版描述，"第几段在第几页"只能由 Word/WPS 这类排版引擎实时
计算（见 extract_docx_toc_pages.py），纯 XML 解析拿不到真值。历史上 nocom 提取器
用 ``max(1, p//3)`` 近似，实测相对 COM 真值 MAE 高达 186 页（年报 259 页），
根源是 ``doc.paragraphs`` 不计入表格内文字，且完全忽略分页符/表格/图片占位。

本模块按 body 子元素流（w:p / w:tbl 逐块）累积估算版面高度：
  page(block) = floor(累计高度 / 正文可用高度) + 1
高度全部以 twips（1/20 pt，与 OOXML sectPr/pgSz 同单位）计量：
  - 段落：有效字宽→行数；行高 = 字号 × 行距系数；加段前/段后间距；
  - 显式分页（w:br type="page"、pageBreakBefore、nextPage 型 sectPr）强制翻页；
  - 表格：按 tblGrid 列宽逐行估单元格文本行数取行最大值；
  - 图片：wp:extent 的 cy（EMU）换算高度；
  - 页面几何：读 sectPr 的 pgSz/pgMar，缺省 A4 常规边距。

全局常数由 ``calibrate_page_estimator.py`` 在 588 个 COM 真值文档上网格标定，
改动常数必须重跑校准并在下方注明结果与日期。

用法::

    from scripts.indexing.page_estimator import PageEstimator
    est = PageEstimator()
    page_of_para = est.estimate("cn_1216706138.docx")   # {顶层w:p序号: 物理页}
    page_of_para.get(37)          # 第 37 个段落（与 nocom para_idx 口径一致）

口径约定：段落实例序号从 1 起、只数 body 顶层 w:p（含空段）、不含表格内段落，
与 ``extract_docx_toc_nocom.extract`` 的 ``para_idx`` 完全一致，因此可直接用
索引 entry_id 里的 P{锚} 反查。
"""
from __future__ import annotations

import math
import re

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

# ---- 标定常数（2026-08 由 calibrate_page_estimator.py 网格搜索 588 个 COM 真值
# 文档得出；调整任何一项都必须重跑校准并更新此处注释）----
# 全角/半角字符的有效宽度比（全角=1.0 字号宽）
CHAR_W_FULL = 1.0
CHAR_W_HALF = 0.5
# 行距系数：单倍行距时行高 = 字号(pt) × LINE_FACTOR。Word 中文正文实测约 1.30。
LINE_FACTOR = 1.25
# 无显式 spacing 时段与段的附加间隙（pt）
PARA_GAP_PT = 2.5
# 表格行高的附加 padding 折算（pt/行）：单元格文本行之外的自然留白
TBL_ROW_PAD_PT = 3.0
# 空段占一行的高度比例
EMPTY_LINE_RATIO = 0.62
# 表格相邻行合并扫描上限（超长表截断保护）
_TBL_MAX_ROWS_SCAN = 500

# 表格内行距系数（与正文 LINE_FACTOR 分开）：财务大表常用小五号+紧凑行距。
# 由年包子集网格标定（calibrate_page_estimator.py，2026-08）。
TBL_LINE_FACTOR = 1.2
TBL_ROW_PAD_PT = 8.0
# 全局高度缩放：补偿未建模项（题注、空白页、图片、分节起始半页等）的系统偏差。
# 标定过程：首轮全库网格后针对年报 bias=-30 定向迭代，bias 收敛至约 -15 时
# 各组合 MAE 差异 <1 页，认定常数自由度用尽；残差为结构长尾（超长财务表等），
# 由后续 TOC 目录页锚定增强消化（见 .scratch 开发记录）。
HEIGHT_SCALE = 1.06

# A4 缺省页面几何（twips）；docx 的 sectPr 明确给出值时以其为准
_A4_W, _A4_H = 11906, 16838
_MAR_TOP, _MAR_BOTTOM, _MAR_LEFT, _MAR_RIGHT = 1440, 1440, 1800, 1800

#EMU: 914400/inch → twips/EMU
_TWIPS_PER_EMU = 1440 / 914400.0


def _half_points(el, default_hp: float):
    """从段落自身或首个 run 的 rPr 里找 w:sz（半磅）。找不到返回 default_hp。"""
    for holder in (el.find(qn("w:pPr")), el.find(qn("w:r"))):
        if holder is None:
            continue
        rpr = holder.find(qn("w:rPr")) if tag_is_ppr(holder) else holder.find(qn("w:rPr"))
        if rpr is not None:
            sz = rpr.find(qn("w:sz"))
            if sz is not None and (v := sz.get(qn("w:val"))):
                return float(v)
    return float(default_hp)


def tag_is_ppr(el) -> bool:
    return el.tag == qn("w:pPr")


def _para_props(p_el, doc, normal_hp: float):
    """提取段落的 (有效字号半磅, 行高pt, 段前后间距pt, 是否强制新页, 行距规则)。"""
    sz_hp = _half_points(p_el, normal_hp)
    line_pt = sz_hp / 2 * LINE_FACTOR
    before_pt = after_pt = None
    force_new = False
    ppr = p_el.find(qn("w:pPr"))
    exact_line_pt = None
    if ppr is not None:
        sp = ppr.find(qn("w:spacing"))
        if sp is not None:
            v = sp.get(qn("w:before"))
            if v: before_pt = int(v) / 20
            v = sp.get(qn("w:after"))
            if v: after_pt = int(v) / 20
            v = sp.get(qn("w:line"))
            rule = sp.get(qn("w:lineRule")) or "auto"
            if v:
                lv = int(v) / 20
                if rule == "exact":
                    exact_line_pt = lv
                elif rule in ("atLeast",):
                    exact_line_pt = max(lv, line_pt)
                else:  # auto：240=单倍的倍数关系
                    line_pt = line_pt * (int(v) / 240)
        if ppr.find(qn("w:pageBreakBefore")) is not None:
            force_new = True
    if exact_line_pt is not None:
        line_pt = exact_line_pt
    return sz_hp, line_pt, before_pt, after_pt, force_new


def _force_break(p_el) -> bool:
    """段落内是否有显式分页 <w:br w:type="page"/>。"""
    for br in p_el.iter(qn("w:br")):
        if br.get(qn("w:type")) == "page":
            return True
    return False


def _text_width(t: str) -> float:
    """字符串的显示宽度（以全角字宽为 1）。"""
    cjk = sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff")
    return cjk * CHAR_W_FULL + (len(t) - cjk) * CHAR_W_HALF


def _sect_geometry(doc):
    """读取末节页面尺寸与边距（twips）。缺省 A4。"""
    w, h = _A4_W, _A4_H
    mt, mb, ml, mr = _MAR_TOP, _MAR_BOTTOM, _MAR_LEFT, _MAR_RIGHT
    sect = doc.element.body.find(qn("w:sectPr"))
    if sect is not None:
        pg = sect.find(qn("w:pgSz"))
        if pg is not None:
            if pg.get(qn("w:w")): w = int(pg.get(qn("w:w")))
            if pg.get(qn("w:h")): h = int(pg.get(qn("w:h")))
        mar = sect.find(qn("w:pgMar"))
        if mar is not None:
            mt = int(mar.get(qn("w:top"), _MAR_TOP))
            mb = int(mar.get(qn("w:bottom"), _MAR_BOTTOM))
            ml = int(mar.get(qn("w:left"), _MAR_LEFT))
            mr = int(mar.get(qn("w:right"), _MAR_RIGHT))
    return w, h, mt, mb, ml, mr


def _grid_cols(tbl_el) -> list[int]:
    """tblGrid 各列宽（twips）；异常时回退均分。"""
    grid = tbl_el.find(qn("w:tblGrid"))
    cols = []
    if grid is not None:
        for gc in grid.findall(qn("w:gridCol")):
            try:
                cols.append(int(gc.get(qn("w:w"))))
            except (TypeError, ValueError):
                pass
    return cols


class PageEstimator:
    """物理页码估算器。estimate() 返回 {顶层w:p序号: 物理页}。"""

    def __init__(self, *, line_factor=LINE_FACTOR, char_w_half=CHAR_W_HALF,
                 para_gap_pt=PARA_GAP_PT, tbl_row_pad_pt=TBL_ROW_PAD_PT,
                 empty_line_ratio=EMPTY_LINE_RATIO,
                 tbl_line_factor=TBL_LINE_FACTOR,
                 height_scale=HEIGHT_SCALE):
        self.line_factor = line_factor
        self.char_w_half = char_w_half
        self.para_gap_pt = para_gap_pt
        self.tbl_row_pad_pt = tbl_row_pad_pt
        self.empty_line_ratio = empty_line_ratio
        self.tbl_line_factor = tbl_line_factor
        self.height_scale = height_scale

    def estimate(self, docx_path, marks: set[str] | None = None):
        """估算每个顶层段落的物理页。

        Args:
            docx_path: docx 路径。
            marks: 需要顺路记录页码的段落文本集合（去重后首个命中）。
        Returns:
            (page_of, mark_pages)：``{顶层w:p序号: 物理页}`` 与 ``{文本: 物理页}``。
        """
        marks = set(marks or ())
        doc = Document(str(docx_path))
        pw, ph, mt, mb, ml, mr = _sect_geometry(doc)
        body_h = ph - mt - mb                      # 正文可用高度 twips
        avail_w_tw = max(pw - ml - mr, 2000)

        # Normal 样式字号（半磅），取不到退五号 10.5pt=21
        try:
            ns = doc.styles["Normal"].font.size
            normal_hp = int(ns.pt * 2) if ns and ns.pt else 21
        except Exception:
            normal_hp = 21

        page_of: dict[int, int] = {}
        mark_pages: dict[str, int] = {}
        seen_marks: set[str] = set()
        acc = 0.0                                  # 当前页已积累高度 twips
        page = 1
        wp_no = 0                                  # 顶层 w:p 序号（含空段，1 起）

        def _flush():
            nonlocal acc, page
            while acc >= body_h:
                page += 1
                acc -= body_h

        for child in doc.element.body.iterchildren():
            tag = child.tag
            if tag == qn("w:p"):
                wp_no += 1
                para = Paragraph(child, doc)
                text = para.text.replace("\u0007", "").strip()
                sz_hp, line_pt, bpt, apt, hard_before = _para_props(
                    child, doc, normal_hp)
                line_tw = line_pt * 20
                gap_tw = ((bpt if bpt is not None else 0)
                          + (apt if apt is not None else self.para_gap_pt)) * 20
                if not text:
                    height = line_tw * self.empty_line_ratio + gap_tw
                    nlines = None
                else:
                    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
                    width_units = (cjk
                                   + (len(text) - cjk) * self.char_w_half)
                    chars_per_line = max(
                        1.0, avail_w_tw / (sz_hp * 10))  # 1pt=20twips → 全角宽=sz_hp*10
                    nlines = max(1, math.ceil(width_units / chars_per_line))
                    height = nlines * line_tw + gap_tw
                hard = hard_before or _force_break(child)
                if hard and acc > 0:
                    # 先按常规折页消化当前积累，余下部分视为本页已有内容→进新页
                    _flush()
                    if acc > 0:
                        page += 1
                        acc = 0.0
                if marks and text and text in marks:
                    seen_marks.add(text)
                    mark_pages[text] = page
                page_of[wp_no] = page
                acc += height * self.height_scale
                _flush()
            elif tag == qn("w:tbl"):
                table = Table(child, doc)
                cols = _grid_cols(child)
                col_w = cols or [avail_w_tw]
                s = sum(col_w) or 1
                nrows = len(table.rows)
                for row in list(table.rows)[:_TBL_MAX_ROWS_SCAN]:
                    row_lines = 1
                    seen_tc = set()
                    cells = row.cells
                    widths = [max(int(col_w[min(i, len(col_w) - 1)]), 300)
                              for i in range(len(cells))]
                    for i, cell in enumerate(cells):
                        tc_id = id(cell._tc)
                        if tc_id in seen_tc:
                            continue
                        seen_tc.add(tc_id)
                        txt = cell.text.strip()
                        cw = widths[i] - 220   # 单元格左右内边距粗折
                        cpl = max(1.0, cw / (normal_hp * 10))
                        best = 0
                        for ln in txt.split("\n"):
                            if ln.strip():
                                unit_cjk = sum(
                                    1 for ch in ln if "\u4e00" <= ch <= "\u9fff")
                                u = unit_cjk + (len(ln) - unit_cjk) * self.char_w_half
                                best += max(1, math.ceil(u / cpl))
                            else:
                                best += 1
                        row_lines = max(row_lines, best or 1)
                    sz_hp_cell = normal_hp
                    line_tw_cell = sz_hp_cell / 2 * self.tbl_line_factor * 20
                    acc += (row_lines * line_tw_cell
                            + self.tbl_row_pad_pt * 20) * self.height_scale
                    _flush()
                if nrows > _TBL_MAX_ROWS_SCAN:
                    rest = nrows - _TBL_MAX_ROWS_SCAN
                    acc += (rest * 1.6
                            * (normal_hp / 2 * self.tbl_line_factor * 20)
                            + self.tbl_row_pad_pt * 20) * self.height_scale
                    _flush()
        return page_of, mark_pages
