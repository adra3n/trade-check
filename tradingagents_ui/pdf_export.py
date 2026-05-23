"""Render an Analysis row to a styled PDF, readable by non-technical users.

Layout:
  Page 1  — cover (ticker, date, rating banner, key metadata, ratings glossary)
  Page 2  — Final Decision (Portfolio Manager) + Investment Plan
  Page 3+ — Trader Plan, Bull/Bear debate, Risk Committee, each analyst report
  Footer  — model + run timestamp + cost estimate

We use ReportLab Platypus directly so the output is pure-Python. The agent
reports are markdown — we convert a small subset (headings, bold/italic, code,
bullets, paragraphs) into Platypus flowables. Tables in markdown render as
pre-formatted blocks (legible, not pretty); upgrade later if needed.
"""
from __future__ import annotations

# Bump this when the renderer changes in a way that invalidates already-cached
# Streamlit @st.cache_data outputs (font registration, layout, glossary text…).
# Streamlit's `_pdf_bytes_for` includes it in the cache key; bumping = clear.
RENDERER_VERSION = "v3-safe-paragraph-2026-05-09"

import re
from io import BytesIO
from typing import Iterable

import os
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
    Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle,
)

from .db import Analysis, Database
from .runner import RATING_INFO, rating_explain


# ---------- font registration ----------
# ReportLab's default Helvetica is a Type-1 font with no Turkish glyphs (ş, ı,
# ğ, İ, ç render as boxes). We register a Unicode TTF — first the user's OS
# fonts, then a known cross-platform fallback. Done once at module import.

_FONT_FAMILY: dict[str, str] = {}   # "regular" | "bold" | "italic" | "boldItalic" → registered name


def _try_register(name: str, path: str) -> bool:
    if not path or not os.path.isfile(path):
        return False
    try:
        pdfmetrics.registerFont(TTFont(name, path))
        return True
    except Exception:
        return False


def _register_unicode_family() -> None:
    """Register four-style Unicode font family. Tries Arial → Calibri →
    DejaVu (Linux/Mac) → bundled fallback. Whichever family registers all
    four styles wins. Called at import time; idempotent on failure."""
    candidates = [
        # (family_name, regular, bold, italic, boldItalic)
        ("DashboardArial", r"C:\Windows\Fonts\arial.ttf",
                            r"C:\Windows\Fonts\arialbd.ttf",
                            r"C:\Windows\Fonts\ariali.ttf",
                            r"C:\Windows\Fonts\arialbi.ttf"),
        ("DashboardCalibri", r"C:\Windows\Fonts\calibri.ttf",
                              r"C:\Windows\Fonts\calibrib.ttf",
                              r"C:\Windows\Fonts\calibrii.ttf",
                              r"C:\Windows\Fonts\calibriz.ttf"),
        ("DashboardDejaVu", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
                             "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"),
        ("DashboardDejaVu", "/Library/Fonts/DejaVuSans.ttf",
                             "/Library/Fonts/DejaVuSans-Bold.ttf",
                             "/Library/Fonts/DejaVuSans-Oblique.ttf",
                             "/Library/Fonts/DejaVuSans-BoldOblique.ttf"),
    ]
    for fam, reg, bold, ital, bold_ital in candidates:
        ok_r = _try_register(fam,            reg)
        ok_b = _try_register(f"{fam}-Bold",  bold)
        ok_i = _try_register(f"{fam}-Italic", ital)
        ok_bi= _try_register(f"{fam}-BoldItalic", bold_ital)
        if ok_r:
            registerFontFamily(
                fam, normal=fam,
                bold=f"{fam}-Bold" if ok_b else fam,
                italic=f"{fam}-Italic" if ok_i else fam,
                boldItalic=f"{fam}-BoldItalic" if ok_bi else fam,
            )
            _FONT_FAMILY["regular"]    = fam
            _FONT_FAMILY["bold"]       = f"{fam}-Bold"       if ok_b else fam
            _FONT_FAMILY["italic"]     = f"{fam}-Italic"     if ok_i else fam
            _FONT_FAMILY["boldItalic"] = f"{fam}-BoldItalic" if ok_bi else fam
            return
    # Nothing worked — keep Helvetica (Turkish chars will render as boxes
    # but at least the PDF builds). Logged via _FONT_FAMILY staying empty.


_register_unicode_family()


def _font(style: str = "regular") -> str:
    return _FONT_FAMILY.get(style, "Helvetica")


# ---------- styling ----------

_BAND_HEX = {
    "bullish": colors.HexColor("#16a34a"),  # green
    "neutral": colors.HexColor("#737373"),  # gray
    "bearish": colors.HexColor("#dc2626"),  # red
}


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    f_reg  = _font("regular")
    f_bold = _font("bold")
    return {
        "Title":   ParagraphStyle(
            "Title", parent=base["Title"], fontName=f_bold, fontSize=24, leading=28,
            spaceBefore=0, spaceAfter=8, alignment=TA_LEFT,
            textColor=colors.HexColor("#0f172a"),
        ),
        "Subtitle": ParagraphStyle(
            "Subtitle", parent=base["Normal"], fontName=f_reg, fontSize=12, leading=16,
            textColor=colors.HexColor("#475569"), spaceAfter=14,
        ),
        "H1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName=f_bold, fontSize=16, leading=20,
            spaceBefore=18, spaceAfter=8, textColor=colors.HexColor("#0f172a"),
        ),
        "H2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName=f_bold, fontSize=13, leading=17,
            spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#0f172a"),
        ),
        "H3": ParagraphStyle(
            "H3", parent=base["Heading3"], fontName=f_bold, fontSize=11, leading=15,
            spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1e293b"),
        ),
        "Body": ParagraphStyle(
            "Body", parent=base["Normal"], fontName=f_reg, fontSize=10, leading=14,
            spaceAfter=6, alignment=TA_JUSTIFY,
        ),
        "Bullet": ParagraphStyle(
            "Bullet", parent=base["Normal"], fontName=f_reg, fontSize=10, leading=14,
            leftIndent=14,
        ),
        "Caption": ParagraphStyle(
            "Caption", parent=base["Normal"], fontName=f_reg, fontSize=8, leading=11,
            textColor=colors.HexColor("#64748b"),
        ),
        "RatingLabel": ParagraphStyle(
            "RatingLabel", parent=base["Normal"], fontName=f_bold, fontSize=18, leading=22,
            spaceAfter=4, textColor=colors.white,
        ),
        "RatingDesc": ParagraphStyle(
            "RatingDesc", parent=base["Normal"], fontName=f_reg, fontSize=11, leading=15,
            textColor=colors.white,
        ),
        "Disclaimer": ParagraphStyle(
            "Disclaimer", parent=base["Normal"], fontName=f_reg, fontSize=8, leading=11,
            textColor=colors.HexColor("#94a3b8"), alignment=TA_CENTER,
            spaceBefore=20,
        ),
    }


# ---------- markdown → Flowables ----------

_INLINE_BOLD = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_INLINE_ITALIC = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`]+)`")


def _esc(text: str) -> str:
    """Escape XML reserved chars for ReportLab Paragraph (which uses minimal HTML)."""
    return (
        text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
    )


def _inline_md(text: str, *, level: int = 0) -> str:
    """Convert inline markdown to ReportLab's Paragraph mini-HTML.

    ``level`` controls the conversion aggressiveness — higher = simpler:
        0: bold, italic, code (full markdown)
        1: bold + code only (drops italic, the most common offender for
           overlapping-tag errors when LLMs misnest *italic* inside **bold**)
        2: code only
        3: plain text (everything escaped)
    Used by ``_safe_paragraph`` to retry rendering when the strict parser
    rejects malformed nesting in level-0 output.
    """
    text = _esc(text)
    if level >= 3:
        return text
    if level <= 0:
        text = _INLINE_BOLD.sub(r"<b>\1</b>", text)
        text = _INLINE_ITALIC.sub(r"<i>\1</i>", text)
    elif level == 1:
        text = _INLINE_BOLD.sub(r"<b>\1</b>", text)
    if level <= 2:
        text = _INLINE_CODE.sub(r'<font face="Courier" size="9">\1</font>', text)
    return text


def _safe_paragraph(line: str, style: ParagraphStyle) -> "Paragraph":
    """Render a Paragraph with markdown formatting, gracefully degrading on
    parser errors.

    LLM-generated text occasionally produces overlapping markdown such as
    ``**bold *italic** still-italic*`` which converts to invalid nested HTML
    (``<b>...<i>...</b>...</i>``). ReportLab's parser is strict and raises
    ValueError on the whole paragraph. Catching it line-by-line means one bad
    sentence falls back to plain text instead of crashing the whole PDF.
    """
    for level in (0, 1, 2, 3):
        try:
            return Paragraph(_inline_md(line, level=level), style)
        except ValueError:
            continue
    # All levels failed — last resort, return an empty marker so the doc still builds.
    return Paragraph("[unparseable]", style)


def md_to_flowables(md: str | None, styles: dict[str, ParagraphStyle]) -> list:
    """Convert a markdown-ish string to a list of Platypus flowables.

    Recognised:
      - leading '# ', '## ', '### ' on a line → H1/H2/H3
      - '- ' or '* ' → bullet list (groups of consecutive bullets become one ListFlowable)
      - inline **bold**, *italic*, `code`
      - lines that look like a markdown table (start with '|') → Preformatted block
      - blank lines separate paragraphs
    Anything we don't understand falls through as a body Paragraph.
    """
    if not md:
        return [Paragraph("<i>(empty)</i>", styles["Body"])]

    out: list = []
    pending_bullets: list[str] = []
    pending_table: list[str] = []

    def flush_bullets():
        if not pending_bullets:
            return
        items = [ListItem(_safe_paragraph(b, styles["Body"]),
                          leftIndent=10, bulletColor=colors.HexColor("#475569"))
                 for b in pending_bullets]
        out.append(ListFlowable(items, bulletType="bullet", start="•",
                                leftIndent=14, spaceBefore=2, spaceAfter=6))
        pending_bullets.clear()

    def flush_table():
        if not pending_table:
            return
        out.append(Preformatted("\n".join(pending_table),
                                ParagraphStyle("MdTable",
                                               fontName="Courier", fontSize=8,
                                               leading=10, leftIndent=8)))
        out.append(Spacer(1, 4))
        pending_table.clear()

    for raw_line in md.splitlines():
        line = raw_line.rstrip()
        # Markdown table line: starts with | or is a separator like |---|
        if line.lstrip().startswith("|") and line.rstrip().endswith("|"):
            flush_bullets()
            pending_table.append(line)
            continue
        else:
            flush_table()

        if not line.strip():
            flush_bullets()
            out.append(Spacer(1, 4))
            continue

        stripped = line.lstrip()
        if stripped.startswith("### "):
            flush_bullets()
            out.append(_safe_paragraph(stripped[4:], styles["H3"]))
        elif stripped.startswith("## "):
            flush_bullets()
            out.append(_safe_paragraph(stripped[3:], styles["H2"]))
        elif stripped.startswith("# "):
            flush_bullets()
            out.append(_safe_paragraph(stripped[2:], styles["H1"]))
        elif stripped.startswith(("- ", "* ")):
            pending_bullets.append(stripped[2:])
        else:
            flush_bullets()
            out.append(_safe_paragraph(line, styles["Body"]))

    flush_bullets()
    flush_table()
    return out


# ---------- section builders ----------

def _rating_banner(action_verb: str | None, styles: dict[str, ParagraphStyle]) -> Table:
    label, desc, band = rating_explain(action_verb)
    fill = _BAND_HEX.get(band, _BAND_HEX["neutral"])
    cell = [
        [Paragraph(f"<b>{_esc(label)}</b>", styles["RatingLabel"])],
        [Paragraph(_esc(desc), styles["RatingDesc"])],
    ]
    table = Table(cell, colWidths=[16.5 * cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), fill),
        ("TEXTCOLOR",  (0, 0), (-1, -1), colors.white),
        ("LEFTPADDING",  (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING",    (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    return table


def _metadata_table(a: Analysis, styles: dict[str, ParagraphStyle]) -> Table:
    cs = a.config_summary
    rows = [
        ["Ticker",       a.ticker],
        ["Trade date",   a.trade_date],
        ["Completed",    a.completed_at],
        ["Duration",     f"{a.duration_seconds:.0f}s" if a.duration_seconds else "—"],
        ["Est. cost",    f"${a.estimated_cost_usd:.4f}" if a.estimated_cost_usd is not None else "—"],
        ["Deep model",   cs.get("deep_model", "—")],
        ["Quick model",  cs.get("quick_model", "—")],
        ["Analysts",     ", ".join(cs.get("analysts", []))],
        ["Debate / risk rounds",
         f"{cs.get('max_debate_rounds','?')} / {cs.get('max_risk_discuss_rounds','?')}"],
    ]
    formatted = [[Paragraph(f"<b>{_esc(k)}</b>", styles["Caption"]),
                  Paragraph(_esc(str(v)), styles["Caption"])] for k, v in rows]
    t = Table(formatted, colWidths=[5 * cm, 11.5 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
        ("LINEBELOW",  (0, 0), (-1, -2), 0.25, colors.HexColor("#e2e8f0")),
        ("VALIGN",     (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING",  (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def _glossary_table(styles: dict[str, ParagraphStyle]) -> Table:
    head = [Paragraph("<b>Rating</b>", styles["Caption"]),
            Paragraph("<b>What it means</b>", styles["Caption"])]
    body = [head]
    for code, (label, desc, band) in RATING_INFO.items():
        c = _BAND_HEX.get(band, _BAND_HEX["neutral"])
        body.append([
            Paragraph(f'<font color="{c.hexval()}"><b>{_esc(label)}</b></font>',
                      styles["Caption"]),
            Paragraph(_esc(desc), styles["Caption"]),
        ])
    t = Table(body, colWidths=[3.5 * cm, 13 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ("LINEBELOW",  (0, 0), (-1, -1), 0.25, colors.HexColor("#e2e8f0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING",  (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING",    (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


# ---------- footer (page numbers + brand) ----------

def _on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#94a3b8"))
    canvas.drawString(2 * cm, 1.2 * cm, "trade-check · Research-only output, not financial advice.")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


# ---------- public API ----------

def analysis_to_pdf(analysis: Analysis, db: Database) -> bytes:
    """Render the analysis to a PDF byte string, suitable for a download button."""
    styles = _styles()
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
        title=f"{analysis.ticker} · {analysis.trade_date} · trade-check",
        author="trade-check",
    )

    flow: list = []

    # --- Cover ---
    flow.append(Paragraph(f"{_esc(analysis.ticker)} · {_esc(analysis.trade_date)}", styles["Title"]))
    flow.append(Paragraph("Multi-agent trading research — full analysis report", styles["Subtitle"]))
    flow.append(_rating_banner(analysis.action_verb, styles))
    flow.append(Spacer(1, 0.6 * cm))
    flow.append(_metadata_table(analysis, styles))
    flow.append(Spacer(1, 0.6 * cm))
    flow.append(Paragraph("Rating glossary", styles["H3"]))
    flow.append(_glossary_table(styles))
    flow.append(Paragraph(
        "<i>This report is generated by an LLM-based multi-agent simulation for research purposes only. "
        "It is <b>not</b> investment, trading, or financial advice. Always do your own diligence.</i>",
        styles["Disclaimer"],
    ))
    flow.append(PageBreak())

    # --- Section helper ---
    def add_section(title: str, body_md: str | None, *, page_break_after: bool = False):
        if not body_md or not body_md.strip():
            return
        flow.append(Paragraph(_esc(title), styles["H1"]))
        flow.append(HRFlowable(width="100%", thickness=0.5,
                               color=colors.HexColor("#cbd5e1"), spaceAfter=6))
        flow.extend(md_to_flowables(body_md, styles))
        if page_break_after:
            flow.append(PageBreak())

    # --- Final decision first (most important) ---
    state = analysis.final_state
    add_section("✅ Final Decision (Portfolio Manager)",
                state.get("final_trade_decision"))
    add_section("🎯 Investment Plan (Research Manager)",
                state.get("investment_plan"))
    add_section("💼 Trader Plan",
                state.get("trader_investment_decision"), page_break_after=True)

    # --- Bull / Bear debate ---
    idebate = state.get("investment_debate_state") or {}
    flow.append(Paragraph("🐂🐻 Bull vs. Bear Debate", styles["H1"]))
    flow.append(HRFlowable(width="100%", thickness=0.5,
                           color=colors.HexColor("#cbd5e1"), spaceAfter=6))
    if idebate.get("bull_history"):
        flow.append(Paragraph("Bull Researcher", styles["H2"]))
        flow.extend(md_to_flowables(idebate["bull_history"], styles))
    if idebate.get("bear_history"):
        flow.append(Paragraph("Bear Researcher", styles["H2"]))
        flow.extend(md_to_flowables(idebate["bear_history"], styles))
    flow.append(PageBreak())

    # --- Risk committee ---
    rdebate = state.get("risk_debate_state") or {}
    flow.append(Paragraph("⚠️ Risk Committee Debate", styles["H1"]))
    flow.append(HRFlowable(width="100%", thickness=0.5,
                           color=colors.HexColor("#cbd5e1"), spaceAfter=6))
    for label, key in [
        ("Aggressive Analyst",   "aggressive_history"),
        ("Conservative Analyst", "conservative_history"),
        ("Neutral Analyst",      "neutral_history"),
    ]:
        if rdebate.get(key):
            flow.append(Paragraph(label, styles["H2"]))
            flow.extend(md_to_flowables(rdebate[key], styles))
    flow.append(PageBreak())

    # --- Analyst reports (the raw research foundation) ---
    flow.append(Paragraph("📊 Analyst Team Reports", styles["H1"]))
    flow.append(HRFlowable(width="100%", thickness=0.5,
                           color=colors.HexColor("#cbd5e1"), spaceAfter=6))
    add_section("📈 Market Analyst",       state.get("market_report"))
    add_section("💬 Sentiment Analyst",    state.get("sentiment_report"))
    add_section("📰 News Analyst",         state.get("news_report"))
    add_section("💰 Fundamentals Analyst", state.get("fundamentals_report"))

    doc.build(flow, onFirstPage=_on_page, onLaterPages=_on_page)
    return buf.getvalue()
