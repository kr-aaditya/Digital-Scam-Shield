"""PDF report for a saved check (ReportLab, built-in fonts, built in memory)."""
import io
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

COL = {"High": "#dc2626", "Medium": "#d97706", "Low": "#16a34a"}
NAVY = colors.HexColor("#0f1f4d")


def _t(s):
    """Escape for ReportLab and drop characters the built-in Helvetica cannot draw."""
    s = str(s or "")
    for a, b in (("\u20b9", "Rs "), ("\u2013", "-"), ("\u2014", "-"), ("\u2018", "'"), ("\u2019", "'"),
                 ("\u201c", '"'), ("\u201d", '"'), ("\u2022", "-")):
        s = s.replace(a, b)
    return escape(s.encode("latin-1", "replace").decode("latin-1"))


def build(c, r, module_title, user_name):
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=14, alignment=TA_LEFT)
    small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=11, textColor=colors.HexColor("#64748b"))
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, textColor=NAVY, spaceBefore=10, spaceAfter=4)
    code = ParagraphStyle("c", parent=body, fontName="Courier", fontSize=8.5, leading=11)
    lvl = c.level
    colr = COL.get(lvl, "#334155")
    score = f"{c.risk:.0f}% (model estimate)" if c.risk >= 0 else "No percentage (rule checks only)"

    el = [Paragraph("AI Digital Scam Shield", ParagraphStyle("t", parent=ss["Title"], fontSize=20, textColor=NAVY, alignment=TA_LEFT)),
          Paragraph("Scam check report", body), Spacer(1, 4), HRFlowable(width="100%", color=colors.HexColor("#d5ddf0")), Spacer(1, 6)]

    meta = [["Report ID", f"#{c.id}", "Checked by", _t(user_name)],
            ["Module", _t(module_title), "Date (UTC)", c.created_at.strftime("%d %b %Y, %H:%M")]]
    mt = Table([[Paragraph(f"<b>{a}</b>", small), Paragraph(b, body), Paragraph(f"<b>{x}</b>", small), Paragraph(y, body)]
                for a, b, x, y in meta], colWidths=[24 * mm, 56 * mm, 26 * mm, 60 * mm])
    mt.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    el += [mt, Spacer(1, 8)]

    verdict = Table([[Paragraph(f'<font color="{colr}" size="20"><b>{lvl.upper()} RISK</b></font>', body),
                      Paragraph(f"<b>{_t(r.get('label', ''))}</b><br/>{_t(score)}", body)]], colWidths=[55 * mm, 111 * mm])
    verdict.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1, colors.HexColor(colr)), ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8faff")),
                                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    el.append(verdict)
    if r.get("text_level") and r["text_level"] != lvl:
        el.append(Paragraph(f"The text alone was rated {_t(r['text_level'])}; links inside it raised the overall level to {lvl}.", small))

    if r.get("recommendation"):
        el += [Paragraph("What you should do", h2), Paragraph(_t(r["recommendation"]), body)]
    if r.get("flags"):
        el.append(Paragraph("Red flags found", h2))
        el += [Paragraph("- " + _t(f), body) for f in r["flags"]]
    if r.get("reasons") or r.get("reasons_down"):
        el.append(Paragraph("What the model noticed", h2))
        if r.get("reasons"):
            el.append(Paragraph("<b>Words pushing toward scam:</b> " + _t(", ".join(r["reasons"])), body))
        if r.get("reasons_down"):
            el.append(Paragraph("<b>Words that looked genuine:</b> " + _t(", ".join(r["reasons_down"])), body))
    if r.get("links"):
        el.append(Paragraph("Links found inside the text", h2))
        rows = [[Paragraph("<b>Link</b>", small), Paragraph("<b>Level</b>", small), Paragraph("<b>Why</b>", small)]]
        for l in r["links"]:
            why = "; ".join(l.get("flags") or []) or l.get("label", "")
            rows.append([Paragraph(_t(l["url"]), code), Paragraph(_t(l["level"]), body), Paragraph(_t(why), small)])
        lt = Table(rows, colWidths=[62 * mm, 20 * mm, 84 * mm], repeatRows=1)
        lt.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#d5ddf0")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf1ff"))]))
        el.append(lt)

    shown = (c.input_text or "")[:1500] + (" ..." if len(c.input_text or "") > 1500 else "")
    el += [Paragraph("What was checked", h2), Paragraph(_t(shown).replace("\n", "<br/>"), code)]
    if r.get("score_note"):
        el += [Spacer(1, 6), Paragraph("About the score: " + _t(r["score_note"]), small)]
    el += [Spacer(1, 8), HRFlowable(width="100%", color=colors.HexColor("#d5ddf0")), Spacer(1, 4),
           Paragraph("This is an automated screening aid, not proof that something is or is not a scam. If money was lost, "
                     "call 1930 and file a complaint at cybercrime.gov.in.", small)]

    def footer(canvas, doc):
        canvas.saveState(); canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(22 * mm, 10 * mm, "AI Digital Scam Shield")
        canvas.drawRightString(A4[0] - 22 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=22 * mm, rightMargin=22 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
                      title=f"Scam Shield report #{c.id}", author="AI Digital Scam Shield").build(el, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
