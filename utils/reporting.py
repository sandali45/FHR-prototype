from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _pil_to_rl_image(image, max_width_mm=165, max_height_mm=70):
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    buffer.seek(0)

    width, height = image.size
    scale = min(
        (max_width_mm * mm) / max(width, 1),
        (max_height_mm * mm) / max(height, 1),
        1.0,
    )

    return RLImage(
        buffer,
        width=width * scale,
        height=height * scale,
    )


def build_pdf_report(case, result, observations, original_image):
    output = BytesIO()

    doc = SimpleDocTemplate(
        output,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"FHR_I Report - {case.get('case_id', '')}",
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "FHRTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0B2D61"),
        alignment=TA_CENTER,
        spaceAfter=4 * mm,
    )

    section_style = ParagraphStyle(
        "FHRSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#1268E8"),
        spaceBefore=4 * mm,
        spaceAfter=2 * mm,
    )

    body_style = ParagraphStyle(
        "FHRBody",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#213A5C"),
    )

    story = [
        Paragraph(
            "Forensic Handwritten Text Recognition System",
            title_style,
        )
    ]

    rows = [
        ["Case ID", case.get("case_id", "-")],
        ["Examiner", case.get("examiner", "-")],
        ["Date / Time", case.get("datetime", "-")],
        ["Uploaded File", case.get("file_name", "-")],
        ["Model", getattr(result, "model_name", "-")],
        ["Confidence", f"{float(getattr(result, 'confidence', 0.0)):.1f}%"],
        ["Review Status", getattr(result, "review_status", "-")],
    ]

    table = Table(rows, colWidths=[42 * mm, 120 * mm])
    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF3FF")),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C8D8EC")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(table)

    story.append(Paragraph("Uploaded Handwriting", section_style))
    story.append(_pil_to_rl_image(original_image))

    story.append(Paragraph("Recognized Text / Content", section_style))
    recognized = getattr(result, "recognized_text", "") or "No text recognized."
    story.append(Paragraph(recognized.replace("\n", "<br/>"), body_style))

    story.append(Paragraph("Top-3 Recognition Candidates", section_style))
    for i, candidate in enumerate(getattr(result, "candidates", [])[:3], start=1):
        story.append(
            Paragraph(
                f"<b>Top-{i} ({float(candidate.score):.1f}%):</b> "
                + candidate.text.replace("\n", "<br/>"),
                body_style,
            )
        )
        story.append(Spacer(1, 1.5 * mm))

    story.append(Paragraph("Spatial Attention / Feature Analysis", section_style))
    story.append(_pil_to_rl_image(getattr(result, "attention_overlay")))

    story.append(Paragraph("Examiner Observations", section_style))
    story.append(
        Paragraph(
            (observations or "No examiner observations added.").replace("\n", "<br/>"),
            body_style,
        )
    )

    story.append(Paragraph("Review Note", section_style))
    story.append(
        Paragraph(
            (
                "This system is an AI-assisted forensic handwriting transcription "
                "and review-support prototype. The recognized content, attention "
                "visualization and confidence indicator should be reviewed by a "
                "qualified examiner before finalization."
            ),
            body_style,
        )
    )

    doc.build(story)
    return output.getvalue()


def _font(size, bold=False):
    candidates = [
        "arialbd.ttf" if bold else "arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]

    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except Exception:
            pass

    return ImageFont.load_default()


def _wrap(draw, text, font, max_width):
    words = str(text or "").replace("\n", " \n ").split(" ")
    lines = []
    current = ""

    for word in words:
        if word == "\n":
            if current:
                lines.append(current)
                current = ""
            continue

        test = (current + " " + word).strip()

        if draw.textlength(test, font=font) <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word

    if current:
        lines.append(current)

    return lines


def build_png_report(case, result, observations, original_image):
    width = 1500
    height = 1850

    canvas = Image.new("RGB", (width, height), "#F4F9FF")
    draw = ImageDraw.Draw(canvas)

    navy = "#092E62"
    blue = "#0E68E8"
    text = "#17375F"
    muted = "#6B82A2"
    line = "#D5E4F3"
    white = "#FFFFFF"
    soft = "#EAF4FF"

    title_font = _font(42, bold=True)
    label_font = _font(22, bold=True)
    body_font = _font(22)
    small_font = _font(18)

    draw.rounded_rectangle(
        (55, 45, width - 55, height - 45),
        radius=24,
        fill=white,
        outline=line,
        width=2,
    )

    draw.text(
        (95, 85),
        "Forensic Handwritten Text Recognition System",
        fill=navy,
        font=title_font,
    )

    draw.line(
        (95, 165, width - 95, 165),
        fill=line,
        width=2,
    )

    draw.rounded_rectangle(
        (95, 205, width - 95, 475),
        radius=18,
        fill=soft,
        outline=line,
        width=2,
    )

    summary = [
        ("Case ID", case.get("case_id", "-")),
        ("Examiner", case.get("examiner", "-")),
        ("Date", case.get("datetime", "-")),
        ("Model", getattr(result, "model_name", "-")),
        ("Confidence", f"{float(getattr(result, 'confidence', 0.0)):.1f}%"),
        ("Review Status", getattr(result, "review_status", "-")),
    ]

    y = 235

    for label, value in summary:
        draw.text((125, y), f"{label}:", fill=navy, font=label_font)
        draw.text((380, y), str(value), fill=text, font=body_font)
        y += 38

    draw.text(
        (95, 520),
        "Uploaded Handwriting",
        fill=blue,
        font=label_font,
    )

    thumb = original_image.convert("RGB").copy()
    thumb.thumbnail((1260, 300))
    x = (width - thumb.width) // 2
    canvas.paste(thumb, (x, 565))
    y = 565 + thumb.height + 45

    draw.text((95, y), "Recognized Text / Content", fill=blue, font=label_font)
    y += 42

    for line_text in _wrap(
        draw,
        getattr(result, "recognized_text", ""),
        body_font,
        width - 190,
    )[:10]:
        draw.text((95, y), line_text, fill=text, font=body_font)
        y += 34

    y += 20
    draw.text((95, y), "Top-3 Recognition Candidates", fill=blue, font=label_font)
    y += 42

    for index, candidate in enumerate(
        getattr(result, "candidates", [])[:3],
        start=1,
    ):
        candidate_text = (
            f"{index}. {candidate.text.replace(chr(10), ' ')} "
            f"({float(candidate.score):.1f}%)"
        )

        for line_text in _wrap(
            draw,
            candidate_text,
            small_font,
            width - 190,
        )[:3]:
            draw.text((105, y), line_text, fill=text, font=small_font)
            y += 29

        y += 6

    y += 18
    draw.text((95, y), "Examiner Observations", fill=blue, font=label_font)
    y += 42

    for line_text in _wrap(
        draw,
        observations or "No examiner observations added.",
        body_font,
        width - 190,
    )[:8]:
        draw.text((95, y), line_text, fill=text, font=body_font)
        y += 34

    draw.line(
        (95, height - 145, width - 95, height - 145),
        fill=line,
        width=2,
    )

    draw.text(
        (95, height - 115),
        "AI-assisted forensic review-support prototype • Human examiner review recommended",
        fill=muted,
        font=small_font,
    )

    output = BytesIO()
    canvas.save(output, format="PNG")
    return output.getvalue()
