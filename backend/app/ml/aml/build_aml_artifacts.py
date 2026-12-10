"""
AML Artifact Generation Script.
Builds the final AML policy PDF and the stratified 1,000-row AML transaction dataset.

Outputs:
  - uploads/AML_Transaction_Compliance_Policy_2025.pdf
  - uploads/aml_transactions_1000.csv
"""

import os
import sys
import json
import csv
import re
import hashlib
import random
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

# ReportLab imports
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    KeepTogether, HRFlowable, PageBreak
)
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas for dynamic total page count and professional headers/footers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_decorations(self, page_count: int):
        self.saveState()
        self.setFont("Helvetica-Bold", 7)
        self.setFillColor(colors.HexColor("#4A5568"))

        # Running header on page 2+
        if self._pageNumber > 1:
            self.drawString(
                54, 11 * 72 - 36,
                "AML-POL-SAML-2025 | Anti-Money Laundering Transaction Compliance Policy"
            )
            self.drawRightString(
                8.5 * 72 - 54, 11 * 72 - 36,
                "VERSION 2.4 | EFFECTIVE JAN 2025"
            )
            self.setStrokeColor(colors.HexColor("#CBD5E0"))
            self.setLineWidth(0.6)
            self.line(54, 11 * 72 - 42, 8.5 * 72 - 54, 11 * 72 - 42)

        # Running footer on all pages
        self.setFont("Helvetica", 7.5)
        self.setFillColor(colors.HexColor("#718096"))
        self.drawString(
            54, 34,
            "FINANCIAL CRIME COMPLIANCE & REGULATORY AFFAIRS DIVISION | CONFIDENTIAL"
        )
        footer_page = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(8.5 * 72 - 54, 34, footer_page)

        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.6)
        self.line(54, 46, 8.5 * 72 - 54, 46)

        self.restoreState()


def get_sha256(filepath: str) -> str:
    """Calculate SHA256 checksum of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def find_patterns_file(explicit_path: Optional[str] = None) -> str:
    """Locate HI-Small_Patterns.txt from common paths."""
    candidates = [
        explicit_path,
        "archive/HI-Small_Patterns.txt",
        "../../archive/HI-Small_Patterns.txt",
        "D:/VIT/TY/SEM1/ML_CP/archive/HI-Small_Patterns.txt",
        "data/demo/datasets/HI-Small_Patterns.txt",
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return os.path.abspath(c)
    raise FileNotFoundError(
        "HI-Small_Patterns.txt could not be found. Checked candidates: "
        + ", ".join(filter(None, candidates))
    )


def find_transactions_file(explicit_path: Optional[str] = None) -> str:
    """Locate HI-Small_Trans.csv from common paths."""
    candidates = [
        explicit_path,
        "data/demo/datasets/HI-Small_Trans.csv",
        "../../archive/HI-Small_Trans.csv",
        "D:/VIT/TY/SEM1/ML_CP/archive/HI-Small_Trans.csv",
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return os.path.abspath(c)
    raise FileNotFoundError(
        "HI-Small_Trans.csv could not be found. Checked candidates: "
        + ", ".join(filter(None, candidates))
    )


# ============================================================================
# PDF GENERATION
# ============================================================================

def parse_policy_json(json_path: str) -> Dict[str, Any]:
    """Parse saml_aml_compliance_policy.json into structured sections."""
    with open(json_path, "r", encoding="utf-8") as f:
        raw_lines = json.load(f)

    title = f"{raw_lines[0]} {raw_lines[1]}"
    doc_id = "AML-POL-SAML-2025"
    version = "2.4"
    effective = "January 1, 2025"
    issuer = raw_lines[3] if len(raw_lines) > 3 else "Financial Crime Compliance and Regulatory Affairs Division"

    body_lines = raw_lines[4:]
    sections = []
    current_sec: Optional[Dict[str, Any]] = None
    current_item: Optional[Dict[str, str]] = None

    for line in body_lines:
        line = line.strip()
        if not line:
            continue

        # Check section header
        if re.match(r"^\d+\.\s+[A-Za-z]", line) or line.startswith("Appendix"):
            if current_sec:
                if current_item:
                    current_sec["items"].append(current_item)
                    current_item = None
                sections.append(current_sec)
            current_sec = {"header": line, "items": []}
            current_item = None
        elif re.match(r"^\d+\.\d+\s+", line):
            if current_item:
                current_sec["items"].append(current_item)
            current_item = {"type": "rule", "text": line}
        else:
            if current_item:
                current_item["text"] += " " + line
            else:
                current_item = {"type": "text", "text": line}

    if current_item and current_sec:
        current_sec["items"].append(current_item)
    if current_sec:
        sections.append(current_sec)

    return {
        "title": title,
        "doc_id": doc_id,
        "version": version,
        "effective": effective,
        "issuer": issuer,
        "sections": sections,
    }


def generate_aml_policy_pdf(
    json_path: str,
    output_pdf_path: str
) -> str:
    """Generate professional compliance policy PDF."""
    policy_data = parse_policy_json(json_path)

    os.makedirs(os.path.dirname(os.path.abspath(output_pdf_path)), exist_ok=True)

    doc = SimpleDocTemplate(
        output_pdf_path,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    styles = getSampleStyleSheet()

    # Color definitions
    navy_dark = colors.HexColor("#0B2240")
    navy_mid = colors.HexColor("#1A365D")
    navy_light = colors.HexColor("#2B6CB0")
    charcoal = colors.HexColor("#2D3748")
    gray_bg = colors.HexColor("#F7FAFC")
    gray_border = colors.HexColor("#E2E8F0")
    accent_green = colors.HexColor("#2F855A")
    accent_red = colors.HexColor("#9B2C2C")
    accent_amber = colors.HexColor("#B7791F")

    # Typography styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=navy_dark,
        spaceAfter=6,
    )

    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=14,
        textColor=navy_light,
        spaceAfter=12,
    )

    sec_header_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=navy_dark,
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True,
    )

    intro_style = ParagraphStyle(
        "IntroParagraph",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13.5,
        textColor=charcoal,
        spaceAfter=6,
    )

    rule_style = ParagraphStyle(
        "RuleText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12.5,
        textColor=charcoal,
        spaceAfter=4,
    )

    tbl_header_style = ParagraphStyle(
        "TblHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.white,
    )

    tbl_cell_bold = ParagraphStyle(
        "TblCellBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.5,
        leading=9.5,
        textColor=navy_dark,
    )

    tbl_cell_style = ParagraphStyle(
        "TblCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.5,
        textColor=charcoal,
    )

    story = []

    # Title & Metadata Banner
    story.append(Paragraph(policy_data["title"], title_style))
    story.append(Paragraph(policy_data["issuer"].upper(), subtitle_style))

    # Metadata Header Box
    meta_table_data = [
        [
            Paragraph("<b>Document ID:</b> AML-POL-SAML-2025", tbl_cell_style),
            Paragraph("<b>Version:</b> 2.4", tbl_cell_style),
            Paragraph("<b>Effective Date:</b> January 1, 2025", tbl_cell_style),
        ],
        [
            Paragraph("<b>Issuing Authority:</b> FCC & Regulatory Affairs", tbl_cell_style),
            Paragraph("<b>Status:</b> Approved & Enforced", tbl_cell_style),
            Paragraph("<b>Target Domain:</b> SAML-D / AML Transactions", tbl_cell_style),
        ],
    ]
    meta_table = Table(meta_table_data, colWidths=[2.7 * inch, 1.8 * inch, 2.5 * inch])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EDF2F7")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E0")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # Process each section
    for sec in policy_data["sections"]:
        h_text = sec["header"]

        # Check if Appendix A -> format as structured dataset dictionary table
        if h_text.startswith("Appendix"):
            story.append(PageBreak())
            story.append(Paragraph(h_text, sec_header_style))
            story.append(HRFlowable(
                width="100%", thickness=1, color=colors.HexColor("#E2E8F0"),
                spaceBefore=2, spaceAfter=6
            ))
            story.append(Paragraph("The following fields in the SAML-D dataset are governed by this policy:", intro_style))

            fields_table_data = [
                [
                    Paragraph("Field Name", tbl_header_style),
                    Paragraph("Type", tbl_header_style),
                    Paragraph("Governed Rules", tbl_header_style),
                    Paragraph("Regulatory Requirement & Enforcement", tbl_header_style),
                ],
                [
                    Paragraph("<b>Amount</b>", tbl_cell_bold),
                    Paragraph("Float", tbl_cell_style),
                    Paragraph("Rules 2.1, 2.2, 2.3, 2.4, 2.5", tbl_cell_style),
                    Paragraph("Primary numeric threshold. Flags >10k, >50k, >100k, <100; must not be null/zero.", tbl_cell_style),
                ],
                [
                    Paragraph("<b>Sender_account</b>", tbl_cell_bold),
                    Paragraph("String", tbl_cell_style),
                    Paragraph("Rules 3.1, 3.3", tbl_cell_style),
                    Paragraph("Mandatory originator ID. Must not be null; cannot equal Receiver_account.", tbl_cell_style),
                ],
                [
                    Paragraph("<b>Receiver_account</b>", tbl_cell_bold),
                    Paragraph("String", tbl_cell_style),
                    Paragraph("Rules 3.2, 3.3", tbl_cell_style),
                    Paragraph("Mandatory beneficiary ID. Must not be null; cannot equal Sender_account.", tbl_cell_style),
                ],
                [
                    Paragraph("<b>Payment_type</b>", tbl_cell_bold),
                    Paragraph("String", tbl_cell_style),
                    Paragraph("Rules 4.1, 4.2, 4.3, 4.4", tbl_cell_style),
                    Paragraph("Cash Deposit/Withdrawal (>7.5k), Cheque (>25k), ACH (>15k), Cross-border, Wire.", tbl_cell_style),
                ],
                [
                    Paragraph("<b>Payment_currency</b>", tbl_cell_bold),
                    Paragraph("String", tbl_cell_style),
                    Paragraph("Rules 5.1, 5.2, 5.3", tbl_cell_style),
                    Paragraph("Originating currency code. Must not be null; mismatch triggers FX review.", tbl_cell_style),
                ],
                [
                    Paragraph("<b>Received_currency</b>", tbl_cell_bold),
                    Paragraph("String", tbl_cell_style),
                    Paragraph("Rules 5.1, 5.2, 5.4", tbl_cell_style),
                    Paragraph("Settlement currency code. Must not be null; conversion >5k requires FX register log.", tbl_cell_style),
                ],
                [
                    Paragraph("<b>Sender_bank_location</b>", tbl_cell_bold),
                    Paragraph("String", tbl_cell_style),
                    Paragraph("Rules 6.1, 6.2, 6.4", tbl_cell_style),
                    Paragraph("Originating bank jurisdiction. High-risk locations (Nigeria, Albania) trigger EDD.", tbl_cell_style),
                ],
                [
                    Paragraph("<b>Receiver_bank_location</b>", tbl_cell_bold),
                    Paragraph("String", tbl_cell_style),
                    Paragraph("Rules 6.3, 6.4", tbl_cell_style),
                    Paragraph("Beneficiary bank jurisdiction. Subject to cross-border screening & analyst review.", tbl_cell_style),
                ],
                [
                    Paragraph("<b>Is_laundering</b>", tbl_cell_bold),
                    Paragraph("Integer (0/1)", tbl_cell_style),
                    Paragraph("Rule 7.1", tbl_cell_style),
                    Paragraph("Binary ground-truth suspicious flag. Value 1 triggers immediate transaction block.", tbl_cell_style),
                ],
                [
                    Paragraph("<b>Laundering_type</b>", tbl_cell_bold),
                    Paragraph("String", tbl_cell_style),
                    Paragraph("Rules 7.2, 7.3, 7.4", tbl_cell_style),
                    Paragraph("Typologies: Smurfing, Structuring, Scatter-Gather, Layered Fan-In/Fan-Out.", tbl_cell_style),
                ],
                [
                    Paragraph("<b>Date</b>", tbl_cell_bold),
                    Paragraph("Date", tbl_cell_style),
                    Paragraph("Rule 8.1", tbl_cell_style),
                    Paragraph("Transaction execution date. Mandatory for chronological audit trail; non-null.", tbl_cell_style),
                ],
                [
                    Paragraph("<b>Time</b>", tbl_cell_bold),
                    Paragraph("Time", tbl_cell_style),
                    Paragraph("Rules 8.2, 8.3", tbl_cell_style),
                    Paragraph("Execution timestamp. After-hours processing (<06:00, >22:00) with Amount > 20k flagged.", tbl_cell_style),
                ],
            ]
            fields_table = Table(fields_table_data, colWidths=[1.4 * inch, 0.8 * inch, 1.6 * inch, 3.2 * inch])
            fields_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), navy_mid),
                ("BOX", (0, 0), (-1, -1), 0.75, gray_border),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, gray_border),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, gray_bg]),
            ]))
            story.append(Spacer(1, 4))
            story.append(fields_table)
            story.append(Spacer(1, 8))
            continue

        # Standard Section Heading (Sections 1-10)
        story.append(Paragraph(h_text, sec_header_style))
        story.append(HRFlowable(
            width="100%", thickness=1, color=colors.HexColor("#E2E8F0"),
            spaceBefore=2, spaceAfter=6
        ))

        # Section 9: Severity Classification with Matrix Table
        if h_text.startswith("9."):
            for item in sec["items"]:
                if item["type"] == "text":
                    story.append(Paragraph(item["text"], intro_style))
                else:
                    r_text = item["text"]
                    m = re.match(r"^(\d+\.\d+)\s+(.*)$", r_text)
                    if m:
                        story.append(Paragraph(f"<b>{m.group(1)}</b>&nbsp;&nbsp;{m.group(2)}", rule_style))
                    else:
                        story.append(Paragraph(r_text, rule_style))

            matrix_data = [
                [
                    Paragraph("Severity Level", tbl_header_style),
                    Paragraph("Qualifying Policy Conditions & Triggers", tbl_header_style),
                    Paragraph("Mandatory Regulatory Action", tbl_header_style),
                ],
                [
                    Paragraph("<b>HIGH</b>", ParagraphStyle("RedB", parent=tbl_cell_bold, textColor=accent_red)),
                    Paragraph(
                        "&bull;&nbsp;Is_laundering == 1<br/>"
                        "&bull;&nbsp;Missing Sender or Receiver Account (Rules 3.1, 3.2)<br/>"
                        "&bull;&nbsp;Amount > 100,000 (Large Value Transfer, Rule 2.3)<br/>"
                        "&bull;&nbsp;Sanctioned jurisdiction transactions (Rule 6.5)",
                        tbl_cell_style
                    ),
                    Paragraph(
                        "Immediate processing block. Mandatory escalation to FIU & Chief Compliance Officer within 24 hours.",
                        tbl_cell_style
                    ),
                ],
                [
                    Paragraph("<b>MEDIUM</b>", ParagraphStyle("AmberB", parent=tbl_cell_bold, textColor=accent_amber)),
                    Paragraph(
                        "&bull;&nbsp;Amount > 10,000 regulatory review threshold (Rule 2.1)<br/>"
                        "&bull;&nbsp;Currency conversion mismatch with Amount > 5,000 (Rule 5.2)<br/>"
                        "&bull;&nbsp;Cross-border payment screening required (Rule 4.1)<br/>"
                        "&bull;&nbsp;High-risk jurisdiction counterparty (Nigeria/Albania, Rules 6.1-6.3)",
                        tbl_cell_style
                    ),
                    Paragraph(
                        "Mandatory compliance team review before settlement. Documented justification in FX/risk register.",
                        tbl_cell_style
                    ),
                ],
                [
                    Paragraph("<b>LOW</b>", ParagraphStyle("GreenB", parent=tbl_cell_bold, textColor=accent_green)),
                    Paragraph(
                        "&bull;&nbsp;Micro-transactions below 100 (Rule 2.4)<br/>"
                        "&bull;&nbsp;Non-critical temporal flags (after-hours moderate amounts)<br/>"
                        "&bull;&nbsp;Non-critical field data quality/formatting anomalies",
                        tbl_cell_style
                    ),
                    Paragraph(
                        "Routed to monitoring queue. Logged in compliance database for trend analysis; processing permitted.",
                        tbl_cell_style
                    ),
                ],
            ]
            matrix_table = Table(matrix_data, colWidths=[1.1 * inch, 3.6 * inch, 2.3 * inch])
            matrix_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), navy_mid),
                ("BOX", (0, 0), (-1, -1), 0.75, gray_border),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, gray_border),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, gray_bg]),
            ]))
            story.append(Spacer(1, 4))
            story.append(matrix_table)
            story.append(Spacer(1, 8))
            continue

        # Standard Sections (1-8, 10)
        for item in sec["items"]:
            if item["type"] == "text":
                story.append(Paragraph(item["text"], intro_style))
            elif item["type"] == "rule":
                r_text = item["text"]
                # Match e.g. '2.1 Any transaction...'
                m = re.match(r"^(\d+\.\d+)\s+(.*)$", r_text)
                if m:
                    rule_num = m.group(1)
                    rule_body = m.group(2)
                    rule_p = Paragraph(f"<b>{rule_num}</b>&nbsp;&nbsp;{rule_body}", rule_style)
                else:
                    rule_p = Paragraph(r_text, rule_style)
                story.append(rule_p)

        story.append(Spacer(1, 6))

    # Build document with NumberedCanvas
    doc.build(story, canvasmaker=NumberedCanvas)
    return output_pdf_path


# ============================================================================
# CSV GENERATION
# ============================================================================

def load_laundering_samples(
    patterns_path: str,
    target_count: int = 150,
    seed: int = 42
) -> List[List[str]]:
    """Sample laundering transactions across all typologies from patterns file."""
    random.seed(seed)
    patterns_by_type: Dict[str, List[List[str]]] = {}
    current_p: Optional[str] = None

    with open(patterns_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("BEGIN LAUNDERING ATTEMPT - "):
                ptype = line.replace("BEGIN LAUNDERING ATTEMPT - ", "").split(":")[0].strip()
                current_p = ptype
                if current_p not in patterns_by_type:
                    patterns_by_type[current_p] = []
            elif line.startswith("END LAUNDERING ATTEMPT"):
                current_p = None
            elif current_p:
                parts = line.split(",")
                if len(parts) == 11 and parts[10].strip() == "1":
                    patterns_by_type[current_p].append(parts)

    all_types = list(patterns_by_type.keys())
    sampled_laundering: List[List[str]] = []
    base_per_type = target_count // len(all_types)
    remainder = target_count % len(all_types)

    for i, ptype in enumerate(all_types):
        p_rows = patterns_by_type[ptype]
        quota = base_per_type + (1 if i < remainder else 0)
        sample = random.sample(p_rows, min(quota, len(p_rows)))
        sampled_laundering.extend(sample)

    # In case any shortfall, fill from remaining
    if len(sampled_laundering) < target_count:
        seen = {tuple(r) for r in sampled_laundering}
        all_pool = [r for rows in patterns_by_type.values() for r in rows if tuple(r) not in seen]
        needed = target_count - len(sampled_laundering)
        sampled_laundering.extend(random.sample(all_pool, min(needed, len(all_pool))))

    return sampled_laundering[:target_count]


def stream_stratified_non_laundering(
    trans_path: str,
    target_count: int = 850,
    exclude_tuples: Optional[set] = None,
    seed: int = 42
) -> List[List[str]]:
    """Stream HI-Small_Trans.csv and stratify 850 representative non-laundering rows."""
    random.seed(seed)
    if exclude_tuples is None:
        exclude_tuples = set()

    # Quotas designed to provide rich coverage for all 12 evaluable rules
    quotas = {
        "fx_mismatch_gt_5k": 40,      # Rule 5.2
        "fx_mismatch_lte_5k": 40,     # Rule 5.1
        "cash_gt_7500": 35,           # Rule 4.2
        "cheque_gt_25k": 35,          # Rule 4.3
        "ach_gt_15k": 45,             # Rule 4.4
        "amt_gt_100k": 55,            # Rule 2.3
        "amt_50k_100k": 55,           # Rule 2.2
        "amt_10k_50k": 75,            # Rule 2.1
        "amt_lt_100": 55,             # Rule 2.4
        "after_hours_gt_20k": 55,     # Rule 8.3
        "self_txns": 80,              # Rule 3.3
        "cash_normal": 30,            # Payment diversity (Cash <= 7.5k)
        "cheque_normal": 30,          # Payment diversity (Cheque <= 25k)
        "wire_txns": 45,              # Payment diversity (Wire)
        "credit_card_txns": 45,       # Payment diversity (Credit Card)
        "clean_standard": 130,        # Fully compliant baseline transactions
    }

    collected: Dict[str, List[List[str]]] = {k: [] for k in quotas}
    seen = set(exclude_tuples)

    with open(trans_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)

        for i, row in enumerate(reader):
            if len(row) < 11:
                continue
            if row[10].strip() == "1":
                continue  # only non-laundering

            tup = tuple(row)
            if tup in seen:
                continue

            try:
                amt = float(row[7])
            except ValueError:
                continue

            ts = row[0]
            time_part = ts.split(" ")[1] if " " in ts else ""
            p_curr = row[8]
            r_curr = row[6]
            p_fmt = row[9]
            is_self = (row[1] == row[3] and row[2] == row[4])
            is_business_hours = ("06:00" <= time_part <= "22:00")

            # Stratification routing
            if p_curr != r_curr and amt > 5000 and len(collected["fx_mismatch_gt_5k"]) < quotas["fx_mismatch_gt_5k"]:
                collected["fx_mismatch_gt_5k"].append(row)
                seen.add(tup)
            elif p_curr != r_curr and amt <= 5000 and len(collected["fx_mismatch_lte_5k"]) < quotas["fx_mismatch_lte_5k"]:
                collected["fx_mismatch_lte_5k"].append(row)
                seen.add(tup)
            elif p_fmt == "Cash" and amt > 7500 and len(collected["cash_gt_7500"]) < quotas["cash_gt_7500"]:
                collected["cash_gt_7500"].append(row)
                seen.add(tup)
            elif p_fmt == "Cheque" and amt > 25000 and len(collected["cheque_gt_25k"]) < quotas["cheque_gt_25k"]:
                collected["cheque_gt_25k"].append(row)
                seen.add(tup)
            elif p_fmt == "ACH" and amt > 15000 and len(collected["ach_gt_15k"]) < quotas["ach_gt_15k"]:
                collected["ach_gt_15k"].append(row)
                seen.add(tup)
            elif p_fmt == "Cash" and amt <= 7500 and len(collected["cash_normal"]) < quotas["cash_normal"]:
                collected["cash_normal"].append(row)
                seen.add(tup)
            elif p_fmt == "Cheque" and amt <= 25000 and len(collected["cheque_normal"]) < quotas["cheque_normal"]:
                collected["cheque_normal"].append(row)
                seen.add(tup)
            elif p_fmt == "Wire" and len(collected["wire_txns"]) < quotas["wire_txns"]:
                collected["wire_txns"].append(row)
                seen.add(tup)
            elif p_fmt == "Credit Card" and len(collected["credit_card_txns"]) < quotas["credit_card_txns"]:
                collected["credit_card_txns"].append(row)
                seen.add(tup)
            elif amt > 100000 and len(collected["amt_gt_100k"]) < quotas["amt_gt_100k"]:
                collected["amt_gt_100k"].append(row)
                seen.add(tup)
            elif 50000 < amt <= 100000 and len(collected["amt_50k_100k"]) < quotas["amt_50k_100k"]:
                collected["amt_50k_100k"].append(row)
                seen.add(tup)
            elif 10000 < amt <= 50000 and len(collected["amt_10k_50k"]) < quotas["amt_10k_50k"]:
                collected["amt_10k_50k"].append(row)
                seen.add(tup)
            elif amt < 100 and len(collected["amt_lt_100"]) < quotas["amt_lt_100"]:
                collected["amt_lt_100"].append(row)
                seen.add(tup)
            elif (time_part < "06:00" or time_part > "22:00") and amt > 20000 and len(collected["after_hours_gt_20k"]) < quotas["after_hours_gt_20k"]:
                collected["after_hours_gt_20k"].append(row)
                seen.add(tup)
            elif is_self and len(collected["self_txns"]) < quotas["self_txns"]:
                collected["self_txns"].append(row)
                seen.add(tup)
            elif not is_self and is_business_hours and 100 <= amt <= 10000 and p_curr == r_curr and len(collected["clean_standard"]) < quotas["clean_standard"]:
                collected["clean_standard"].append(row)
                seen.add(tup)

            # Check if all quotas satisfied
            if all(len(collected[k]) >= quotas[k] for k in quotas):
                break

    all_non_laundering = [row for rows in collected.values() for row in rows]
    return all_non_laundering[:target_count]


def generate_aml_transactions_csv(
    output_csv_path: str,
    patterns_path: Optional[str] = None,
    trans_path: Optional[str] = None,
    target_rows: int = 1000,
    laundering_ratio: float = 0.15,
    seed: int = 42
) -> str:
    """Generate normalized, stratified aml_transactions_1000.csv."""
    p_path = find_patterns_file(patterns_path)
    t_path = find_transactions_file(trans_path)

    laundering_target = int(target_rows * laundering_ratio)
    non_laundering_target = target_rows - laundering_target

    # Sample laundering rows
    laundering_rows = load_laundering_samples(p_path, target_count=laundering_target, seed=seed)
    laundering_tuples = {tuple(r) for r in laundering_rows}

    # Sample non-laundering rows
    non_laundering_rows = stream_stratified_non_laundering(
        t_path, target_count=non_laundering_target, exclude_tuples=laundering_tuples, seed=seed
    )

    all_rows = laundering_rows + non_laundering_rows

    # Sort deterministically by timestamp for chronological realism
    all_rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4]))

    # Disambiguated 11-column header
    normalized_header = [
        "Timestamp",
        "From Bank",
        "Sender Account",
        "To Bank",
        "Receiver Account",
        "Amount Received",
        "Receiving Currency",
        "Amount Paid",
        "Payment Currency",
        "Payment Format",
        "Is Laundering",
    ]

    os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
    with open(output_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(normalized_header)
        for r in all_rows:
            writer.writerow(r)

    return output_csv_path


# ============================================================================
# EVALUATION & AUDIT METRICS
# ============================================================================

def audit_aml_dataset(csv_path: str) -> Dict[str, Any]:
    """Compute detailed rule coverage and distribution metrics on generated CSV."""
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    total_rows = len(rows)
    laundering_count = 0
    non_laundering_count = 0

    formats_count: Dict[str, int] = {}
    currencies_count: Dict[str, int] = {}

    # Rule counters
    rule_counts = {
        "Rule 2.1 (Amount > 10k)": 0,
        "Rule 2.2 (Amount > 50k)": 0,
        "Rule 2.3 (Amount > 100k)": 0,
        "Rule 2.4 (Amount < 100)": 0,
        "Rule 2.5 (Amount is null or 0)": 0,
        "Rule 3.3 (Self-transaction)": 0,
        "Rule 4.2 (Cash > 7.5k)": 0,
        "Rule 4.3 (Cheque > 25k)": 0,
        "Rule 4.4 (ACH > 15k)": 0,
        "Rule 5.1 (Currency mismatch)": 0,
        "Rule 5.2 (Currency mismatch & Amount > 5k)": 0,
        "Rule 7.1 (Is_laundering == 1)": 0,
        "Rule 8.3 (After-hours & Amount > 20k)": 0,
    }

    high_severity_count = 0
    medium_severity_count = 0
    low_severity_count = 0
    fully_compliant_count = 0

    for r in rows:
        ts, from_b, s_acc, to_b, r_acc, amt_rec, r_curr, amt_paid, p_curr, p_fmt, is_laund = r
        amt = float(amt_paid)
        is_laund_int = int(is_laund)

        if is_laund_int == 1:
            laundering_count += 1
        else:
            non_laundering_count += 1

        formats_count[p_fmt] = formats_count.get(p_fmt, 0) + 1
        currencies_count[p_curr] = currencies_count.get(p_curr, 0) + 1

        time_part = ts.split(" ")[1] if " " in ts else ""
        is_after_hours = (time_part < "06:00" or time_part > "22:00")
        is_self = (from_b == to_b and s_acc == r_acc)
        is_fx = (p_curr != r_curr)

        # Rule evaluation
        row_violations = []

        if is_laund_int == 1:
            rule_counts["Rule 7.1 (Is_laundering == 1)"] += 1
            row_violations.append(("Rule 7.1", "HIGH"))

        if amt > 100000:
            rule_counts["Rule 2.3 (Amount > 100k)"] += 1
            row_violations.append(("Rule 2.3", "HIGH"))

        if amt > 50000:
            rule_counts["Rule 2.2 (Amount > 50k)"] += 1
            row_violations.append(("Rule 2.2", "MEDIUM"))

        if amt > 10000:
            rule_counts["Rule 2.1 (Amount > 10k)"] += 1
            row_violations.append(("Rule 2.1", "MEDIUM"))

        if amt < 100:
            rule_counts["Rule 2.4 (Amount < 100)"] += 1
            row_violations.append(("Rule 2.4", "LOW"))

        if amt == 0:
            rule_counts["Rule 2.5 (Amount is null or 0)"] += 1
            row_violations.append(("Rule 2.5", "HIGH"))

        if is_self:
            rule_counts["Rule 3.3 (Self-transaction)"] += 1
            row_violations.append(("Rule 3.3", "MEDIUM"))

        if p_fmt == "Cash" and amt > 7500:
            rule_counts["Rule 4.2 (Cash > 7.5k)"] += 1
            row_violations.append(("Rule 4.2", "HIGH"))

        if p_fmt == "Cheque" and amt > 25000:
            rule_counts["Rule 4.3 (Cheque > 25k)"] += 1
            row_violations.append(("Rule 4.3", "MEDIUM"))

        if p_fmt == "ACH" and amt > 15000:
            rule_counts["Rule 4.4 (ACH > 15k)"] += 1
            row_violations.append(("Rule 4.4", "MEDIUM"))

        if is_fx:
            rule_counts["Rule 5.1 (Currency mismatch)"] += 1
            if amt > 5000:
                rule_counts["Rule 5.2 (Currency mismatch & Amount > 5k)"] += 1
                row_violations.append(("Rule 5.2", "MEDIUM"))
            else:
                row_violations.append(("Rule 5.1", "LOW"))

        if is_after_hours and amt > 20000:
            rule_counts["Rule 8.3 (After-hours & Amount > 20k)"] += 1
            row_violations.append(("Rule 8.3", "LOW"))

        # Severity triage
        if any(sev == "HIGH" for _, sev in row_violations):
            high_severity_count += 1
        elif any(sev == "MEDIUM" for _, sev in row_violations):
            medium_severity_count += 1
        elif any(sev == "LOW" for _, sev in row_violations):
            low_severity_count += 1
        else:
            fully_compliant_count += 1

    return {
        "total_rows": total_rows,
        "laundering_count": laundering_count,
        "non_laundering_count": non_laundering_count,
        "formats_count": formats_count,
        "currencies_count": currencies_count,
        "rule_counts": rule_counts,
        "severity_summary": {
            "HIGH": high_severity_count,
            "MEDIUM": medium_severity_count,
            "LOW": low_severity_count,
            "COMPLIANT": fully_compliant_count,
        },
    }


def main():
    """Main execution entrypoint with CLI argument support."""
    repo_root = Path(__file__).resolve().parents[4]
    default_policy_json = str(repo_root / "backend" / "rag_index" / "saml_aml_compliance_policy.json")
    default_output_pdf = str(repo_root / "uploads" / "AML_Transaction_Compliance_Policy_2025.pdf")
    default_output_csv = str(repo_root / "uploads" / "aml_transactions_1000.csv")

    parser = argparse.ArgumentParser(
        description="DPC — AML Artifact Builder (Policy PDF & Stratified 1,000-Row Dataset)"
    )
    parser.add_argument(
        "--policy-json",
        default=default_policy_json,
        help="Path to saml_aml_compliance_policy.json source",
    )
    parser.add_argument(
        "--output-pdf",
        default=default_output_pdf,
        help="Destination path for generated policy PDF",
    )
    parser.add_argument(
        "--output-csv",
        default=default_output_csv,
        help="Destination path for generated stratified transactions CSV",
    )
    parser.add_argument(
        "--patterns-file",
        default=None,
        help="Explicit path to HI-Small_Patterns.txt",
    )
    parser.add_argument(
        "--trans-file",
        default=None,
        help="Explicit path to HI-Small_Trans.csv",
    )
    parser.add_argument(
        "--target-rows",
        type=int,
        default=1000,
        help="Target total row count for output CSV (default: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic sampling (default: 42)",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("DPC — AML ARTIFACT BUILDER (POLICY PDF & STRATIFIED DATASET)")
    print("=" * 70)

    # 1. Generate PDF
    print(f"\n[1/3] Generating Compliance Policy PDF from {args.policy_json}...")
    pdf_path = generate_aml_policy_pdf(args.policy_json, args.output_pdf)
    pdf_hash = get_sha256(pdf_path)
    pdf_size = os.path.getsize(pdf_path)
    print(f"  -> Generated: {pdf_path}")
    print(f"  -> File Size: {pdf_size:,} bytes")
    print(f"  -> SHA256:    {pdf_hash}")

    # 2. Generate CSV
    print(f"\n[2/3] Generating Stratified {args.target_rows:,}-Row AML Transaction Dataset...")
    csv_path = generate_aml_transactions_csv(
        output_csv_path=args.output_csv,
        patterns_path=args.patterns_file,
        trans_path=args.trans_file,
        target_rows=args.target_rows,
        seed=args.seed,
    )
    csv_hash = get_sha256(csv_path)
    csv_size = os.path.getsize(csv_path)
    print(f"  -> Generated: {csv_path}")
    print(f"  -> File Size: {csv_size:,} bytes")
    print(f"  -> SHA256:    {csv_hash}")

    # 3. Audit & Coverage Verification
    print(f"\n[3/3] Auditing Rule Coverage and Distributions...")
    metrics = audit_aml_dataset(csv_path)
    print(f"  Total records:           {metrics['total_rows']:,}")
    print(f"  Laundering records:      {metrics['laundering_count']} ({metrics['laundering_count']/metrics['total_rows']*100:.1f}%)")
    print(f"  Non-laundering records:  {metrics['non_laundering_count']} ({metrics['non_laundering_count']/metrics['total_rows']*100:.1f}%)")

    print("\n  Severity Classification Breakdown:")
    for sev, count in metrics["severity_summary"].items():
        pct = count / metrics["total_rows"] * 100
        print(f"    {sev:<10}: {count:>4} ({pct:>5.1f}%)")

    print("\n  Policy Rule Coverage Breakdown:")
    for rule, count in metrics["rule_counts"].items():
        print(f"    {rule:<45}: {count:>4} records")

    print("\n  Payment Formats Distribution:")
    for p_fmt, count in sorted(metrics["formats_count"].items(), key=lambda x: -x[1]):
        print(f"    {p_fmt:<20}: {count:>4}")

    print("\nArtifact Generation Completed Successfully.")


if __name__ == "__main__":
    main()
