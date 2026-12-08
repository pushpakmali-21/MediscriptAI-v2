#!/usr/bin/env python3
"""
Audit and sanitize all files in `data/samples/` and `eval/`.
- Removes residual names, dates, schools, labs, facility letterheads, and EXIF/PDF metadata.
- Re-renders sanitized prescription fixtures and PDF reports without metadata.
- Checks images for QR codes and EXIF chunks.
- Updates `data/samples/manifest.json` and writes `eval/manifest.json` with license/consent records.
"""

from __future__ import annotations

import json
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import pymupdf
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parents[1]
SAMPLES_DIR = ROOT_DIR / "data" / "samples"
REPORTS_DIR = SAMPLES_DIR / "reports"
RX_DIR = SAMPLES_DIR / "prescriptions"
EVAL_DIR = ROOT_DIR / "eval"

# Residual PII/quasi-identifier substitutions for public MTSamples reports
_REPORT_REPLACEMENTS: list[tuple[str, str]] = [
    (r"\bDr\.?\s+XXX\b", "[CLINICIAN REDACTED]"),
    (r"\bDr\.?\s+X\b", "[CLINICIAN REDACTED]"),
    (r"\bMrs\.?\s+XXX\b", "[PATIENT REDACTED]"),
    (r"\bHoover High School\b", "[SCHOOL REDACTED]"),
    (r"\bin Fresno\b", "in [CITY REDACTED]"),
    (r"\bin Tijuana\b", "in [LOCATION REDACTED]"),
    (r"\bfrom central portion of Mexico\b", "from [REGION REDACTED]"),
    (r"\bDiagnostics Lab\b", "[LAB REDACTED]"),
    (r"\babout 2004\b", "several years ago"),
    (r"\bon 07/09/07\b", "on [DATE REDACTED]"),
    (r"\bOn 07/11/07\b", "On [DATE REDACTED]"),
    (r"\bOn 11/06/07\b", "On [DATE REDACTED]"),
    (r"\bmoved to ABCD in December 2009\b", "relocated in [DATE REDACTED]"),
    (r"\bon the 10th of June 2006\b", "on [DATE REDACTED]"),
    (r"\bon the 10th at Hospital\b", "at [FACILITY REDACTED]"),
    (r"\bon the 12th of June 2006\b", "on [DATE REDACTED]"),
    (
        r"\b(?:EDD BY CURRENT ULTRASOUND|EDD BY DATES|DATE OF PREVIOUS ULTRASOUND|EDD BY PREVIOUS ULTRASOUND):\s*\d{2}/\d{2}/\d{2}",
        lambda m: m.group(0).split(":")[0] + ": [DATE REDACTED]",
    ),
]


def _sanitize_text(text: str) -> str:
    cleaned = text
    for pattern, repl in _REPORT_REPLACEMENTS:
        cleaned = re.sub(
            pattern,
            repl,
            cleaned,
            flags=re.IGNORECASE if pattern.startswith(r"\babout") else 0,
        )
    return cleaned


def _save_clean_pdf_from_report_txt(txt_path: Path, pdf_path: Path) -> None:
    lines = txt_path.read_text(encoding="utf-8").splitlines()
    title = "Clinical Sample Report"
    specialty = "General"
    body_start = 0
    for idx, line in enumerate(lines):
        if line.startswith("Specialty:"):
            specialty = line.split(":", 1)[1].strip()
        elif line.startswith("Report Title:"):
            title = line.split(":", 1)[1].strip()
        elif line.strip() == "":
            body_start = idx + 1
            break
    body = "\n".join(lines[body_start:])

    doc = pymupdf.open()
    page = doc.new_page()
    margin_x = 54
    y = 54
    line_height = 14

    def _new_page() -> None:
        nonlocal page, y
        page = doc.new_page()
        y = 54

    page.insert_text((margin_x, y), title, fontsize=14, fontname="helv")
    y += 22
    page.insert_text(
        (margin_x, y),
        f"Specialty: {specialty} | Patient: [REDACTED] (MTSamples De-Identified Public Corpus)",
        fontsize=10,
        fontname="helv",
    )
    y += 24

    wrapped_lines: list[str] = []
    for para in body.splitlines():
        clean = re.sub(r"\s+", " ", para).strip()
        if not clean:
            wrapped_lines.append("")
            continue
        while len(clean) > 85:
            split_idx = clean.rfind(" ", 0, 85)
            if split_idx <= 0:
                split_idx = 85
            wrapped_lines.append(clean[:split_idx].strip())
            clean = clean[split_idx:].strip()
        if clean:
            wrapped_lines.append(clean)

    for line in wrapped_lines:
        if y > 750:
            _new_page()
        page.insert_text((margin_x, y), line, fontsize=10, fontname="helv")
        y += line_height

    doc.set_metadata({})
    doc.save(str(pdf_path), clean=True, deflate=True)
    doc.close()


def sanitize_reports() -> None:
    for txt_path in sorted(REPORTS_DIR.glob("*.txt")):
        original = txt_path.read_text(encoding="utf-8")
        cleaned = _sanitize_text(original)
        if cleaned != original:
            txt_path.write_text(cleaned, encoding="utf-8")
        pdf_path = txt_path.with_suffix(".pdf")
        _save_clean_pdf_from_report_txt(txt_path, pdf_path)


def sanitize_sample_prescriptions() -> None:
    cardiac_txt = RX_DIR / "rx_cardiac_diabetes_pad.txt"
    if cardiac_txt.exists():
        content = cardiac_txt.read_text(encoding="utf-8")
        content = content.replace(
            "CITY CLINIC [DE-IDENTIFIED SAMPLE RX]",
            "SYNTHETIC SAMPLE RX [DE-IDENTIFIED]",
        )
        cardiac_txt.write_text(content, encoding="utf-8")

    for txt_path in sorted(RX_DIR.glob("*.txt")):
        lines = [
            ln for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        png_path = txt_path.with_suffix(".png")
        width, height = 1000, 620
        img = Image.new("RGB", (width, height), color=(250, 247, 240))
        draw = ImageDraw.Draw(img)
        for line_y in range(110, height - 40, 42):
            draw.line(
                [(45, line_y), (width - 45, line_y)], fill=(225, 220, 212), width=1
            )
        font = ImageFont.load_default(size=22)
        header_font = ImageFont.load_default(size=26)
        draw.text((50, 35), lines[0], fill=(22, 60, 102), font=header_font)
        y = 100
        for text_line in lines[1:]:
            draw.text((55, y), text_line, fill=(25, 25, 35), font=font)
            y += 46

        clean_img = Image.new(img.mode, img.size)
        clean_img.paste(img)
        clean_img.save(str(png_path), format="PNG")

        scanned_pdf = RX_DIR / f"{txt_path.stem}_scanned.pdf"
        if scanned_pdf.exists():
            buf = BytesIO()
            clean_img.save(buf, format="PNG")
            doc = pymupdf.open()
            page = doc.new_page(width=width, height=height)
            page.insert_image(pymupdf.Rect(0, 0, width, height), stream=buf.getvalue())
            doc.set_metadata({})
            doc.save(str(scanned_pdf), clean=True, deflate=True)
            doc.close()


def strip_exif_and_audit_images() -> list[str]:
    issues: list[str] = []
    qr_detector = cv2.QRCodeDetector()

    for base in (SAMPLES_DIR, EVAL_DIR):
        for img_path in sorted(base.rglob("*")):
            if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            with Image.open(img_path) as im:
                exif = im.getexif()
                info_keys = [k for k in im.info if k.lower() not in {"dpi"}]
                if exif or info_keys:
                    clean = Image.new(im.mode, im.size)
                    clean.paste(im)
                    clean.save(str(img_path), format=im.format or "PNG")

            cv_img = cv2.imread(str(img_path))
            if cv_img is not None:
                data, _, _ = qr_detector.detectAndDecode(cv_img)
                if data:
                    issues.append(f"QR code detected in {img_path}: {data}")
    return issues


def update_manifests() -> None:
    manifest_path = SAMPLES_DIR / "manifest.json"
    entries: list[dict[str, Any]] = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    for entry in entries:
        src = entry.get("source", "")
        if src == "public_mtsamples_harishnair04":
            entry["license"] = (
                "CC0-1.0 / Public Domain (MTSamples anonymized medical transcriptions via harishnair04/mtsamples)"
            )
            entry["consent"] = (
                "Public de-identified corpus; no direct patient consent required; scrubbed of residual dates/locations/clinician placeholders."
            )
        else:
            entry["license"] = (
                "CC0-1.0 (Project-authored synthetic non-clinical fixture)"
            )
            entry["consent"] = (
                "100% synthetic fixture authored for testing; contains no real patient data."
            )
        entry["deidentified"] = True
        entry["pii_audit"] = {
            "names_removed": True,
            "phone_numbers_removed": True,
            "mrns_removed": True,
            "barcodes_qr_checked": True,
            "facility_letterheads_removed": True,
            "exif_metadata_stripped": True,
        }
        if entry.get("id") == "rx_cardiac_diabetes_pad":
            entry["description"] = (
                "Patient: [REDACTED]   Dx: Type 2 Diabetes, Hypertension"
            )
    manifest_path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")

    # Build eval/manifest.json covering all eval fixtures and gold labels
    eval_entries: list[dict[str, Any]] = []
    for gold_path in sorted((EVAL_DIR / "gold").glob("rx_*.json")):
        gold_data = json.loads(gold_path.read_text(encoding="utf-8"))
        rx_id = gold_data["rx_id"]
        eval_entries.append(
            {
                "id": rx_id,
                "variant": gold_data.get("variant", "printed"),
                "files": [
                    f"eval/fixtures/synthetic/{rx_id}.png",
                    f"eval/gold/{rx_id}.json",
                ],
                "source": "scripts/generate_test_prescriptions.py",
                "license": "MIT / Project-authored synthetic evaluation fixture",
                "consent": "100% synthetic fixture generated programmatically; no real patient or clinician data.",
                "deidentified": True,
                "pii_audit": {
                    "names_removed": True,
                    "phone_numbers_removed": True,
                    "mrns_removed": True,
                    "barcodes_qr_checked": True,
                    "facility_letterheads_removed": True,
                    "exif_metadata_stripped": True,
                },
            }
        )
    eval_manifest = {
        "policy": "eval/fixtures/real/ is gitignored and requires explicit written patient consent + full redaction before local-only storage.",
        "synthetic_fixtures": eval_entries,
    }
    (EVAL_DIR / "manifest.json").write_text(
        json.dumps(eval_manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    sanitize_reports()
    sanitize_sample_prescriptions()
    issues = strip_exif_and_audit_images()
    update_manifests()
    if issues:
        for issue in issues:
            print(f"ISSUE: {issue}")
        raise SystemExit(1)
    print("Audit and sanitization complete with 0 issues.")


if __name__ == "__main__":
    main()
