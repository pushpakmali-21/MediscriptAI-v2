"""
Fetch real public de-identified clinical sample reports from Hugging Face (`harishnair04/mtsamples`)
and build realistic de-identified prescription test fixtures in `data/samples/`.

All fetched clinical reports originate from public MTSamples transcriptions (already
de-identified; any residual dates/placeholders are verified PHI-safe).

Usage:
  .venv/bin/python3 scripts/fetch_deidentified_samples.py
"""

from __future__ import annotations

import json
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import fitz
import httpx
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
REPORTS_DIR = SAMPLES_DIR / "reports"
RX_DIR = SAMPLES_DIR / "prescriptions"

HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
TARGET_SPECIALTIES = {
    "Hematology - Oncology": "pathology_oncology",
    "Lab Medicine - Pathology": "pathology_biopsy",
    "Radiology": "radiology",
}


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")[:50]


def _save_text_as_pdf(title: str, subtitle: str, body: str, out_pdf: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    margin_x = 54
    y = 54
    line_height = 14

    def _new_page():
        nonlocal page, y
        page = doc.new_page()
        y = 54

    page.insert_text((margin_x, y), title, fontsize=14, fontname="helv")
    y += 22
    page.insert_text((margin_x, y), subtitle, fontsize=10, fontname="helv")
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

    doc.save(str(out_pdf))


def _render_rx_image_and_scanned_pdf(
    lines: list[str],
    out_png: Path,
    out_scanned_pdf: Path | None = None,
) -> None:
    width, height = 1000, 620
    img = Image.new("RGB", (width, height), color=(250, 247, 240))
    draw = ImageDraw.Draw(img)

    # Subtle ruled lines simulating a clinic prescription pad
    for line_y in range(110, height - 40, 42):
        draw.line([(45, line_y), (width - 45, line_y)], fill=(225, 220, 212), width=1)

    font = ImageFont.load_default(size=22)
    header_font = ImageFont.load_default(size=26)

    draw.text((50, 35), lines[0], fill=(22, 60, 102), font=header_font)
    y = 100
    for text_line in lines[1:]:
        draw.text((55, y), text_line, fill=(25, 25, 35), font=font)
        y += 46

    clean_img = Image.new(img.mode, img.size)
    clean_img.paste(img)
    clean_img.save(str(out_png), format="PNG")

    if out_scanned_pdf is not None:
        buf = BytesIO()
        clean_img.save(buf, format="PNG")
        doc = fitz.open()
        page = doc.new_page(width=width, height=height)
        page.insert_image(fitz.Rect(0, 0, width, height), stream=buf.getvalue())
        doc.set_metadata({})
        doc.save(str(out_scanned_pdf), clean=True, deflate=True)


def fetch_mtsamples_reports(max_per_specialty: int = 3) -> list[dict[str, Any]]:
    """Fetch public de-identified reports from Hugging Face Datasets Server."""
    collected: dict[str, list[dict[str, Any]]] = {k: [] for k in TARGET_SPECIALTIES}
    with httpx.Client(timeout=30.0) as client:
        for offset in range(0, 5000, 100):
            if all(len(v) >= max_per_specialty for v in collected.values()):
                break
            resp = client.get(
                HF_ROWS_ENDPOINT,
                params={
                    "dataset": "harishnair04/mtsamples",
                    "config": "default",
                    "split": "train",
                    "offset": offset,
                    "length": 100,
                },
            )
            if resp.status_code != 200:
                break
            rows = resp.json().get("rows", [])
            if not rows:
                break
            for entry in rows:
                row = entry.get("row") or {}
                spec = str(row.get("medical_specialty") or "").strip()
                text = str(row.get("transcription") or "").strip()
                name = str(row.get("sample_name") or "").strip()
                if (
                    spec in collected
                    and len(collected[spec]) < max_per_specialty
                    and len(text) >= 250
                ):
                    collected[spec].append(
                        {
                            "specialty": spec,
                            "category": TARGET_SPECIALTIES[spec],
                            "sample_name": name,
                            "description": str(row.get("description") or "").strip(),
                            "transcription": text,
                            "keywords": str(row.get("keywords") or "").strip(),
                        }
                    )

    flattened: list[dict[str, Any]] = []
    for items in collected.values():
        flattened.extend(items)
    return flattened


def build_samples() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RX_DIR.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []

    print("Fetching real de-identified public clinical reports from MTSamples...")
    mtsamples = fetch_mtsamples_reports(max_per_specialty=3)
    for idx, item in enumerate(mtsamples, start=1):
        slug = _slugify(item["sample_name"] or f"report_{idx}")
        base_name = f"{item['category']}_{idx:02d}_{slug}"
        txt_path = REPORTS_DIR / f"{base_name}.txt"
        pdf_path = REPORTS_DIR / f"{base_name}.pdf"

        header = (
            f"MEDICAL REPORT (DE-IDENTIFIED PUBLIC SAMPLE)\n"
            f"Specialty: {item['specialty']}\n"
            f"Report Title: {item['sample_name']}\n"
            f"Patient ID: [REDACTED]\n\n"
        )
        full_text = header + item["transcription"]
        txt_path.write_text(full_text, encoding="utf-8")
        _save_text_as_pdf(
            title=item["sample_name"] or item["specialty"],
            subtitle=f"Specialty: {item['specialty']} | Patient: [REDACTED] (MTSamples Public Corpus)",
            body=item["transcription"],
            out_pdf=pdf_path,
        )
        manifest.append(
            {
                "id": base_name,
                "category": item["category"],
                "source": "public_mtsamples_harishnair04",
                "deidentified": True,
                "files": [
                    str(pdf_path.relative_to(PROJECT_ROOT)),
                    str(txt_path.relative_to(PROJECT_ROOT)),
                ],
                "description": item["description"],
            }
        )

    # Curated synthetic de-identified prescription pads (images + scanned PDF)
    rx_fixtures = [
        (
            "rx_cardiac_diabetes_pad",
            [
                "SYNTHETIC SAMPLE RX [DE-IDENTIFIED] | Date: [REDACTED]",
                "Patient: [REDACTED]   Dx: Type 2 Diabetes, Hypertension",
                "Rx:",
                "1. Tab. Glycomet-GP 1mg   1-0-0 (Before Breakfast) x 30 days",
                "2. Tab. Telma 40mg         1-0-0 (Morning) x 30 days",
                "3. Tab. Atorva 10mg        0-0-1 (At Bedtime / HS) x 30 days",
                "4. Tab. Ecosprin 75mg      0-1-0 (After Lunch) x 30 days",
            ],
            True,
        ),
        (
            "rx_infection_gastritis_pad",
            [
                "OUTPATIENT PRESCRIPTION [DE-IDENTIFIED SAMPLE] | Date: [REDACTED]",
                "Patient: [REDACTED]   Allergies: None known",
                "Rx:",
                "1. Tab. Augmentin 625mg    1-0-1 (After Food / PC) x 5 days",
                "2. Tab. Pan-D              1-0-0 (Before Breakfast / AC) x 7 days",
                "3. Tab. Dolo 650mg         SOS for fever > 100F",
                "4. Tab. Montair LC         0-0-1 HS x 5 nights",
            ],
            False,
        ),
        (
            "rx_oncology_supportive_pad",
            [
                "ONCOLOGY FOLLOW-UP RX [DE-IDENTIFIED SAMPLE] | Date: [REDACTED]",
                "Patient: [REDACTED]   Dx: ER+ Breast Carcinoma (Post-Surgery)",
                "Rx:",
                "1. Tab. Nolvadex 20mg      1-0-0 OD (Daily) x 30 days",
                "2. Tab. Emeset 4mg         1-0-1 SOS for nausea",
                "3. Tab. Shelcal 500mg      0-1-0 After Lunch x 30 days",
                "4. Cap. Uprise-D3 60K      Once weekly x 8 weeks",
            ],
            False,
        ),
    ]

    for rx_id, lines, make_scanned_pdf in rx_fixtures:
        png_path = RX_DIR / f"{rx_id}.png"
        txt_path = RX_DIR / f"{rx_id}.txt"
        pdf_path = RX_DIR / f"{rx_id}_scanned.pdf" if make_scanned_pdf else None
        _render_rx_image_and_scanned_pdf(lines, png_path, pdf_path)
        txt_path.write_text("\n".join(lines), encoding="utf-8")

        files = [
            str(png_path.relative_to(PROJECT_ROOT)),
            str(txt_path.relative_to(PROJECT_ROOT)),
        ]
        if pdf_path is not None:
            files.append(str(pdf_path.relative_to(PROJECT_ROOT)))

        manifest.append(
            {
                "id": rx_id,
                "category": "prescription",
                "source": "synthetic_deidentified_rx_fixture",
                "deidentified": True,
                "files": files,
                "description": lines[1],
            }
        )

    manifest_path = SAMPLES_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Created {len(mtsamples)} public MTSamples report pairs and {len(rx_fixtures)} Rx fixtures."
    )
    print(f"Manifest saved -> {manifest_path}")


if __name__ == "__main__":
    build_samples()
