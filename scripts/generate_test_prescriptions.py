#!/usr/bin/env python3
"""
MediScript-AI v2 — Synthetic Prescription Generator (Phase 0)

Generates prescription images with known ground truth for evaluation.
Uses Pillow to render text onto prescription-style templates.

Output:
  eval/fixtures/synthetic/rx_NNN.png   — rendered image
  eval/gold/rx_NNN.json                — ground truth label

Variants:
  - Printed (clean, standard font)
  - Handwritten-style (Caveat or similar cursive font)
  - Noisy/skewed (OpenCV augmentations applied to printed)

IMPORTANT: Handwriting-font prescriptions are NOT representative of
real doctor handwriting. Report metrics on synthetic vs. real sets
separately — never conflate them.

Usage:
  pip install Pillow numpy opencv-python-headless
  # Optional: install Caveat font from Google Fonts for handwritten style
  python scripts/generate_test_prescriptions.py
  python scripts/generate_test_prescriptions.py --count 30 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
SYNTHETIC_DIR = ROOT_DIR / "eval" / "fixtures" / "synthetic"
GOLD_DIR = ROOT_DIR / "eval" / "gold"

# Canvas settings
PAGE_WIDTH = 800
PAGE_HEIGHT = 1100
MARGIN_LEFT = 60
MARGIN_TOP = 80
LINE_HEIGHT = 32

# Font discovery — try system fonts, fall back to PIL default
_FONT_SEARCH_PATHS = [
    # macOS
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    # Windows
    "C:/Windows/Fonts/arial.ttf",
]

_HANDWRITING_FONT_PATHS = [
    # Caveat from Google Fonts (install manually)
    str(Path.home() / ".fonts" / "Caveat-Regular.ttf"),
    "/usr/share/fonts/truetype/caveat/Caveat-Regular.ttf",
    str(Path.home() / "Library" / "Fonts" / "Caveat-Regular.ttf"),
]


def _find_font(
    paths: list[str], size: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in paths:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Prescription data templates
# ---------------------------------------------------------------------------


@dataclass
class MedicationTemplate:
    brand_name: str
    generic_name: str
    strength: str
    form: str
    dosage_shorthand: str
    dosage_canonical: dict[str, Any]
    duration: str
    instructions: str = ""


@dataclass
class PrescriptionTemplate:
    rx_id: str
    doctor_header: str
    patient_line: str
    date_line: str
    diagnosis_lines: list[str]
    medications: list[MedicationTemplate]
    notes: str = ""
    variant: str = "printed"  # printed | handwritten | noisy


# A bank of realistic-looking prescriptions
MEDICATION_BANK: list[MedicationTemplate] = [
    MedicationTemplate(
        brand_name="Dolo 650",
        generic_name="Paracetamol",
        strength="650mg",
        form="Tab",
        dosage_shorthand="1-0-1",
        dosage_canonical={
            "morning": "1",
            "afternoon": None,
            "evening": None,
            "night": "1",
            "with_food": "after",
            "as_needed": False,
            "duration_days": 5,
        },
        duration="x 5 days",
        instructions="after food",
    ),
    MedicationTemplate(
        brand_name="Augmentin 625",
        generic_name="Amoxicillin and Clavulanate Potassium",
        strength="625mg",
        form="Tab",
        dosage_shorthand="1-0-1",
        dosage_canonical={
            "morning": "1",
            "afternoon": None,
            "evening": None,
            "night": "1",
            "with_food": "after",
            "as_needed": False,
            "duration_days": 7,
        },
        duration="x 7 days",
        instructions="after food",
    ),
    MedicationTemplate(
        brand_name="Pan 40",
        generic_name="Pantoprazole",
        strength="40mg",
        form="Tab",
        dosage_shorthand="OD",
        dosage_canonical={
            "morning": "1",
            "afternoon": None,
            "evening": None,
            "night": None,
            "with_food": "before",
            "as_needed": False,
            "duration_days": 14,
        },
        duration="x 2 weeks",
        instructions="before food",
    ),
    MedicationTemplate(
        brand_name="Azee 500",
        generic_name="Azithromycin",
        strength="500mg",
        form="Tab",
        dosage_shorthand="OD",
        dosage_canonical={
            "morning": "1",
            "afternoon": None,
            "evening": None,
            "night": None,
            "with_food": None,
            "as_needed": False,
            "duration_days": 3,
        },
        duration="x 3 days",
    ),
    MedicationTemplate(
        brand_name="Allegra 120",
        generic_name="Fexofenadine",
        strength="120mg",
        form="Tab",
        dosage_shorthand="OD",
        dosage_canonical={
            "morning": "1",
            "afternoon": None,
            "evening": None,
            "night": None,
            "with_food": None,
            "as_needed": False,
            "duration_days": 5,
        },
        duration="x 5 days",
    ),
    MedicationTemplate(
        brand_name="Crocin Advance",
        generic_name="Paracetamol",
        strength="500mg",
        form="Tab",
        dosage_shorthand="SOS",
        dosage_canonical={
            "morning": None,
            "afternoon": None,
            "evening": None,
            "night": None,
            "with_food": None,
            "as_needed": True,
            "duration_days": None,
        },
        duration="",
        instructions="if fever > 100F",
    ),
    MedicationTemplate(
        brand_name="Monocef 500",
        generic_name="Ceftriaxone",
        strength="500mg",
        form="Inj",
        dosage_shorthand="BD",
        dosage_canonical={
            "morning": "1",
            "afternoon": None,
            "evening": None,
            "night": "1",
            "with_food": None,
            "as_needed": False,
            "duration_days": 5,
        },
        duration="x 5 days",
        instructions="IV",
    ),
    MedicationTemplate(
        brand_name="Metformin",
        generic_name="Metformin",
        strength="500mg",
        form="Tab",
        dosage_shorthand="1-0-1",
        dosage_canonical={
            "morning": "1",
            "afternoon": None,
            "evening": None,
            "night": "1",
            "with_food": "after",
            "as_needed": False,
            "duration_days": None,
        },
        duration="continue",
        instructions="after food",
    ),
    MedicationTemplate(
        brand_name="Ecosprin 75",
        generic_name="Aspirin",
        strength="75mg",
        form="Tab",
        dosage_shorthand="OD",
        dosage_canonical={
            "morning": "1",
            "afternoon": None,
            "evening": None,
            "night": None,
            "with_food": "after",
            "as_needed": False,
            "duration_days": None,
        },
        duration="continue",
        instructions="after food",
    ),
    MedicationTemplate(
        brand_name="Shelcal 500",
        generic_name="Calcium Carbonate and Vitamin D3",
        strength="500mg",
        form="Tab",
        dosage_shorthand="OD",
        dosage_canonical={
            "morning": None,
            "afternoon": None,
            "evening": None,
            "night": "1",
            "with_food": "after",
            "as_needed": False,
            "duration_days": 30,
        },
        duration="x 1 month",
        instructions="at bedtime",
    ),
    MedicationTemplate(
        brand_name="Montair LC",
        generic_name="Montelukast and Levocetirizine",
        strength="10mg+5mg",
        form="Tab",
        dosage_shorthand="HS",
        dosage_canonical={
            "morning": None,
            "afternoon": None,
            "evening": None,
            "night": "1",
            "with_food": None,
            "as_needed": False,
            "duration_days": 14,
        },
        duration="x 2 weeks",
        instructions="at bedtime",
    ),
    MedicationTemplate(
        brand_name="Norflox TZ",
        generic_name="Norfloxacin and Tinidazole",
        strength="400mg+600mg",
        form="Tab",
        dosage_shorthand="BD",
        dosage_canonical={
            "morning": "1",
            "afternoon": None,
            "evening": None,
            "night": "1",
            "with_food": None,
            "as_needed": False,
            "duration_days": 5,
        },
        duration="x 5 days",
    ),
    MedicationTemplate(
        brand_name="Amoxicillin",
        generic_name="Amoxicillin",
        strength="250mg/5ml",
        form="Syr",
        dosage_shorthand="TDS",
        dosage_canonical={
            "morning": "1",
            "afternoon": "1",
            "evening": None,
            "night": "1",
            "with_food": "after",
            "as_needed": False,
            "duration_days": 5,
        },
        duration="x 5 days",
        instructions="5ml after food",
    ),
    MedicationTemplate(
        brand_name="Rantac 150",
        generic_name="Ranitidine",
        strength="150mg",
        form="Tab",
        dosage_shorthand="BD",
        dosage_canonical={
            "morning": "1",
            "afternoon": None,
            "evening": None,
            "night": "1",
            "with_food": "before",
            "as_needed": False,
            "duration_days": 7,
        },
        duration="x 7 days",
        instructions="before food",
    ),
    MedicationTemplate(
        brand_name="Combiflam",
        generic_name="Ibuprofen and Paracetamol",
        strength="400mg+325mg",
        form="Tab",
        dosage_shorthand="1-0-1",
        dosage_canonical={
            "morning": "1",
            "afternoon": None,
            "evening": None,
            "night": "1",
            "with_food": "after",
            "as_needed": False,
            "duration_days": 3,
        },
        duration="x 3 days",
        instructions="after food",
    ),
]

DOCTOR_HEADERS = [
    "SYNTHETIC PRESCRIPTION FIXTURE\n[FACILITY REDACTED]\n[CLINICIAN REDACTED]",
    "DE-IDENTIFIED TEST PRESCRIPTION\n[FACILITY REDACTED]\n[CLINICIAN REDACTED]",
    "SYNTHETIC RX SAMPLE (NON-CLINICAL)\n[FACILITY REDACTED]\n[CLINICIAN REDACTED]",
    "DE-IDENTIFIED SAMPLE PAD\n[FACILITY REDACTED]\n[CLINICIAN REDACTED]",
]

DIAGNOSIS_TEMPLATES = [
    ["Dx: Acute Pharyngitis"],
    ["Dx: Upper Respiratory Tract Infection"],
    ["Dx: Gastritis"],
    ["c/o fever, cough x 3 days", "Dx: URTI"],
    ["c/o body ache, headache", "Dx: Viral Fever"],
    ["k/c/o Type 2 Diabetes Mellitus", "Dx: T2DM follow-up"],
    ["c/o loose stools x 2 days", "Dx: Acute Gastroenteritis"],
    ["c/o allergic rhinitis", "Dx: Allergic Rhinitis"],
]


# ---------------------------------------------------------------------------
# Prescription composer
# ---------------------------------------------------------------------------


def compose_prescriptions(count: int, seed: int) -> list[PrescriptionTemplate]:
    rng = random.Random(seed)
    prescriptions: list[PrescriptionTemplate] = []

    for i in range(count):
        rx_id = f"rx_{i + 1:03d}"

        # Determine variant
        if i < int(count * 0.5):
            variant = "printed"
        elif i < int(count * 0.8):
            variant = "handwritten"
        else:
            variant = "noisy"

        n_meds = rng.randint(2, 5)
        meds = rng.sample(MEDICATION_BANK, min(n_meds, len(MEDICATION_BANK)))

        prescriptions.append(
            PrescriptionTemplate(
                rx_id=rx_id,
                doctor_header=rng.choice(DOCTOR_HEADERS),
                patient_line=f"Patient: [PATIENT REDACTED] / {'M' if rng.random() > 0.5 else 'F'} / Adult",
                date_line="Date: [DATE REDACTED]",
                diagnosis_lines=rng.choice(DIAGNOSIS_TEMPLATES),
                medications=meds,
                notes=rng.choice(
                    [
                        "",
                        "Review after 1 week",
                        "Blood test after 3 days",
                        "Follow up in 2 weeks",
                    ]
                ),
                variant=variant,
            )
        )

    return prescriptions


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_prescription(rx: PrescriptionTemplate) -> tuple[Image.Image, dict[str, Any]]:
    """Render a prescription to a PIL Image and return the gold-label dict."""

    is_handwritten = rx.variant == "handwritten"
    font_size = 20 if not is_handwritten else 22
    font_paths = _HANDWRITING_FONT_PATHS if is_handwritten else _FONT_SEARCH_PATHS
    font = _find_font(font_paths, font_size)
    font_small = _find_font(font_paths, font_size - 4)
    font_header = _find_font(font_paths, font_size + 2)

    # Create canvas (off-white for realism)
    img = Image.new("RGB", (PAGE_WIDTH, PAGE_HEIGHT), color=(252, 250, 245))
    draw = ImageDraw.Draw(img)

    y = MARGIN_TOP
    x = MARGIN_LEFT

    # Doctor header
    for line in rx.doctor_header.split("\n"):
        draw.text((x, y), line, fill=(30, 30, 80), font=font_header)
        y += LINE_HEIGHT

    y += 10
    # Separator
    draw.line([(x, y), (PAGE_WIDTH - MARGIN_LEFT, y)], fill=(180, 180, 180), width=1)
    y += 15

    # Patient + Date
    draw.text((x, y), rx.patient_line, fill=(40, 40, 40), font=font)
    draw.text((PAGE_WIDTH - 250, y), rx.date_line, fill=(40, 40, 40), font=font_small)
    y += LINE_HEIGHT + 5

    # Diagnosis
    for diag in rx.diagnosis_lines:
        draw.text((x, y), diag, fill=(40, 40, 40), font=font)
        y += LINE_HEIGHT

    y += 10
    # Rx symbol
    draw.text((x, y), "Rx", fill=(0, 0, 150), font=_find_font(_FONT_SEARCH_PATHS, 28))
    y += LINE_HEIGHT + 5

    # Medications
    med_lines_text: list[str] = []
    for idx, med in enumerate(rx.medications, 1):
        parts = [f"{idx}. {med.form}. {med.brand_name} {med.strength}"]
        parts.append(f"   {med.dosage_shorthand}")
        if med.duration:
            parts[-1] += f" {med.duration}"
        if med.instructions:
            parts[-1] += f" ({med.instructions})"

        for part in parts:
            draw.text((x + 20, y), part, fill=(30, 30, 30), font=font)
            med_lines_text.append(part.strip())
            y += LINE_HEIGHT

    y += 15
    # Notes
    if rx.notes:
        draw.text((x, y), rx.notes, fill=(80, 80, 80), font=font_small)
        y += LINE_HEIGHT

    # Signature placeholder
    y = PAGE_HEIGHT - 100
    draw.text(
        (PAGE_WIDTH - 240, y),
        "[SIGNATURE REDACTED]",
        fill=(150, 150, 150),
        font=font_small,
    )

    # Build rendered_lines: ALL text written onto the image in top-to-bottom
    # visual order.  This is the correct CER reference — "what did the OCR
    # engine have to read?" — as opposed to raw_text_lines which is only the
    # medication section and is used for extraction/field-accuracy evaluation.
    rendered_lines: list[str] = []
    for line in rx.doctor_header.split("\n"):
        rendered_lines.append(line.strip())
    rendered_lines.append(rx.patient_line.strip())
    rendered_lines.append(rx.date_line.strip())
    for diag in rx.diagnosis_lines:
        rendered_lines.append(diag.strip())
    rendered_lines.append("Rx")
    rendered_lines.extend(med_lines_text)
    if rx.notes:
        rendered_lines.append(rx.notes.strip())
    rendered_lines.append("[SIGNATURE REDACTED]")

    # Build gold label
    gold_label = {
        "rx_id": rx.rx_id,
        "variant": rx.variant,
        "medications": [],
        "diagnoses": [d for d in rx.diagnosis_lines],
        "general_notes": rx.notes,
        "raw_text_lines": med_lines_text,
        "rendered_lines": rendered_lines,
    }

    for med in rx.medications:
        gold_label["medications"].append(
            {
                "brand_name": med.brand_name,
                "generic_name": med.generic_name,
                "strength": med.strength,
                "form": med.form,
                "dosage_shorthand": med.dosage_shorthand,
                "dosage_canonical": med.dosage_canonical,
                "duration": med.duration,
                "instructions": med.instructions,
            }
        )

    return img, gold_label


def apply_noise(img: Image.Image, rng: random.Random) -> Image.Image:
    """Apply noise, slight skew, and blur to simulate a camera capture."""
    arr = np.array(img)

    # Gaussian noise
    noise = np.random.normal(0, 8, arr.shape).astype(np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Slight rotation (skew)
    angle = rng.uniform(-3, 3)
    h, w = arr.shape[:2]
    center = (w // 2, h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    arr = cv2.warpAffine(arr, rot_mat, (w, h), borderValue=(252, 250, 245))

    # Slight blur
    if rng.random() > 0.5:
        arr = cv2.GaussianBlur(arr, (3, 3), 0)

    # Random brightness shift
    shift = rng.randint(-15, 15)
    arr = np.clip(arr.astype(np.int16) + shift, 0, 255).astype(np.uint8)

    return Image.fromarray(arr)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic prescription test set"
    )
    parser.add_argument(
        "--count", type=int, default=25, help="Number of prescriptions to generate"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    args = parser.parse_args()

    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    GOLD_DIR.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    prescriptions = compose_prescriptions(args.count, args.seed)

    print(f"Generating {len(prescriptions)} synthetic prescriptions...")
    variant_counts: dict[str, int] = {}

    for rx in prescriptions:
        img, gold_label = render_prescription(rx)

        # Apply augmentations for noisy variant
        if rx.variant == "noisy":
            img = apply_noise(img, rng)

        # Save image with stripped metadata/EXIF
        img_path = SYNTHETIC_DIR / f"{rx.rx_id}.png"
        clean_img = Image.new(img.mode, img.size)
        clean_img.paste(img)
        clean_img.save(str(img_path), "PNG")

        # Save gold label
        gold_path = GOLD_DIR / f"{rx.rx_id}.json"
        with open(gold_path, "w") as f:
            json.dump(gold_label, f, indent=2)

        variant_counts[rx.variant] = variant_counts.get(rx.variant, 0) + 1

    print(f"Generated {len(prescriptions)} prescriptions:")
    for variant, count in sorted(variant_counts.items()):
        print(f"  {variant}: {count}")
    print(f"Images:  {SYNTHETIC_DIR}/")
    print(f"Labels:  {GOLD_DIR}/")


if __name__ == "__main__":
    main()
