"""
Unit tests for eval_pipeline metric functions.

Tests:
  1. test_cer_matches_jiwer — our CER == jiwer.cer on 5 known pairs (after normalisation)
  2. test_wer_matches_jiwer — our WER == jiwer.wer on 5 known pairs
  3. test_cer_reference_fix — CER with rendered_lines ref < CER with med-lines-only ref
  4. test_field_match_normalization — brand name variations
  5. test_dosage_shorthand_extraction — shorthand extracted from various formats
  6. test_dosage_comparison_formats — dosage comparison handles shorthand vs full line

Usage:
    cd /Users/pushpakmali/Projects/MediscriptAI-v2
    python -m pytest scripts/tests/test_eval_metrics.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Add scripts directory to path so we can import from eval_pipeline
SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

from eval_pipeline import (
    _normalize_text_for_cer,
    character_error_rate,
    extract_dosage_shorthand,
    field_match,
    word_error_rate,
)

# ---------------------------------------------------------------------------
# CER / WER — compare against jiwer
# ---------------------------------------------------------------------------

try:
    import jiwer  # type: ignore

    HAS_JIWER = True
except ImportError:
    HAS_JIWER = False

# Five known (reference, hypothesis) pairs representative of prescription text
_PAIRS = [
    # Perfect match
    ("1. Tab. Dolo 650 650mg", "1. Tab. Dolo 650 650mg"),
    # Typical OCR substitution (O→0, l→1)
    ("2. Tab. Norflox TZ 400mg+600mg", "2. Tab. Norflox TZ 40Omg+60Omg"),
    # Different case (after normalization should produce 0 or very low error)
    ("BD x 5 days", "bd x 5 days"),
    # Extra spaces (collapsed by normalisation)
    ("1-0-1 x 5 days after food", "1-0-1  x  5  days  after  food"),
    # Handwritten style OCR errors
    ("SOS if fever > 100F", "SOS (if fever > IOOF)"),
]


@pytest.mark.skipif(not HAS_JIWER, reason="jiwer not installed")
@pytest.mark.parametrize("ref,hyp", _PAIRS)
def test_cer_matches_jiwer(ref: str, hyp: str) -> None:
    """Our CER should match jiwer.cer when both use the same normalization."""
    # jiwer.cer works on raw strings; apply our normalisation to both before
    # passing to jiwer so the comparison is apples-to-apples.
    ref_n = _normalize_text_for_cer(ref)
    hyp_n = _normalize_text_for_cer(hyp)
    our_cer = character_error_rate(ref, hyp)
    # jiwer.cer on already-normalised strings
    jiwer_cer = jiwer.cer(ref_n, hyp_n)
    assert abs(our_cer - jiwer_cer) < 1e-6, (
        f"CER mismatch for {ref!r} vs {hyp!r}: ours={our_cer:.6f}, jiwer={jiwer_cer:.6f}"
    )


@pytest.mark.skipif(not HAS_JIWER, reason="jiwer not installed")
@pytest.mark.parametrize("ref,hyp", _PAIRS)
def test_wer_matches_jiwer(ref: str, hyp: str) -> None:
    """Our WER should match jiwer.wer when both use the same normalization."""
    ref_n = _normalize_text_for_cer(ref)
    hyp_n = _normalize_text_for_cer(hyp)
    our_wer = word_error_rate(ref, hyp)
    jiwer_wer = jiwer.wer(ref_n, hyp_n)
    assert abs(our_wer - jiwer_wer) < 1e-6, (
        f"WER mismatch for {ref!r} vs {hyp!r}: ours={our_wer:.6f}, jiwer={jiwer_wer:.6f}"
    )


# ---------------------------------------------------------------------------
# CER reference fix
# ---------------------------------------------------------------------------


def test_cer_rendered_ref_better_than_med_lines_ref() -> None:
    """CER with the full rendered_lines reference must be lower than with
    the med-lines-only reference when the hypothesis is all OCR lines.

    This confirms the root-cause fix for baseline_rev0's CER >>100%.
    """
    # Simulate: a prescription with a header + meds section
    rendered_lines = [
        "SYNTHETIC PRESCRIPTION FIXTURE",
        "[FACILITY REDACTED]",
        "[CLINICIAN REDACTED]",
        "Patient: [PATIENT REDACTED] / F / Adult",
        "Date: [DATE REDACTED]",
        "Dx: Upper Respiratory Tract Infection",
        "Rx",
        "1. Tab. Dolo 650 650mg",
        "1-0-1 x 5 days (after food)",
        "2. Tab. Norflox TZ 400mg+600mg",
        "BD x 5 days",
        "Follow up in 2 weeks",
        "[SIGNATURE REDACTED]",
    ]
    med_lines_only = [
        "1. Tab. Dolo 650 650mg",
        "1-0-1 x 5 days (after food)",
        "2. Tab. Norflox TZ 400mg+600mg",
        "BD x 5 days",
    ]
    # OCR output is close to the rendered lines (some minor errors)
    ocr_lines = [
        "SYNTHETIC PRESCRIPTION FlXTURE",  # OCR minor typo
        "[FACILITY REDACTED]",
        "[CLINICIAN REDACTED]",
        "Patient: [PATIENT REDACTED]",
        "F / Adult",
        "Date: [DATE REDACTED]",
        "Dx: Upper Respiratory Tract Infection",
        "Rx",
        "1. Tab. Dolo 650 650mg",
        "1-0-1 X 5 days (after food)",  # capital X
        "2. Tab. Norflox TZ 40Omg+60Omg",  # O→0 OCR error
        "BD x 5 days",
        "Follow up in 2 weeks",
        "[SIGNATURE REDACTED]",
    ]
    hyp = " ".join(ocr_lines)

    cer_old = character_error_rate(" ".join(med_lines_only), hyp)
    cer_new = character_error_rate(" ".join(rendered_lines), hyp)

    # Old ref (med lines only) should produce CER >> 100% because hypothesis
    # is much longer.
    assert cer_old > 1.0, f"Expected CER>>100% with old ref, got {cer_old:.1%}"
    # New ref (all rendered lines) should produce a much more reasonable CER
    assert cer_new < 0.30, f"Expected CER<30% with new ref, got {cer_new:.1%}"
    assert cer_new < cer_old, (
        f"New ref CER ({cer_new:.1%}) should be < old ref CER ({cer_old:.1%})"
    )


# ---------------------------------------------------------------------------
# field_match — brand name variations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gold,extracted,expected",
    [
        # Exact match (case-insensitive)
        ("Dolo 650", "dolo 650", True),
        # Brand name is substring of extracted full line
        ("Dolo 650", "1. Tab. Dolo 650 650mg", True),
        # Extracted contains brand first word
        ("Norflox TZ", "Norflox TZ 400mg", True),
        # Completely different drug — should NOT match
        ("Dolo 650", "Augmentin 625", False),
        # None vs None
        (None, None, True),
        # One is None
        ("Dolo 650", None, False),
        # Hyphen / dot differences handled by normalisation
        ("Pan-40", "Pan 40", True),
    ],
)
def test_field_match_normalization(gold, extracted, expected) -> None:
    result = field_match(gold, extracted)
    assert result == expected, (
        f"field_match({gold!r}, {extracted!r}) = {result}, expected {expected}"
    )


# ---------------------------------------------------------------------------
# Dosage shorthand extraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected_token",
    [
        # Pure shorthand
        ("BD", "BD"),
        ("1-0-1", "1-0-1"),
        ("TDS", "TDS"),
        ("SOS", "SOS"),
        ("OD", "OD"),
        ("HS", "HS"),
        # Shorthand with duration/instruction
        ("BD x 5 days (after food)", "BD"),
        ("1-0-1 x 5 days (after food)", "1-0-1"),
        ("TDS x 5 days (5ml after food)", "TDS"),
        ("OD continue (after food)", "OD"),
        ("HS x 2 weeks (at bedtime)", "HS"),
        ("SOS (if fever > 100F)", "SOS"),
        # Medicine name line — no shorthand, returns normalised text
        ("1. Tab. Dolo 650 650mg", ""),  # no shorthand token
        ("2. Tab. Norflox TZ 400mg+600mg", ""),
    ],
)
def test_dosage_shorthand_extraction(text: str, expected_token: str) -> None:
    result = extract_dosage_shorthand(text)
    if expected_token == "":
        # For medicine-name lines: just confirm no shorthand was extracted
        # (result will be normalised text, not a shorthand)
        known_shorthands = {
            "BD",
            "TDS",
            "OD",
            "SOS",
            "HS",
            "1-0-1",
            "1-1-1",
            "0-0-1",
            "1-0-0",
            "0-1-0",
            "STAT",
            "PRN",
            "QDS",
        }
        assert result.upper() not in known_shorthands, (
            f"extract_dosage_shorthand({text!r}) returned shorthand {result!r} "
            f"but expected no shorthand"
        )
    else:
        assert result.upper() == expected_token.upper(), (
            f"extract_dosage_shorthand({text!r}) = {result!r}, expected {expected_token!r}"
        )


# ---------------------------------------------------------------------------
# Dosage comparison — gold shorthand vs extracted full line
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gold_shorthand,extracted_dosage_raw,should_match",
    [
        # After fix: shorthand in extracted → match
        ("BD", "BD x 5 days (after food)", True),
        ("1-0-1", "1-0-1 x 5 days (after food)", True),
        ("TDS", "TDS x 5 days (5ml after food)", True),
        ("SOS", "SOS (if fever > 100F)", True),
        ("OD", "OD continue (after food)", True),
        ("HS", "HS x 2 weeks (at bedtime)", True),
        # Before fix: extracted was the medicine name line — should NOT match
        ("BD", "2. Tab. Norflox TZ 400mg+600mg", False),
        ("1-0-1", "1. Tab. Dolo 650 650mg", False),
        ("TDS", "Syr. Amoxicillin 250mg/5ml", False),
        # Different shorthands — should NOT match
        ("BD", "TDS x 5 days", False),
        ("OD", "BD x 7 days", False),
    ],
)
def test_dosage_comparison_formats(
    gold_shorthand: str,
    extracted_dosage_raw: str,
    should_match: bool,
) -> None:
    g_norm = extract_dosage_shorthand(gold_shorthand)
    e_norm = extract_dosage_shorthand(extracted_dosage_raw)
    matched = bool(g_norm) and g_norm == e_norm
    assert matched == should_match, (
        f"dosage match({gold_shorthand!r}, {extracted_dosage_raw!r}): "
        f"g_norm={g_norm!r}, e_norm={e_norm!r}, matched={matched}, expected={should_match}"
    )
