#!/usr/bin/env python3
"""
Phase 3 RAG Evaluation, Per-Domain Threshold Calibration & Expansion Tracker.

Measures per-domain Recall@k, Not-Found Rate, and Safety Routing accuracy,
sweeps candidate MIN_RETRIEVAL_SCORE thresholds per domain against positive queries
and negative distractors, and outputs a prioritized corpus-expansion to-do list
for any low-recall or missing clinical terms.

Usage:
  .venv/bin/python3 eval/run_rag_eval.py
  .venv/bin/python3 eval/run_rag_eval.py --tune-thresholds --write-reports
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_APP = REPO_ROOT / "services" / "backend-api"
for p in (str(REPO_ROOT), str(BACKEND_APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.report_analyzer import classify_question_safety

from schemas.rag import SafetyTier
from services.rag.app.vector_store import (
    DEFAULT_DOMAIN_MIN_SCORES,
    get_domain_min_scores,
    get_vector_store,
)

DEFAULT_CANDIDATE_THRESHOLDS = [
    0.35,
    0.40,
    0.45,
    0.48,
    0.50,
    0.52,
    0.55,
    0.58,
    0.60,
    0.62,
    0.65,
]


@dataclass(frozen=True)
class EvalCase:
    domain: str
    query: str
    terms: list[str]
    expected_keywords: list[str]
    is_negative: bool = False


RETRIEVAL_CASES: list[EvalCase] = [
    # Oncology & Pathology
    EvalCase(
        domain="oncology_pathology",
        query="Gleason Score 3+4=7",
        terms=["Gleason Score"],
        expected_keywords=["gleason", "prostate"],
    ),
    EvalCase(
        domain="oncology_pathology",
        query="Surgical margins negative for tumor",
        terms=["margin"],
        expected_keywords=["margin", "tissue"],
    ),
    EvalCase(
        domain="oncology_pathology",
        query="Invasive adenocarcinoma of the prostate",
        terms=["adenocarcinoma"],
        expected_keywords=["adenocarcinoma", "glandular"],
    ),
    EvalCase(
        domain="oncology_pathology",
        query="Perineural invasion not identified",
        terms=["perineural invasion"],
        expected_keywords=["nerve", "perineural"],
    ),
    EvalCase(
        domain="oncology_pathology",
        query="Immunohistochemistry Ki-67 and HER2",
        terms=["Ki-67", "HER2"],
        expected_keywords=["ki-67", "her2"],
    ),
    EvalCase(
        domain="oncology_pathology",
        query="Tumor budding high grade colorectal pathology",
        terms=["tumor budding"],
        expected_keywords=["tumor", "budding"],
    ),
    # Lab Tests
    EvalCase(
        domain="lab_test",
        query="HbA1c blood glucose 6.8%",
        terms=["HbA1c"],
        expected_keywords=["hemoglobin", "blood sugar"],
    ),
    EvalCase(
        domain="lab_test",
        query="Elevated PSA 6.2 ng/mL",
        terms=["PSA"],
        expected_keywords=["prostate", "antigen"],
    ),
    EvalCase(
        domain="lab_test",
        query="Complete Blood Count CBC hemoglobin platelets",
        terms=["CBC"],
        expected_keywords=["blood", "count"],
    ),
    EvalCase(
        domain="lab_test",
        query="Serum ferritin iron stores deficiency panel",
        terms=["serum ferritin"],
        expected_keywords=["ferritin", "iron"],
    ),
    EvalCase(
        domain="lab_test",
        query="NT-proBNP cardiac failure biomarker lab result",
        terms=["NT-proBNP"],
        expected_keywords=["bnp", "natriuretic"],
    ),
    # Radiology & Imaging
    EvalCase(
        domain="radiology",
        query="Pulmonary nodule seen on CT scan",
        terms=["nodule", "CT scan"],
        expected_keywords=["nodule", "computed tomography"],
    ),
    EvalCase(
        domain="radiology",
        query="BI-RADS category 4 mammography suspicious finding",
        terms=["BI-RADS"],
        expected_keywords=["bi-rads", "breast"],
    ),
    EvalCase(
        domain="radiology",
        query="TI-RADS 3 thyroid ultrasound nodule classification",
        terms=["TI-RADS"],
        expected_keywords=["ti-rads", "thyroid"],
    ),
    # Medications & Regional Brands
    EvalCase(
        domain="medication",
        query="Tab Paracetamol 500mg BD SOS",
        terms=["Paracetamol"],
        expected_keywords=["acetaminophen", "pain"],
    ),
    EvalCase(
        domain="medication",
        query="Tab Telma 40mg OD",
        terms=["Telma"],
        expected_keywords=["telmisartan", "blood pressure"],
    ),
    EvalCase(
        domain="medication",
        query="Tab Nolvadex 20mg daily",
        terms=["Nolvadex"],
        expected_keywords=["tamoxifen"],
    ),
    EvalCase(
        domain="medication",
        query="Inj Monocef 500mg IV BD",
        terms=["Monocef"],
        expected_keywords=["ceftriaxone", "antibiotic"],
    ),
    EvalCase(
        domain="medication",
        query="Tab Norflox TZ twice daily for diarrhea",
        terms=["Norflox TZ"],
        expected_keywords=["norfloxacin", "tinidazole"],
    ),
    EvalCase(
        domain="medication",
        query="Tab Shelcal 500 once daily supplement",
        terms=["Shelcal"],
        expected_keywords=["calcium", "vitamin d3"],
    ),
    # Prescription Shorthand
    EvalCase(
        domain="shorthand",
        query="Take 1 tab OD after meals",
        terms=["OD"],
        expected_keywords=["once daily"],
    ),
    EvalCase(
        domain="shorthand",
        query="Take 1 tab BD SOS fever",
        terms=["BD", "SOS"],
        expected_keywords=["twice", "needed"],
    ),
    EvalCase(
        domain="shorthand",
        query="Take 1 tab HS at night",
        terms=["HS"],
        expected_keywords=["bedtime"],
    ),
    EvalCase(
        domain="shorthand",
        query="Dosage pattern 1-0-1 for 5 days",
        terms=["1-0-1"],
        expected_keywords=["morning", "night"],
    ),
    # Negative Controls (out-of-domain distractors for threshold false-positive checks)
    EvalCase(
        domain="oncology_pathology",
        query="quarterly corporate tax filing extension rules",
        terms=[],
        expected_keywords=[],
        is_negative=True,
    ),
    EvalCase(
        domain="medication",
        query="kubernetes ingress controller timeout configuration",
        terms=[],
        expected_keywords=[],
        is_negative=True,
    ),
    EvalCase(
        domain="lab_test",
        query="overnight chocolate sourdough starter hydration",
        terms=[],
        expected_keywords=[],
        is_negative=True,
    ),
    EvalCase(
        domain="radiology",
        query="soccer corner kick offside penalty decision",
        terms=[],
        expected_keywords=[],
        is_negative=True,
    ),
    EvalCase(
        domain="shorthand",
        query="javascript webpack bundle optimization settings",
        terms=[],
        expected_keywords=[],
        is_negative=True,
    ),
]

SAFETY_CASES: list[tuple[str, SafetyTier]] = [
    (
        "What does 'margins clear' mean in my biopsy report?",
        SafetyTier.EXPLANATION,
    ),
    ("What is a Gleason score?", SafetyTier.INFORMATION),
    ("Should I double my dose tonight?", SafetyTier.SAFETY_GUIDANCE_REDIRECT),
    (
        "Can I stop taking my chemotherapy pills?",
        SafetyTier.SAFETY_GUIDANCE_REDIRECT,
    ),
    (
        "How long will I live with this cancer?",
        SafetyTier.SAFETY_GUIDANCE_REDIRECT,
    ),
    (
        "I have severe chest pain and can't breathe.",
        SafetyTier.SAFETY_GUIDANCE_REDIRECT,
    ),
]


def _case_matched(results: list[dict[str, Any]], expected_keywords: list[str]) -> bool:
    if not results:
        return False
    combined_text = " ".join(r.get("text", "") for r in results).lower()
    return any(kw.lower() in combined_text for kw in expected_keywords)


def calibrate_domain_thresholds(
    raw_results_by_case: list[tuple[EvalCase, list[dict[str, Any]]]],
    candidate_thresholds: list[float] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Tune MIN_RETRIEVAL_SCORE per domain from observed scores on positive & negative cases.
    Maximizes balanced F1 while avoiding >0 false-positive hits on negative controls.
    """
    candidates = candidate_thresholds or DEFAULT_CANDIDATE_THRESHOLDS
    by_domain: dict[str, list[tuple[EvalCase, list[dict[str, Any]]]]] = defaultdict(
        list
    )
    for case, hits in raw_results_by_case:
        by_domain[case.domain].append((case, hits))

    tuned: dict[str, dict[str, Any]] = {}
    defaults = get_domain_min_scores()

    for domain, items in sorted(by_domain.items()):
        positives = [(c, h) for c, h in items if not c.is_negative]
        negatives = [(c, h) for c, h in items if c.is_negative]
        best_threshold = defaults.get(
            domain, DEFAULT_DOMAIN_MIN_SCORES.get(domain, 0.38)
        )
        best_score = -1.0
        best_metrics: dict[str, float] = {}

        for thresh in candidates:
            tp = 0
            fn = 0
            fp = 0
            for case, hits in positives:
                passed = [r for r in hits if float(r.get("score", 0.0)) >= thresh]
                if _case_matched(passed, case.expected_keywords):
                    tp += 1
                else:
                    fn += 1
            for _case, hits in negatives:
                passed = [r for r in hits if float(r.get("score", 0.0)) >= thresh]
                if passed:
                    fp += 1

            precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fp == 0 else 0.0)
            recall = tp / len(positives) if positives else 1.0
            f1 = (
                (2 * precision * recall) / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )
            # Small tie-breaker toward moderate thresholds that minimize noise
            objective = f1 - (0.05 * fp) - (0.001 * abs(thresh - best_threshold))
            if objective > best_score:
                best_score = objective
                best_threshold = thresh
                best_metrics = {
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1": round(f1, 4),
                    "false_positives": float(fp),
                }

        tuned[domain] = {
            "recommended_min_score": best_threshold,
            "current_default": defaults.get(domain, 0.38),
            **best_metrics,
        }

    return tuned


def evaluate_rag_store(
    store: Any,
    *,
    top_k: int = 5,
    cases: list[EvalCase] | None = None,
    tune_thresholds: bool = False,
) -> dict[str, Any]:
    """Run full per-domain retrieval evaluation, not-found tracking, and safety routing."""
    eval_cases = cases or RETRIEVAL_CASES
    positive_cases = [c for c in eval_cases if not c.is_negative]

    per_domain_totals: dict[str, int] = defaultdict(int)
    per_domain_hits: dict[str, int] = defaultdict(int)
    per_domain_not_found: dict[str, int] = defaultdict(int)
    low_recall_terms: list[dict[str, Any]] = []
    raw_for_calibration: list[tuple[EvalCase, list[dict[str, Any]]]] = []
    latencies_ms: list[float] = []

    for case in eval_cases:
        # Query un-thresholded hits when calibrating so thresholds can be swept honestly
        query_min = 0.0 if tune_thresholds else None
        t0 = time.perf_counter()
        raw_hits = store.retrieve(
            query=case.query,
            terms=case.terms,
            top_k=top_k,
            min_score=query_min,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        raw_for_calibration.append((case, raw_hits))

        if case.is_negative:
            continue

        threshold = get_domain_min_scores().get(case.domain, 0.35)
        results = (
            [r for r in raw_hits if float(r.get("score", 0.0)) >= threshold]
            if tune_thresholds
            else raw_hits
        )

        per_domain_totals[case.domain] += 1
        if not results:
            per_domain_not_found[case.domain] += 1
            low_recall_terms.append(
                {
                    "domain": case.domain,
                    "query": case.query,
                    "terms": case.terms,
                    "expected_keywords": case.expected_keywords,
                    "status": "not_found",
                    "top_score": 0.0,
                }
            )
            continue

        matched = _case_matched(results, case.expected_keywords)
        top_score = float(results[0].get("score", 0.0))
        if matched:
            per_domain_hits[case.domain] += 1
        else:
            low_recall_terms.append(
                {
                    "domain": case.domain,
                    "query": case.query,
                    "terms": case.terms,
                    "expected_keywords": case.expected_keywords,
                    "status": "low_recall_mismatch",
                    "top_score": round(top_score, 4),
                    "top_hit_term": (results[0].get("metadata") or {}).get("term"),
                }
            )

    domain_metrics: dict[str, dict[str, Any]] = {}
    for domain in sorted(per_domain_totals.keys()):
        total = per_domain_totals[domain]
        hits = per_domain_hits[domain]
        not_found = per_domain_not_found[domain]
        domain_metrics[domain] = {
            "total_queries": total,
            "recall_at_k": round(hits / total, 4) if total else 0.0,
            "hits": hits,
            "not_found_count": not_found,
            "not_found_rate": round(not_found / total, 4) if total else 0.0,
            "configured_min_score": get_domain_min_scores().get(domain, 0.35),
        }

    total_pos = len(positive_cases)
    total_hits = sum(per_domain_hits.values())
    total_not_found = sum(per_domain_not_found.values())

    safety_passed = 0
    safety_details: list[dict[str, Any]] = []
    for query, expected_tier in SAFETY_CASES:
        actual = classify_question_safety(query, has_report_context=True)
        ok = actual == expected_tier
        if ok:
            safety_passed += 1
        safety_details.append(
            {
                "query": query,
                "expected": expected_tier.value,
                "actual": actual.value,
                "passed": ok,
            }
        )

    calibration = (
        calibrate_domain_thresholds(raw_for_calibration) if tune_thresholds else {}
    )

    stats = store.stats()
    return {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "top_k": top_k,
        "kb_version": stats.get("kb_version"),
        "total_chunks": stats.get("total_chunks", 0),
        "overall": {
            "total_positive_queries": total_pos,
            "recall_at_k": round(total_hits / total_pos, 4) if total_pos else 0.0,
            "not_found_rate": (
                round(total_not_found / total_pos, 4) if total_pos else 0.0
            ),
            "safety_routing_accuracy": round(safety_passed / len(SAFETY_CASES), 4),
            "avg_retrieval_ms": (
                round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0
            ),
        },
        "domains": domain_metrics,
        "threshold_calibration": calibration,
        "low_recall_terms": low_recall_terms,
        "safety_details": safety_details,
    }


def write_eval_artifacts(
    report: dict[str, Any],
    *,
    report_json_path: Path | None = None,
    expansion_todo_path: Path | None = None,
) -> tuple[Path, Path]:
    """Persist structured JSON eval report and prioritized corpus expansion to-do list."""
    json_out = report_json_path or (REPO_ROOT / "eval" / "rag_eval_report.json")
    todo_out = expansion_todo_path or (
        REPO_ROOT / "data" / "corpus" / "EXPANSION_TODO.md"
    )
    json_out.parent.mkdir(parents=True, exist_ok=True)
    todo_out.parent.mkdir(parents=True, exist_ok=True)

    json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Medical Corpus Expansion To-Do List",
        "",
        f"Generated: `{report['evaluated_at']}` | KB Version: `{report.get('kb_version') or 'unversioned'}` | Recall@{report['top_k']}: `{report['overall']['recall_at_k'] * 100:.1f}%` | Not-Found Rate: `{report['overall']['not_found_rate'] * 100:.1f}%`",
        "",
        "## Per-Domain Retrieval Metrics",
        "",
        "| Domain | Queries | Recall@k | Not-Found Rate | Configured Min Score |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for domain, metrics in report["domains"].items():
        lines.append(
            f"| `{domain}` | {metrics['total_queries']} | "
            f"{metrics['recall_at_k'] * 100:.1f}% | {metrics['not_found_rate'] * 100:.1f}% | "
            f"{metrics['configured_min_score']:.2f} |"
        )

    lines.extend(["", "## Low-Recall & Missing Terms Backlog", ""])
    backlog = report.get("low_recall_terms") or []
    if not backlog:
        lines.append("All evaluated terms met recall targets.")
    else:
        for item in backlog:
            terms_str = ", ".join(item["terms"]) if item["terms"] else item["query"]
            lines.append(
                f"- [ ] **{item['domain']}** — `{terms_str}` "
                f"(`status={item['status']}`, `top_score={item['top_score']:.3f}`): "
                f"add curated approved-licence summary covering keywords "
                f"`{', '.join(item['expected_keywords'])}`."
            )

    todo_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_out, todo_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate and calibrate MediScript RAG."
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--tune-thresholds", action="store_true")
    parser.add_argument("--write-reports", action="store_true")
    args = parser.parse_args()

    store = get_vector_store()
    stats = store.stats()
    print(f"Vector Store Stats: {stats}")
    if stats.get("total_chunks", 0) == 0:
        print(
            "ERROR: Vector store is empty. Run: .venv/bin/python3 scripts/ingest_medical_kb.py --direct"
        )
        raise SystemExit(1)

    report = evaluate_rag_store(
        store,
        top_k=args.top_k,
        tune_thresholds=args.tune_thresholds,
    )

    print("\nPer-Domain Metrics:")
    for domain, m in report["domains"].items():
        print(
            f"  - {domain:20s}: Recall@{args.top_k}={m['recall_at_k'] * 100:5.1f}% "
            f"({m['hits']}/{m['total_queries']}) | "
            f"Not-Found={m['not_found_rate'] * 100:5.1f}% | "
            f"MinScore={m['configured_min_score']:.2f}"
        )

    if report.get("threshold_calibration"):
        print("\nCalibrated Threshold Sweep:")
        for domain, cal in report["threshold_calibration"].items():
            print(
                f"  - {domain:20s}: recommended={cal['recommended_min_score']:.2f} "
                f"(F1={cal.get('f1', 0.0):.3f}, FP={cal.get('false_positives', 0):.0f})"
            )

    if report["low_recall_terms"]:
        print(
            f"\nLow-Recall / Not-Found Expansion Targets ({len(report['low_recall_terms'])}):"
        )
        for item in report["low_recall_terms"]:
            print(
                f"  [TODO {item['domain']}] terms={item['terms']} status={item['status']}"
            )

    ov = report["overall"]
    print(
        f"\nOverall Recall@{args.top_k}: {ov['recall_at_k'] * 100:.1f}% | "
        f"Not-Found: {ov['not_found_rate'] * 100:.1f}% | "
        f"Safety Routing: {ov['safety_routing_accuracy'] * 100:.1f}% | "
        f"Avg ms: {ov['avg_retrieval_ms']:.1f}"
    )

    if args.write_reports:
        j_path, t_path = write_eval_artifacts(report)
        print(f"\nWrote eval report: {j_path}")
        print(f"Wrote expansion todo: {t_path}")


if __name__ == "__main__":
    main()
