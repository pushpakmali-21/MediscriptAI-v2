"""
One-time online medical corpus fetcher for MediScript AI.

Downloads authoritative, public-domain / open consumer health knowledge into
`data/corpus/` so the entire RAG pipeline can subsequently run 100% offline:
  1. NCI Dictionary of Cancer Terms (webapis.cancer.gov/glossary/v1)
  2. MedlinePlus Lab Tests, Radiology & Clinical Topics (wsearch.nlm.nih.gov)
  3. OpenFDA Drug Labels (api.fda.gov/drug/label.json)

Usage (run once while online):
  .venv/bin/python3 scripts/fetch_medical_corpus.py --source all
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
BRAND_CSV_PATH = PROJECT_ROOT / "services" / "extraction" / "app" / "brand_mapping.csv"

HIGH_PRIORITY_ONCOLOGY_SEARCHES = [
    "biopsy",
    "carcinoma",
    "adenocarcinoma",
    "gleason",
    "margin",
    "benign",
    "malignant",
    "metastasis",
    "tumor grade",
    "staging",
    "lymph",
    "immunohistochemistry",
    "ki-67",
    "her2",
    "estrogen receptor",
    "hyperplasia",
    "dysplasia",
    "necrosis",
    "in situ",
    "sarcoma",
    "lymphoma",
    "leukemia",
    "chemotherapy",
    "radiation",
]

MEDLINEPLUS_TOPICS: list[tuple[str, str]] = [
    ("biopsy", "oncology_pathology"),
    ("cancer", "oncology_pathology"),
    ("tumor markers", "lab_test"),
    ("complete blood count", "lab_test"),
    ("hemoglobin a1c", "lab_test"),
    ("liver function tests", "lab_test"),
    ("kidney tests", "lab_test"),
    ("thyroid tests", "lab_test"),
    ("cholesterol levels", "lab_test"),
    ("prostate specific antigen", "lab_test"),
    ("urinalysis", "lab_test"),
    ("ct scans", "radiology"),
    ("mri scans", "radiology"),
    ("ultrasound", "radiology"),
    ("pet scan", "radiology"),
    ("mammogram", "radiology"),
    ("x-rays", "radiology"),
    ("anemia", "lab_test"),
    ("diabetes", "lab_test"),
    ("high blood pressure", "lab_test"),
]

COMMON_DRUG_QUERIES = [
    "acetaminophen",
    "amoxicillin",
    "metformin",
    "atorvastatin",
    "pantoprazole",
    "omeprazole",
    "azithromycin",
    "ceftriaxone",
    "ibuprofen",
    "warfarin",
    "prednisone",
    "tamoxifen",
    "ondansetron",
    "telmisartan",
    "amlodipine",
    "rosuvastatin",
    "clopidogrel",
    "levothyroxine",
    "tamsulosin",
    "letrozole",
    "anastrozole",
    "capecitabine",
    "imatinib",
    "ciprofloxacin",
    "metronidazole",
    "doxycycline",
    "diclofenac",
    "rabeprazole",
    "glimepiride",
    "sitagliptin",
    "montelukast",
    "budesonide",
    "gabapentin",
    "pregabalin",
    "escitalopram",
    "dexamethasone",
    "methotrexate",
    "zoledronic acid",
    "aprepitant",
]


def _strip_html(raw: str) -> str:
    unescaped = html.unescape(raw)
    cleaned = re.sub(r"<[^>]+>", " ", unescaped)
    return re.sub(r"\s+", " ", cleaned).strip()


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:80]


def fetch_nci_cancer_terms(
    client: httpx.Client,
    max_terms: int = 1000,
) -> list[dict[str, Any]]:
    """Fetch patient-friendly terms from NCI Dictionary of Cancer Terms REST API."""
    base_url = "https://webapis.cancer.gov/glossary/v1"
    terms_by_id: dict[str, dict[str, Any]] = {}

    def _add_record(item: dict[str, Any]) -> None:
        term_name = str(item.get("termName") or "").strip()
        defn = ((item.get("definition") or {}).get("text") or "").strip()
        if not term_name or not defn:
            return
        term_id = str(item.get("termId") or _slugify(term_name))
        pretty_url = item.get("prettyUrlName") or ""
        source_url = (
            f"https://www.cancer.gov/publications/dictionaries/cancer-terms/def/{pretty_url}"
            if pretty_url
            else "https://www.cancer.gov/publications/dictionaries/cancer-terms"
        )
        pron_key = ((item.get("pronunciation") or {}).get("key") or "").strip()
        pron_note = f" Pronunciation: {pron_key}." if pron_key else ""
        terms_by_id[term_id] = {
            "id": f"nci:{term_id}",
            "term": term_name,
            "aliases": [pretty_url.replace("-", " ")] if pretty_url else [],
            "domain": "oncology_pathology",
            "source": "nci_cancer_terms",
            "source_title": "NCI Dictionary of Cancer Terms",
            "source_url": source_url,
            "text": f"{term_name} (NCI Cancer Dictionary): {defn}{pron_note}",
        }

    # 1. Targeted high-priority pathology/biopsy searches first
    for keyword in HIGH_PRIORITY_ONCOLOGY_SEARCHES:
        try:
            resp = client.get(
                f"{base_url}/Terms/search/Cancer.gov/Patient/en/{keyword}",
                params={"matchType": "Contains", "size": 25},
            )
            if resp.status_code == 200:
                for item in resp.json().get("results", []):
                    _add_record(item)
        except httpx.HTTPError as exc:
            print(f"  [NCI search warning] '{keyword}': {exc}")

    # 2. General paginated sweep up to max_terms (0 = fetch all available)
    page_size = 200
    offset = 0
    while max_terms == 0 or len(terms_by_id) < max_terms:
        resp = client.get(
            f"{base_url}/Terms/Cancer.gov/Patient/en",
            params={"size": page_size, "from": offset},
        )
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("results", [])
        if not results:
            break
        for item in results:
            _add_record(item)
            if max_terms > 0 and len(terms_by_id) >= max_terms:
                break
        offset += page_size
        total = int((payload.get("meta") or {}).get("totalResults", 0))
        if offset >= total:
            break
        time.sleep(0.1)

    return list(terms_by_id.values())


def fetch_medlineplus_guides(client: httpx.Client) -> list[dict[str, Any]]:
    """Fetch consumer summaries for lab tests, imaging, and pathology via NLM Web Service."""
    endpoint = "https://wsearch.nlm.nih.gov/ws/query"
    docs_by_url: dict[str, dict[str, Any]] = {}

    for query, domain in MEDLINEPLUS_TOPICS:
        try:
            resp = client.get(
                endpoint,
                params={
                    "db": "healthTopics",
                    "term": query,
                    "retmax": 3,
                    "tool": "MediScriptAI",
                },
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            for doc in root.findall(".//document"):
                url = doc.attrib.get("url", "").strip()
                if not url or url in docs_by_url:
                    continue
                title = ""
                summary = ""
                for content in doc.findall("content"):
                    name = content.attrib.get("name", "")
                    val = _strip_html(content.text or "")
                    if name == "title":
                        title = val
                    elif name == "FullSummary":
                        summary = val
                if not title or not summary:
                    continue
                # Keep chunks concise for 8K-context local Gemma synthesis
                trimmed_summary = (
                    summary[:1400].rsplit(" ", 1)[0] if len(summary) > 1400 else summary
                )
                docs_by_url[url] = {
                    "id": f"medlineplus:{_slugify(title)}",
                    "term": title,
                    "aliases": [query] if query.lower() != title.lower() else [],
                    "domain": domain,
                    "source": "medlineplus",
                    "source_title": f"MedlinePlus — {title}",
                    "source_url": url,
                    "text": f"{title} (MedlinePlus Guide): {trimmed_summary}",
                }
            time.sleep(0.15)
        except (httpx.HTTPError, ET.ParseError) as exc:
            print(f"  [MedlinePlus warning] '{query}': {exc}")

    return list(docs_by_url.values())


def _extract_openfda_chunks(labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    sections = [
        "indications_and_usage",
        "dosage_and_administration",
        "warnings",
        "contraindications",
        "drug_interactions",
        "adverse_reactions",
    ]
    seen_ids: set[str] = set()
    for label in labels:
        openfda = label.get("openfda") or {}
        generics = openfda.get("generic_name") or []
        brands = openfda.get("brand_name") or []
        if not generics and not brands:
            continue
        generic_name = str(generics[0] if generics else brands[0]).strip()
        brand_list = [str(b).strip() for b in brands[:10]]
        for section in sections:
            raw_list = label.get(section)
            if not raw_list:
                continue
            raw_text = re.sub(r"\s+", " ", " ".join(str(x) for x in raw_list)).strip()
            if not raw_text:
                continue
            snippet = (
                raw_text[:1200].rsplit(" ", 1)[0] if len(raw_text) > 1200 else raw_text
            )
            chunk_id = f"openfda:{_slugify(generic_name)}:{section}"
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
            chunks.append(
                {
                    "id": chunk_id,
                    "term": generic_name,
                    "aliases": brand_list,
                    "domain": "medication",
                    "source": "openfda",
                    "source_title": f"OpenFDA Drug Label — {generic_name}",
                    "source_url": "https://open.fda.gov",
                    "text": f"{generic_name} ({section.replace('_', ' ').title()}): {snippet}",
                    "metadata": {
                        "generic_name": generic_name.lower(),
                        "brand_names": [b.lower() for b in brand_list],
                        "section": section,
                    },
                }
            )
    return chunks


def fetch_openfda_drugs(
    client: httpx.Client,
    general_limit: int = 80,
) -> list[dict[str, Any]]:
    """Fetch OpenFDA drug monographs for common and general medications."""
    url = "https://api.fda.gov/drug/label.json"
    all_labels: list[dict[str, Any]] = []

    for drug in COMMON_DRUG_QUERIES:
        try:
            resp = client.get(
                url,
                params={
                    "search": f'openfda.generic_name:"{drug}" AND _exists_:indications_and_usage',
                    "limit": 1,
                },
            )
            if resp.status_code == 200:
                all_labels.extend(resp.json().get("results", []))
            time.sleep(0.1)
        except httpx.HTTPError as exc:
            print(f"  [OpenFDA query warning] '{drug}': {exc}")

    if general_limit > 0:
        try:
            resp = client.get(
                url,
                params={
                    "search": "_exists_:indications_and_usage AND _exists_:openfda.generic_name",
                    "limit": min(general_limit, 100),
                },
            )
            if resp.status_code == 200:
                all_labels.extend(resp.json().get("results", []))
        except httpx.HTTPError as exc:
            print(f"  [OpenFDA bulk warning]: {exc}")

    return _extract_openfda_chunks(all_labels)


def build_regional_brand_glossary() -> list[dict[str, Any]]:
    """Build plain-language brand-to-generic glossary chunks from brand_mapping.csv."""
    if not BRAND_CSV_PATH.exists():
        return []

    by_generic: dict[str, list[str]] = {}
    with BRAND_CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            brand = (row.get("brand_name") or "").strip()
            generic = (row.get("generic_name") or "").strip()
            if brand and generic:
                by_generic.setdefault(generic, []).append(brand)

    records: list[dict[str, Any]] = []
    for generic, brands in sorted(by_generic.items()):
        unique_brands = sorted(set(brands))
        records.append(
            {
                "id": f"brand_map:{_slugify(generic)}",
                "term": f"{generic} (Regional Brands)",
                "aliases": [generic.lower(), *[b.lower() for b in unique_brands]],
                "domain": "medication",
                "source": "regional_brand_mapping",
                "source_title": "MediScript Regional Brand-to-Generic Mapping",
                "source_url": "",
                "text": (
                    f"{generic}: Active generic medication sold under regional brand "
                    f"names including {', '.join(unique_brands)}."
                ),
                "metadata": {
                    "generic_name": generic.lower(),
                    "brand_names": [b.lower() for b in unique_brands],
                },
            }
        )
    return records


def save_json(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(records)} records -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-time online fetcher for authoritative medical RAG data."
    )
    parser.add_argument(
        "--source",
        choices=["all", "nci", "medlineplus", "openfda", "brands"],
        default="all",
        help="Which dataset source(s) to fetch.",
    )
    parser.add_argument(
        "--nci-limit",
        type=int,
        default=1000,
        help="Max NCI cancer terms to fetch (0 = fetch all ~9,400+ terms).",
    )
    parser.add_argument(
        "--openfda-limit",
        type=int,
        default=80,
        help="Additional OpenFDA labels to fetch alongside core drug list.",
    )
    args = parser.parse_args()

    timeout = httpx.Timeout(30.0, connect=10.0)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        if args.source in {"all", "nci"}:
            print("Fetching NCI Dictionary of Cancer Terms...")
            nci_records = fetch_nci_cancer_terms(client, max_terms=args.nci_limit)
            save_json(CORPUS_DIR / "nci_cancer_terms.json", nci_records)

        if args.source in {"all", "medlineplus"}:
            print("Fetching MedlinePlus Lab Tests & Radiology Guides...")
            medline_records = fetch_medlineplus_guides(client)
            save_json(CORPUS_DIR / "medlineplus_guides.json", medline_records)

        if args.source in {"all", "openfda"}:
            print("Fetching OpenFDA Drug Labels...")
            fda_records = fetch_openfda_drugs(client, general_limit=args.openfda_limit)
            save_json(CORPUS_DIR / "openfda_drugs.json", fda_records)

    if args.source in {"all", "brands", "openfda"}:
        brand_records = build_regional_brand_glossary()
        save_json(CORPUS_DIR / "regional_brands_glossary.json", brand_records)

    print("\nFetch complete! Next run offline ingestion:")
    print("  .venv/bin/python3 scripts/ingest_medical_kb.py --direct --reset")


if __name__ == "__main__":
    main()
