import os
import re
from typing import Any

import httpx
import yaml
from pydantic import BaseModel

from services.common.auth import internal_auth_headers

from ..report_analyzer import BRAND_TO_GENERIC
from ..traceability import OCR_VERIFY_THRESHOLD, VERIFICATION_PROMPT_TEXT


class UserProfile(BaseModel):
    allergies: list[str] = []
    chronic_conditions: list[str] = []
    current_medications: list[str] = []
    age_band: str | None = None
    pregnancy_flag: bool = False
    lactation_flag: bool = False


RAG_SERVICE_URL = os.environ.get("RAG_SERVICE_URL", "http://rag:8003")

_PREFIX_STRIP_RE = re.compile(
    r"^\s*(?:tab(?:let)?|cap(?:sule)?|inj(?:ection)?|syr(?:up)?)\.?\s+",
    re.IGNORECASE,
)
_STRENGTH_STRIP_RE = re.compile(
    r"\s+\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|%)(?:\s*/\s*\d+(?:\.\d+)?\s*(?:mg|ml))?\s*$",
    re.IGNORECASE,
)
_DRUG_SYNONYMS: dict[str, str] = {
    "acetaminophen": "paracetamol",
    "paracetamol": "acetaminophen",
}
_CANONICAL_DRUG_KEY: dict[str, str] = {
    "acetaminophen": "paracetamol",
}
_CONDITION_SYNONYMS: dict[str, list[str]] = {
    "hypertension": ["hypertension", "high blood pressure", "htn"],
    "htn": ["hypertension", "high blood pressure"],
    "high blood pressure": ["hypertension", "high blood pressure"],
    "type 2 diabetes": [
        "diabetes",
        "diabetes mellitus",
        "type 2 diabetes",
        "hyperglycemia",
    ],
    "t2dm": ["diabetes", "diabetes mellitus", "type 2 diabetes"],
    "diabetes": ["diabetes", "diabetes mellitus"],
    "ckd": [
        "renal impairment",
        "kidney disease",
        "renal insufficiency",
        "renal failure",
    ],
    "kidney disease": [
        "renal impairment",
        "kidney disease",
        "renal insufficiency",
        "renal failure",
    ],
    "chronic kidney disease": [
        "renal impairment",
        "kidney disease",
        "renal insufficiency",
        "renal failure",
    ],
    "liver disease": [
        "hepatic impairment",
        "liver disease",
        "hepatic insufficiency",
        "hepatic failure",
    ],
    "hepatic impairment": [
        "hepatic impairment",
        "liver disease",
        "hepatic insufficiency",
    ],
    "asthma": ["asthma", "bronchospasm"],
    "ulcer": ["peptic ulcer", "gastric ulcer", "gastrointestinal bleeding"],
    "peptic ulcer": ["peptic ulcer", "gastric ulcer", "gi bleeding"],
}
_NO_INTERACTION_RE = re.compile(
    r"\b(?:no|not|without|lack\s+of|absence\s+of|no\s+clinically\s+significant)\s+(?:known\s+)?(?:drug\s+)?interactions?\b",
    re.IGNORECASE,
)
_NEGATED_CONTRAINDICATION_RE = re.compile(
    r"\b(?:not\s+contraindicated|no\s+contraindication|not\s+known\s+to\s+cause\s+harm)\b",
    re.IGNORECASE,
)
_PREGNANCY_MENTION_RE = re.compile(
    r"\b(?:pregnan(?:t|cy)|fetal|fetus|embryo[- ]?fetal|teratogen|unborn\s+baby|miscarriage|first\s+trimester|second\s+trimester|third\s+trimester)\b",
    re.IGNORECASE,
)
_LACTATION_MENTION_RE = re.compile(
    r"\b(?:breast[- ]?feed(?:ing)?|lactat(?:ion|ing)|nursing\s+mothers?|human\s+milk|breast\s+milk)\b",
    re.IGNORECASE,
)
_HIGH_RISK_WARNING_RE = re.compile(
    r"\b(?:do\s+not\s+use|contraindicated|fetal\s+harm|fetal\s+toxicity|teratogen|avoid\s+use|should\s+not\s+be\s+used|can\s+cause\s+(?:fetal\s+)?harm|boxed\s+warning|miscarriage|birth\s+defects|do\s+not\s+give|reye'?s\s+syndrome)\b",
    re.IGNORECASE,
)
_PEDIATRIC_RISK_RE = re.compile(
    r"\b(?:pediatric\s+(?:patients?|use|population|safety)|reye'?s\s+syndrome|not\s+recommended\s+(?:for|in)\s+children|do\s+not\s+(?:use|give)\s+(?:in|to)\s+children|contraindicated\s+in\s+(?:children|pediatric)|children\s+(?:and\s+teenagers\s+)?under\s+\d+\s+years?|children\s+and\s+teenagers\s+who\s+have)\b",
    re.IGNORECASE,
)
_GERIATRIC_MENTION_RE = re.compile(
    r"\b(?:geriatric|elderly|older\s+(?:adults|patients)|aged\s+65|65\s+years\s+(?:and|or)\s+older|over\s+65)\b",
    re.IGNORECASE,
)
_GERIATRIC_RISK_CONTEXT_RE = re.compile(
    r"\b(?:risk|caution|bleeding|kidney|renal|hepatic|dose|dosing|falls|confusion|increased|avoid|warning|stomach|ulcer|adverse)\b",
    re.IGNORECASE,
)


def derive_age_band(age_value: str | float | None) -> str | None:
    """Derive clinical age band ('pediatric', 'adult', 'geriatric') from numeric age."""
    if age_value is None:
        return None
    raw = str(age_value).strip()
    if not raw:
        return None
    try:
        age_num = float(raw)
    except ValueError:
        return None
    if age_num < 0 or age_num > 120:
        return None
    if age_num < 18:
        return "pediatric"
    if age_num >= 65:
        return "geriatric"
    return "adult"


def _strip_rx_affixes(name: str) -> str:
    cleaned = _PREFIX_STRIP_RE.sub("", name.strip())
    cleaned = _STRENGTH_STRIP_RE.sub("", cleaned).strip()
    return cleaned


def resolve_brand_to_generic(name: str) -> str:
    """Resolve a regional brand name (if known) to its generic active ingredient(s)."""
    raw = (name or "").strip()
    if not raw:
        return ""
    mapped = BRAND_TO_GENERIC.get(raw.lower())
    if mapped:
        return mapped
    stripped = _strip_rx_affixes(raw)
    if stripped:
        mapped_stripped = BRAND_TO_GENERIC.get(stripped.lower())
        if mapped_stripped:
            return mapped_stripped
    return raw


def expand_medication_ingredients(name: str) -> list[str]:
    """Return lowercased normalized names, resolved generic ingredients, and synonyms."""
    raw = (name or "").strip()
    if not raw:
        return []
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        v = val.strip().lower()
        if v and v not in seen:
            seen.add(v)
            candidates.append(v)

    _add(raw)
    stripped = _strip_rx_affixes(raw)
    if stripped:
        _add(stripped)

    resolved = resolve_brand_to_generic(raw)
    if resolved:
        _add(resolved)

    for base in tuple(candidates):
        for part in re.split(r"\s+(?:and|\+)\s+|[,/+]", base, flags=re.IGNORECASE):
            cleaned_part = part.strip()
            if cleaned_part:
                _add(cleaned_part)
                part_mapped = BRAND_TO_GENERIC.get(cleaned_part)
                if part_mapped:
                    _add(part_mapped)
                    for sub in re.split(r"\s+and\s+", part_mapped, flags=re.IGNORECASE):
                        _add(sub)

    for item in tuple(candidates):
        syn = _DRUG_SYNONYMS.get(item)
        if syn:
            _add(syn)

    return candidates


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def _word_match(term: str, text: str) -> bool:
    if not term:
        return False
    return re.search(rf"\b{re.escape(term)}\b", text, flags=re.IGNORECASE) is not None


def _expand_condition_terms(cond: str) -> list[str]:
    cleaned = cond.strip().lower()
    if not cleaned:
        return []
    terms = [cleaned]
    for syn in _CONDITION_SYNONYMS.get(cleaned, []):
        if syn not in terms:
            terms.append(syn)
    return terms


def _deduplicate_alerts(alerts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    index_by_key: dict[tuple[str, tuple[str, ...], str], int] = {}
    for alert in alerts:
        atype = str(alert.get("type") or "")
        meds_key = tuple(
            sorted(
                _CANONICAL_DRUG_KEY.get(str(m).lower(), str(m).lower())
                for m in (alert.get("medications") or [])
            )
        )
        msg_lower = str(alert.get("message") or "").lower()
        topic = "match"
        if atype == "drug_condition":
            m_cond = re.search(r"'([^']+)'", msg_lower)
            topic = m_cond.group(1) if m_cond else msg_lower
        elif atype in {"pregnancy", "lactation", "age_risk"}:
            topic = atype
        elif atype == "allergy":
            topic = "cross" if "cross-reactivity" in msg_lower else "direct"
        elif atype == "drug_drug":
            topic = "curated" if "sources" not in msg_lower else "rag"
        key = (atype, meds_key, topic)
        if key not in index_by_key:
            index_by_key[key] = len(deduped)
            deduped.append(alert)
        elif (
            alert.get("severity") == "high"
            and deduped[index_by_key[key]].get("severity") != "high"
        ):
            deduped[index_by_key[key]] = alert
    return deduped


def load_interactions_db() -> dict[str, Any]:
    file_path = os.path.join(os.path.dirname(__file__), "interactions.yaml")
    try:
        with open(file_path, "r") as f:
            return yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        return {"interactions": [], "allergies_cross_reactivity": []}


INTERACTIONS_DB = load_interactions_db()


def get_interaction_db_stats() -> dict[str, int]:
    """Return exact counts of curated interaction rules for stated-limits disclosure."""
    interactions_count = len(INTERACTIONS_DB.get("interactions") or [])
    allergy_classes_count = len(INTERACTIONS_DB.get("allergies_cross_reactivity") or [])
    return {
        "interactions_count": interactions_count,
        "allergy_classes_count": allergy_classes_count,
        "total_rules": interactions_count + allergy_classes_count,
    }


async def _fetch_rag_once(
    client: httpx.AsyncClient, candidate_name: str, section: str | None = None
) -> list[dict[str, Any]]:
    filters = {"generic_name": candidate_name.lower()}
    if section:
        filters["section"] = section

    try:
        resp = await client.post(
            f"{RAG_SERVICE_URL}/retrieve",
            json={"query": candidate_name, "filters": filters, "top_k": 3},
            headers=internal_auth_headers(),
            timeout=2.0,
        )
        if resp is not None and resp.status_code == 200:
            return resp.json().get("results", [])
    except httpx.RequestError:
        pass

    # Fallback directly to local persisted FAISS store when running standalone
    try:
        from ..rag_bridge import retrieve_chunks

        return await retrieve_chunks(
            query=candidate_name,
            terms=[candidate_name],
            filters=filters if section else None,
            top_k=3,
            min_score=0.35,
        )
    except (ImportError, httpx.HTTPError, RuntimeError, ValueError, OSError):
        return []


async def get_rag_context(
    client: httpx.AsyncClient, generic_name: str, section: str | None = None
) -> list[dict[str, Any]]:
    resolved = resolve_brand_to_generic(generic_name)
    candidates: list[str] = []
    for cand in [
        resolved,
        generic_name,
        _DRUG_SYNONYMS.get(resolved.lower(), ""),
        *re.split(r"\s+(?:and|\+)\s+|[,/+]", resolved, flags=re.IGNORECASE),
    ]:
        cleaned = cand.strip()
        if cleaned and cleaned.lower() not in {c.lower() for c in candidates}:
            candidates.append(cleaned)

    for cand in candidates:
        hits = await _fetch_rag_once(client, cand, section=section)
        if hits:
            return hits
    return []


def explain_tier(dosage: dict[str, Any]) -> str:
    """Tier 1: Explain - Decode shorthand rule-based."""
    if not dosage or not any(
        [
            dosage.get("morning"),
            dosage.get("afternoon"),
            dosage.get("evening"),
            dosage.get("night"),
        ]
    ):
        return ""

    parts = []
    if dosage.get("morning"):
        parts.append(f"{dosage['morning']} in the morning")
    if dosage.get("afternoon"):
        parts.append(f"{dosage['afternoon']} in the afternoon")
    if dosage.get("evening"):
        parts.append(f"{dosage['evening']} in the evening")
    if dosage.get("night"):
        parts.append(f"{dosage['night']} at night")

    explanation = "Take " + ", ".join(parts) + "."
    if dosage.get("with_food") == "before":
        explanation += " Take before food."
    elif dosage.get("with_food") == "after":
        explanation += " Take after food."

    if dosage.get("as_needed"):
        explanation += " Take only as needed."

    if dosage.get("duration_days"):
        explanation += f" Continue for {dosage['duration_days']} days."

    return explanation


async def inform_tier(client: httpx.AsyncClient, generic_name: str) -> dict[str, Any]:
    """Tier 2: Inform - Evidence-based info from RAG."""
    if not generic_name:
        return {"text": "", "citations": []}

    results = await get_rag_context(client, generic_name)
    if not results:
        return {"text": "No trusted source information found.", "citations": []}

    # Strictly use only retrieved text
    combined_text = " ".join([r["text"][:300] + "..." for r in results])
    citations = [r["metadata"].get("source_url", "OpenFDA") for r in results]

    return {"text": f"Information: {combined_text}", "citations": list(set(citations))}


def _allergy_groups_info() -> list[tuple[str, str, set[str], set[str]]]:
    groups: list[tuple[str, str, set[str], set[str]]] = []
    for group in INTERACTIONS_DB.get("allergies_cross_reactivity", []):
        cls_name = str(group.get("class") or "").strip().lower()
        if not cls_name:
            continue
        cls_singular = cls_name.removesuffix("s")
        drugs = {str(d).strip().lower() for d in (group.get("drugs") or []) if d}
        cross = {
            str(c).strip().lower() for c in (group.get("cross_reacts_with") or []) if c
        }
        groups.append((cls_name, cls_singular, drugs, cross))
    return groups


def _evaluate_label_warnings(
    chunks: list[dict[str, Any]],
    *,
    generic_name: str,
    profile: UserProfile,
) -> list[dict[str, Any]]:
    """Inspect retrieved OpenFDA warning/contraindication chunks for pregnancy, lactation, and age risks."""
    alerts: list[dict[str, Any]] = []
    if not chunks:
        return alerts

    for chunk in chunks:
        raw_text = str(chunk.get("text") or "")
        citation = (chunk.get("metadata") or {}).get("source_url", "OpenFDA")
        for sentence in _split_sentences(raw_text):
            sent_lower = sentence.lower()
            is_high = bool(_HIGH_RISK_WARNING_RE.search(sent_lower)) and not bool(
                _NEGATED_CONTRAINDICATION_RE.search(sent_lower)
            )

            if profile.pregnancy_flag and _PREGNANCY_MENTION_RE.search(sent_lower):
                if _NEGATED_CONTRAINDICATION_RE.search(sent_lower) and not is_high:
                    continue
                alerts.append(
                    {
                        "severity": "high" if is_high else "caution",
                        "type": "pregnancy",
                        "medications": [generic_name],
                        "message": (
                            f"Pregnancy safety warning found in reference label for {generic_name}. "
                            "Discuss with your doctor or pharmacist."
                        ),
                        "citation": citation,
                    }
                )

            if profile.lactation_flag and _LACTATION_MENTION_RE.search(sent_lower):
                if _NEGATED_CONTRAINDICATION_RE.search(sent_lower) and not is_high:
                    continue
                alerts.append(
                    {
                        "severity": "high" if is_high else "caution",
                        "type": "lactation",
                        "medications": [generic_name],
                        "message": (
                            f"Breastfeeding / lactation safety warning found in reference label for {generic_name}. "
                            "Discuss with your doctor or pharmacist."
                        ),
                        "citation": citation,
                    }
                )

            if profile.age_band == "pediatric" and _PEDIATRIC_RISK_RE.search(
                sent_lower
            ):
                alerts.append(
                    {
                        "severity": "high"
                        if (is_high or "reye" in sent_lower)
                        else "caution",
                        "type": "age_risk",
                        "medications": [generic_name],
                        "message": (
                            f"Pediatric age-group warning found in reference label for {generic_name}. "
                            "Confirm age-appropriate use with your doctor or pharmacist."
                        ),
                        "citation": citation,
                    }
                )
            elif (
                profile.age_band == "geriatric"
                and _GERIATRIC_MENTION_RE.search(sent_lower)
                and _GERIATRIC_RISK_CONTEXT_RE.search(sent_lower)
            ):
                alerts.append(
                    {
                        "severity": "high" if is_high else "caution",
                        "type": "age_risk",
                        "medications": [generic_name],
                        "message": (
                            f"Older-adult (65+) precaution found in reference label for {generic_name}. "
                            "Discuss dosing and monitoring with your doctor or pharmacist."
                        ),
                        "citation": citation,
                    }
                )
    return alerts


async def guide_tier(
    client: httpx.AsyncClient,
    generic_name: str,
    profile: UserProfile,
    prescribed_meds: list[str],
) -> list[dict[str, Any]]:
    """Tier 3: Guide - Risk alerts."""
    alerts: list[dict[str, Any]] = []
    if not generic_name:
        return alerts

    med_terms = set(expand_medication_ingredients(generic_name))
    allergy_groups = _allergy_groups_info()

    # 1. Allergy & Cross-Reactivity Match
    for allergy in profile.allergies:
        allergy_terms = set(expand_medication_ingredients(allergy))
        if not allergy_terms:
            continue

        direct_hit = bool(med_terms & allergy_terms) or any(
            len(al_term) >= 4 and _word_match(al_term, med_term)
            for al_term in allergy_terms
            for med_term in med_terms
        )
        if direct_hit:
            alerts.append(
                {
                    "severity": "high",
                    "type": "allergy",
                    "medications": [generic_name],
                    "message": f"Allergy match detected for {generic_name}. Discuss with your doctor or pharmacist.",
                    "citation": "User Profile",
                }
            )
            continue

        # Identify which drug classes the user's allergy belongs to (by class name or drug member)
        allergy_classes: set[str] = set()
        for cls_name, cls_singular, drugs, _cross in allergy_groups:
            if (
                cls_name in allergy_terms
                or cls_singular in allergy_terms
                or bool(allergy_terms & drugs)
            ):
                allergy_classes.add(cls_name)

        for cls_name, _cls_singular, drugs, cross in allergy_groups:
            if not (med_terms & drugs):
                continue
            if cls_name in allergy_classes:
                alerts.append(
                    {
                        "severity": "high",
                        "type": "allergy",
                        "medications": [generic_name],
                        "message": (
                            f"Class allergy match detected between {allergy} and {generic_name} ({cls_name}). "
                            "Discuss with your doctor or pharmacist."
                        ),
                        "citation": "Interactions DB",
                    }
                )
            elif allergy_classes & cross:
                alerts.append(
                    {
                        "severity": "high",
                        "type": "allergy",
                        "medications": [generic_name],
                        "message": (
                            f"Potential cross-reactivity allergy detected between {allergy} and {generic_name}. "
                            "Discuss with your doctor or pharmacist."
                        ),
                        "citation": "Interactions DB",
                    }
                )

    # 2. Drug-Drug Interactions (expand regional brands & multi-ingredient drugs)
    all_med_sources = list(prescribed_meds) + list(profile.current_medications)
    all_expanded_terms: set[str] = set()
    other_med_candidates: list[tuple[str, set[str]]] = []
    for raw_med in all_med_sources:
        expanded = set(expand_medication_ingredients(raw_med))
        all_expanded_terms.update(expanded)
        if expanded and not (expanded & med_terms):
            other_med_candidates.append((raw_med, expanded))

    # Local curated checks
    for interaction in INTERACTIONS_DB.get("interactions", []):
        d1 = interaction["drug1"].lower()
        d2 = interaction["drug2"].lower()
        if (d1 in med_terms and d2 in all_expanded_terms) or (
            d2 in med_terms and d1 in all_expanded_terms
        ):
            alerts.append(
                {
                    "severity": interaction.get("severity", "info"),
                    "type": "drug_drug",
                    "medications": [interaction["drug1"], interaction["drug2"]],
                    "message": f"{interaction['message']} Discuss with your doctor or pharmacist.",
                    "citation": "Curated Interactions DB",
                }
            )

    # RAG based drug interactions
    di_chunks = await get_rag_context(client, generic_name, section="drug_interactions")
    if di_chunks and other_med_candidates:
        for chunk in di_chunks:
            sentences = _split_sentences(str(chunk.get("text") or "").lower())
            citation = (chunk.get("metadata") or {}).get("source_url", "OpenFDA")
            for other_raw, other_terms in other_med_candidates:
                match_terms = [t for t in other_terms if len(t) > 4]
                if not match_terms:
                    continue
                matched = any(
                    _word_match(t, sent) and not _NO_INTERACTION_RE.search(sent)
                    for sent in sentences
                    for t in match_terms
                )
                if matched:
                    display_other = resolve_brand_to_generic(other_raw) or other_raw
                    alerts.append(
                        {
                            "severity": "caution",
                            "type": "drug_drug",
                            "medications": [generic_name, display_other],
                            "message": (
                                f"Potential interaction found in our sources between {generic_name} and {display_other}. "
                                "Discuss with your doctor or pharmacist."
                            ),
                            "citation": citation,
                        }
                    )

    # 3. Drug-Condition
    dc_chunks = await get_rag_context(client, generic_name, section="contraindications")
    if dc_chunks and profile.chronic_conditions:
        for chunk in dc_chunks:
            sentences = _split_sentences(str(chunk.get("text") or "").lower())
            citation = (chunk.get("metadata") or {}).get("source_url", "OpenFDA")
            for cond in profile.chronic_conditions:
                cond_terms = [t for t in _expand_condition_terms(cond) if len(t) >= 3]
                if not cond_terms:
                    continue
                if any(
                    _word_match(t, sent)
                    and not _NEGATED_CONTRAINDICATION_RE.search(sent)
                    for sent in sentences
                    for t in cond_terms
                ):
                    alerts.append(
                        {
                            "severity": "high",
                            "type": "drug_condition",
                            "medications": [generic_name],
                            "message": f"Potential contraindication found for condition '{cond}'. Discuss with your doctor or pharmacist.",
                            "citation": citation,
                        }
                    )

    # 4. Pregnancy, Lactation & Age-Band Safety Checks
    needs_label_checks = bool(
        profile.pregnancy_flag
        or profile.lactation_flag
        or profile.age_band in {"pediatric", "geriatric"}
    )
    if needs_label_checks:
        warn_chunks = await get_rag_context(client, generic_name, section="warnings")
        label_chunks = list(dc_chunks or []) + list(warn_chunks or [])
        if not label_chunks:
            label_chunks = await get_rag_context(client, generic_name)
        alerts.extend(
            _evaluate_label_warnings(
                label_chunks,
                generic_name=generic_name,
                profile=profile,
            )
        )

    return _deduplicate_alerts(alerts)


async def process_safety(
    client: httpx.AsyncClient,
    extracted_meds: list[dict[str, Any]],
    profile: UserProfile | None = None,
) -> list[dict[str, Any]]:
    if not profile:
        profile = UserProfile()

    def _requires_verification(med_obj: dict[str, Any]) -> bool:
        if bool(med_obj.get("manually_verified", False)):
            return False
        conf = float(med_obj.get("confidence", 1.0) or 0.0)
        return bool(
            med_obj.get("needs_verification")
            or med_obj.get("needs_review")
            or conf < OCR_VERIFY_THRESHOLD
        )

    # Exclude unverified low-confidence OCR values from interaction cross-checks until confirmed (Phase 4.4)
    verified_med_names = [
        resolve_brand_to_generic(
            str(m.get("generic_name") or m.get("medicine_name") or "")
        )
        for m in extracted_meds
        if not _requires_verification(m)
        and (m.get("generic_name") or m.get("medicine_name"))
    ]

    enriched_meds = []
    for med in extracted_meds:
        enriched_med = med.copy()
        raw_gn = str(med.get("generic_name") or med.get("medicine_name") or "")
        gn = resolve_brand_to_generic(raw_gn)
        if gn and not med.get("generic_name"):
            enriched_med["generic_name"] = gn
        needs_verify = _requires_verification(enriched_med)

        # 1. Explain
        explain_text = explain_tier(med.get("dosage_parsed", {}))

        if needs_verify:
            enriched_med["excluded_from_interactions"] = True
            enriched_med["needs_verification"] = True
            enriched_med["needs_review"] = True
            enriched_med["verification_prompt"] = VERIFICATION_PROMPT_TEXT
            enriched_med["safety"] = {
                "tier": "VerifyRequired",
                "explain": explain_text,
                "inform": {"text": "", "citations": []},
                "alerts": [],
                "excluded_from_interactions": True,
                "verification_required": True,
                "verification_message": VERIFICATION_PROMPT_TEXT,
            }
            enriched_meds.append(enriched_med)
            continue

        # 2. Inform
        inform_data = await inform_tier(client, gn)

        # 3. Guide (only for confident or manually verified entries)
        alerts = await guide_tier(client, gn, profile, verified_med_names)

        # Determine overall safety tier assigned to this med
        if alerts:
            tier = "Guide"
        elif inform_data.get("text"):
            tier = "Inform"
        elif explain_text:
            tier = "Explain"
        else:
            tier = "None"

        enriched_med["excluded_from_interactions"] = False
        enriched_med["needs_verification"] = False
        enriched_med["safety"] = {
            "tier": tier,
            "explain": explain_text,
            "inform": inform_data,
            "alerts": alerts,
            "excluded_from_interactions": False,
            "verification_required": False,
        }
        # Backward compatibility for RAG context in meds list
        enriched_med["rag_context"] = inform_data.get("text", "")
        enriched_meds.append(enriched_med)

    return enriched_meds
