# Medical Corpus Expansion To-Do List

Generated: `2026-12-08T15:03:10.105652+00:00` | KB Version: `20261208T150226Z-39d96048222f` | Recall@5: `87.5%` | Not-Found Rate: `0.0%`

## Per-Domain Retrieval Metrics

| Domain | Queries | Recall@k | Not-Found Rate | Configured Min Score |
| --- | ---: | ---: | ---: | ---: |
| `lab_test` | 5 | 80.0% | 0.0% | 0.60 |
| `medication` | 6 | 100.0% | 0.0% | 0.50 |
| `oncology_pathology` | 6 | 83.3% | 0.0% | 0.60 |
| `radiology` | 3 | 100.0% | 0.0% | 0.60 |
| `shorthand` | 4 | 75.0% | 0.0% | 0.50 |

## Low-Recall & Missing Terms Backlog

- [ ] **oncology_pathology** — `tumor budding` (`status=low_recall_mismatch`, `top_score=0.747`): add curated approved-licence summary covering keywords `tumor, budding`.
- [ ] **lab_test** — `NT-proBNP` (`status=low_recall_mismatch`, `top_score=0.663`): add curated approved-licence summary covering keywords `bnp, natriuretic`.
- [ ] **shorthand** — `1-0-1` (`status=low_recall_mismatch`, `top_score=0.663`): add curated approved-licence summary covering keywords `morning, night`.
