# Data Dictionary

All shipped tables are masked/aggregated. Raw NCVR/Enron data is local only
(`data/raw/`, gitignored, reproduced by `download_data.py`).

## Sources (retrieved 2026-12-12)

| Source | Licence / terms | Rows used |
|---|---|---|
| DBLP-ACM (DeepMatcher / Leipzig benchmark) | Public research benchmark | 2,616 + 2,294 records, 12,363 labelled pairs |
| NCVR Durham County voter file (NC State Board of Elections) | Public voter-registration file; personal data, handle with care | 297,672 records |
| Enron Email Corpus (CMU, via HF mirror) | Research use; privacy-sensitive | 3,000 sampled emails |
| CUAD v1 (The Atticus Project) | CC BY 4.0; contracts from SEC EDGAR | 510 contracts |

## Clean tables

- `benchmark_profile.csv` — DBLP/ACM row counts, missingness, year range.
- `benchmark_pairs_scored.csv` — labelled pairs, similarity features, model
  score, prediction, outcome (TP / FP_false_merge / FN_false_split / TN).
- `threshold_curve.csv` — validation precision/recall/F1 by threshold.
- `ncvr_profile.csv` — NCVR coverage, missingness, duplicate indicators.
- `review_queue_masked.csv` — ambiguous NCVR pairs 0.70–0.90, hashed record
  IDs, similarity features, city, ZIP-3, priority. No names/addresses/phones.
- `ncvr_clusters_masked.csv` — duplicate clusters, hashed cluster ID, size,
  city count, ZIP-3, status codes.
- `elusion_estimate.csv` — discarded-band proxy estimate with Wilson interval
  and explicit weak-proxy note.
- `enron_person_mentions_masked.csv` — hashed email identity, masked email,
  domain, surname token, mention and custodian counts.
- `enron_custodian_summary.csv` — hashed custodian, persons seen, mentions.
- `enron_domain_summary.csv` — domain mention counts.
- `cuad_party_mentions.csv` — contract, normalised party, resolved entity ID.
- `cuad_parties_resolved.csv` — resolved organisation entities, contract and
  mention counts, name variants, example party (public contract party).
- `audit_log_schema_sample.csv` — governance audit event schema example.
- `signoff_readiness.csv` — sign-off KPI gates, including open elusion gate.

## Privacy rules

Identifiers are SHA-256 hashed with a prefix; emails masked to first letter
plus domain; geography truncated to ZIP-3 in pair/cluster outputs; phone
numbers only ever hashed for blocking and never written; no raw names,
street addresses, phone numbers or email bodies in shipped outputs.
