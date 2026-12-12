# Exposed Person Completeness Monitor

A portfolio project by **Isfaque Ansari**, built for the breach-response
completeness problem at a governed agentic-AI legal/cyber platform like
R3NQUIST: after a breach, prove the exposed-person list is complete and
deduplicated before lawyers sign it off. Missed person = legal risk.
Duplicate/wrong person = cost and trust damage.

## Honesty disclosure (read first)

**No synthetic persons. No leaked breach data. No real breach dataset is
used or claimed.** Measurement is on real public benchmarks and corpora:

| Layer | Real data | Role in this project |
|---|---|---|
| DBLP-ACM | 2,616 + 2,294 real bibliographic records, 12,363 labelled pairs, 2,220 golden matches | Ground-truth matching quality: precision / recall / F1, threshold, blocking |
| NCVR Durham County | 297,672 real NC voter-registration records (NC State Board of Elections public file) | Real person deduplication at scale; no duplicate ground truth in one snapshot |
| Enron Email Corpus | 3,000 real emails sampled from the CMU corpus mirror | Person mentions across custodians; research use, outputs hashed/masked |
| CUAD v1 | 510 real commercial contracts from SEC EDGAR, expert annotated, CC BY 4.0 (The Atticus Project) | Contract party extraction and entity resolution |

Breach notification, jurisdiction and deadline handling are **application
design**, measured here only through these real proxies. Raw NCVR/Enron
files are never shipped or committed; `download_data.py` reproduces them
locally and `.gitignore` excludes `data/raw/`.

Retrieved 2026-12-12. Sources: DeepMatcher/Leipzig DBLP-ACM benchmark
(pages.cs.wisc.edu), NC State Board of Elections `ncvoter32.zip` (Durham
County), Hugging Face `corbt/enron-emails` rows API (CMU Enron corpus,
research use — be sensitive to the privacy of the people involved),
Hugging Face `theatticusproject/cuad` (CUAD v1, CC BY 4.0).

## Verified results

**Benchmark matching (DBLP-ACM, ground truth)**
- Blocking: 6,001,104 possible pairs → 357,587 candidates (**94.041% reduction**),
  pair completeness **0.9937** of golden matches retained.
- Logistic model on title/author/venue/year similarity, threshold **0.60**
  chosen on validation F1, frozen for test.
- Test: precision **0.9668**, recall **0.9842**, F1 **0.9754**
  (TP 437, FP false merges 15, FN false splits 7).
- Entity-disjoint split F1 **0.9759** — no entity memorisation.

**Real person deduplication (NCVR Durham, 297,672 records)**
- Missing phone **48.09%** — phone cannot be a required field.
- Blocking → 140,677 candidate pairs (**99.9997% reduction**).
- Precision-first scoring: auto-merge ≥0.90 = **386 pairs**;
  human review queue 0.70–0.90 = **7,157 pairs** (238.6 hours at an assumed
  2 min/pair — assumption stated, not a measured saving).
- **371 duplicate clusters**, 749 records, max cluster size 4,
  **297,294 resolved persons**, duplicate reduction **0.127%**.
  Exact name + birth year alone goes to human review, never auto-merge.

**Real email corpus (Enron sample)**
- 3,000 emails, 30,636 person mentions, **6,367 unique email identities**,
  23 custodians reached by the stratified-offset sample (bias stated:
  corpus is custodian-sorted, full corpus has ~150 custodians),
  1,159 domains, top domain share 78.46%.
- 327 surname+initial variant groups covering 739 identities are review
  candidates, not automatic merges.

**Real contracts (CUAD)**
- 510 contracts, 2,459 party mentions, 1,930 unique party strings →
  **1,905 resolved entities**, 31 fuzzy merges, 166 entities in multiple contracts.

**Completeness / elusion**
- Production design: random sample of discarded pairs/documents, human
  labels, Wilson interval, estimated missed persons, sign-off gate.
- Shipped estimate uses a weak same-ID proxy and says so in
  `data/clean/elusion_estimate.csv`; the sign-off table keeps
  `elusion_sample_labelled = 0` as an open gate. That honesty is deliberate:
  completeness cannot be claimed from an unlabelled proxy.

## Method in depth

Data understanding and missingness per source; normalisation of names,
addresses, emails and organisation suffixes; Soundex + token blocking with
pair completeness; exact/fuzzy/token similarity features; transparent
logistic regression (no sklearn dependency) with validation-chosen
threshold; false-merge vs false-split error analysis; union-find clustering;
ambiguous review queue prioritised high/medium/low; elusion sampling design
with Wilson interval; audit-trail schema and versioned sign-off gates;
privacy handling by hashing identifiers, masking emails, truncating
geography to ZIP-3, and never writing raw personal data to outputs.

## How to run in VS Code

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_data.py
python build_analysis.py
streamlit run app.py
python -m pytest tests -q
```

Open `exposed_person_completeness_monitor.ipynb` (105 cells, executed) and
run top to bottom; it reads the masked clean CSVs with simple relative paths.

## Project structure

```
exposed_person_completeness_monitor.ipynb  105-cell executed notebook
app.py                                    Streamlit dashboard (masked)
matching.py                               similarity, logistic, hashing, union-find
download_data.py                          real dataset downloaders
build_analysis.py                         pipeline: raw -> masked clean + reports
data/clean/                               masked/aggregated CSV outputs
reports/kpi_summary.csv / .json           verified KPI summary
sql/completeness_queries.sql              8 queries over clean schema
tests/test_matching.py                    8 tests
DATA_DICTIONARY.md
```

## Interview talking points (R3NQUIST angle)

- "Your product is defensible outcomes. Completeness is a measurement
  problem: recall, elusion QA and audit trail, not detector F1 alone."
- "I measured matching on a real ground-truth benchmark first: F1 0.9754,
  then applied precision-first scoring to 297,672 real person records."
- "Exact name + birth year is not enough to auto-merge a notification list.
  Ambiguity goes to a prioritised human queue; lawyers sign a frozen version."
- "I do not claim completeness from a proxy. Elusion sampling with human
  labels is the sign-off gate, and my dashboard shows it open."
- "Privacy is designed in: hashed IDs, masked emails, raw data never shipped."

## Limitations

Bibliographic matching is cleaner than breach person data. NCVR one snapshot
has no duplicate ground truth, so cluster quality needs a labelled audit
sample. Enron is old, senior-management biased and research-use; the sample
reached 23 custodians. CUAD parties are organisations in SEC contracts, not
exposed persons. Jurisdiction/deadline fields are workflow design only.
