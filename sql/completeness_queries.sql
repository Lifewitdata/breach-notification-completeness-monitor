-- Exposed Person Completeness Monitor: SQL over the masked clean schema.
-- Tables map 1:1 to data/clean/*.csv. No raw personal data in these tables.

-- 1. Benchmark outcome counts at the chosen threshold
SELECT outcome, COUNT(*) AS pairs
FROM benchmark_pairs_scored
WHERE split = 'test'
GROUP BY outcome
ORDER BY pairs DESC;

-- 2. False merges: highest-score errors first (wrong-person risk)
SELECT ltable_id, rtable_id, score, title_jaccard, author_jaccard
FROM benchmark_pairs_scored
WHERE outcome = 'FP_false_merge'
ORDER BY score DESC
LIMIT 50;

-- 3. False splits: missed matches closest to threshold (missed-person risk)
SELECT ltable_id, rtable_id, score, title_jaccard, author_jaccard
FROM benchmark_pairs_scored
WHERE outcome = 'FN_false_split'
ORDER BY score DESC
LIMIT 50;

-- 4. Review queue by priority and city
SELECT priority, city, COUNT(*) AS pairs, AVG(score) AS avg_score
FROM review_queue_masked
GROUP BY priority, city
ORDER BY pairs DESC;

-- 5. Largest duplicate clusters needing audit sample
SELECT cluster_hash, records, cities, zip3, status_codes
FROM ncvr_clusters_masked
ORDER BY records DESC
LIMIT 50;

-- 6. Persons seen across many custodians (completeness by source)
SELECT email_hash, masked_email, domain, mentions, custodians
FROM enron_person_mentions_masked
ORDER BY custodians DESC, mentions DESC
LIMIT 50;

-- 7. Contract parties appearing in multiple contracts
SELECT entity_id, example_party, contracts, mentions, name_variants
FROM cuad_parties_resolved
WHERE contracts > 1
ORDER BY contracts DESC, mentions DESC;

-- 8. Sign-off gates not yet satisfied
SELECT kpi, value, gate
FROM signoff_readiness
WHERE kpi = 'elusion_sample_labelled';
