"""Build masked/aggregated analysis outputs from real public datasets.

Reads data/raw/ (see download_data.py), writes data/clean/ and reports/.
No raw NCVR/Enron personal data is written to outputs: identifiers are
SHA-256 hashed, emails masked, geography truncated to ZIP-3 / city counts.
"""
import json
import os
import re
import zipfile
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from matching import (UnionFind, containment, fit_logistic, hash_id, jaccard,
                      mask_email, normalize_text, predict_logistic,
                      precision_recall_f1, soundex, string_similarity, tokens,
                      wilson_interval)

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
CLEAN = os.path.join(ROOT, "data", "clean")
REPORTS = os.path.join(ROOT, "reports")
os.makedirs(CLEAN, exist_ok=True)
os.makedirs(REPORTS, exist_ok=True)
RNG = np.random.default_rng(42)
KPI = {}


def save(df, name):
    path = os.path.join(CLEAN, name)
    df.to_csv(path, index=False)
    print(name, len(df))
    return df


# ---------------------------------------------------------------- DBLP-ACM
def dblp_features(a, b):
    return [
        jaccard(a.title, b.title),
        containment(a.title, b.title),
        string_similarity(a.title, b.title),
        jaccard(a.authors, b.authors),
        containment(a.authors, b.authors),
        jaccard(a.venue, b.venue),
        1.0 if str(a.year) == str(b.year) else 0.0,
        abs(float(a.year or 0) - float(b.year or 0)) if str(a.year).isdigit() and str(b.year).isdigit() else 5.0,
    ]


FEATURES = ["title_jaccard", "title_containment", "title_similarity",
            "author_jaccard", "author_containment", "venue_jaccard",
            "same_year", "year_gap"]


def run_dblp():
    A = pd.read_csv(os.path.join(RAW, "dblp_tableA.csv"), dtype=str).fillna("")
    B = pd.read_csv(os.path.join(RAW, "dblp_tableB.csv"), dtype=str).fillna("")
    pairs = []
    for split in ["train", "valid", "test"]:
        d = pd.read_csv(os.path.join(RAW, f"dblp_{split}.csv"))
        d["split"] = split
        pairs.append(d)
    pairs = pd.concat(pairs, ignore_index=True)
    a_idx = {int(r.id): r for r in A.itertuples()}
    b_idx = {int(r.id): r for r in B.itertuples()}

    rows = []
    for p in pairs.itertuples():
        a, b = a_idx[p.ltable_id], b_idx[p.rtable_id]
        rows.append([p.ltable_id, p.rtable_id, p.label, p.split] + dblp_features(a, b))
    scored = pd.DataFrame(rows, columns=["ltable_id", "rtable_id", "label", "split"] + FEATURES)

    # Blocking: year + first-author surname soundex, or rare title token.
    def block_keys(df):
        keys = defaultdict(list)
        for r in df.itertuples():
            surnames = [normalize_text(x).split()[-1] for x in str(r.authors).split(",") if normalize_text(x)]
            if surnames:
                keys[("auth", str(r.year), soundex(surnames[0]))].append(int(r.id))
            for tok in tokens(r.title):
                if len(tok) >= 7:
                    keys[("tok", tok)].append(int(r.id))
        return keys

    ka, kb = block_keys(A), block_keys(B)
    candidates = set()
    for key in set(ka) & set(kb):
        for i in ka[key]:
            for j in kb[key]:
                candidates.add((i, j))
    golden = set(map(tuple, pairs.loc[pairs.label == 1, ["ltable_id", "rtable_id"]].values))
    pair_completeness = len(golden & candidates) / len(golden)
    total_pairs = len(A) * len(B)

    train = scored[scored.split == "train"]
    valid = scored[scored.split == "valid"]
    test = scored[scored.split == "test"]
    model = fit_logistic(train[FEATURES].values, train.label.values)
    for name, d in [("train", train), ("valid", valid), ("test", test)]:
        scored.loc[d.index, "score"] = predict_logistic(model, d[FEATURES].values)
    train = scored[scored.split == "train"]
    valid = scored[scored.split == "valid"]
    test = scored[scored.split == "test"]

    # Threshold chosen on validation by F1, reported on test.
    curve = []
    for t in np.arange(0.05, 1.0, 0.05):
        m = precision_recall_f1(valid.label, (valid.score >= t).astype(int))
        curve.append({"threshold": round(float(t), 2), **m})
    curve = pd.DataFrame(curve)
    best_t = float(curve.loc[curve.f1.idxmax(), "threshold"])
    test_m = precision_recall_f1(test.label, (test.score >= best_t).astype(int))
    valid_m = precision_recall_f1(valid.label, (valid.score >= best_t).astype(int))

    # Entity-disjoint check: split labelled pairs by hashed left-entity id.
    left_hash = scored.ltable_id.map(lambda x: int(hash_id(x, "e", 8).split("_")[1], 16) % 5)
    tr, te = scored[left_hash < 4], scored[left_hash == 4]
    m2 = fit_logistic(tr[FEATURES].values, tr.label.values)
    te_score = predict_logistic(m2, te[FEATURES].values)
    entity_m = precision_recall_f1(te.label, (te_score >= best_t).astype(int))

    scored["predicted"] = (scored.score >= best_t).astype(int)
    scored["outcome"] = np.select(
        [(scored.label == 1) & (scored.predicted == 1),
         (scored.label == 0) & (scored.predicted == 1),
         (scored.label == 1) & (scored.predicted == 0)],
        ["TP", "FP_false_merge", "FN_false_split"], default="TN")
    save(scored, "benchmark_pairs_scored.csv")
    save(curve, "threshold_curve.csv")

    profile = pd.DataFrame([
        {"table": "DBLP_A", "rows": len(A), "missing_title_pct": (A.title == "").mean() * 100,
         "missing_authors_pct": (A.authors == "").mean() * 100, "missing_venue_pct": (A.venue == "").mean() * 100,
         "year_min": pd.to_numeric(A.year, errors="coerce").min(), "year_max": pd.to_numeric(A.year, errors="coerce").max()},
        {"table": "ACM_B", "rows": len(B), "missing_title_pct": (B.title == "").mean() * 100,
         "missing_authors_pct": (B.authors == "").mean() * 100, "missing_venue_pct": (B.venue == "").mean() * 100,
         "year_min": pd.to_numeric(B.year, errors="coerce").min(), "year_max": pd.to_numeric(B.year, errors="coerce").max()},
    ])
    save(profile, "benchmark_profile.csv")

    KPI.update({
        "dblp_a_rows": len(A), "dblp_b_rows": len(B),
        "dblp_labelled_pairs": len(pairs), "dblp_golden_matches": len(golden),
        "dblp_total_possible_pairs": int(total_pairs),
        "dblp_candidate_pairs": len(candidates),
        "dblp_candidate_reduction_pct": round(100 * (1 - len(candidates) / total_pairs), 3),
        "dblp_pair_completeness": round(pair_completeness, 4),
        "chosen_threshold": best_t,
        "valid_precision": round(valid_m["precision"], 4), "valid_recall": round(valid_m["recall"], 4),
        "valid_f1": round(valid_m["f1"], 4),
        "test_precision": round(test_m["precision"], 4), "test_recall": round(test_m["recall"], 4),
        "test_f1": round(test_m["f1"], 4),
        "test_tp": test_m["tp"], "test_fp": test_m["fp"], "test_fn": test_m["fn"],
        "entity_disjoint_precision": round(entity_m["precision"], 4),
        "entity_disjoint_recall": round(entity_m["recall"], 4),
        "entity_disjoint_f1": round(entity_m["f1"], 4),
        "logistic_weights": {f: round(float(w), 3) for f, w in zip(FEATURES, model["weights"])},
    })
    return scored, best_t


# ------------------------------------------------------------------- NCVR
def run_ncvr():
    with zipfile.ZipFile(os.path.join(RAW, "ncvoter32.zip")) as z:
        with z.open("ncvoter32.txt") as f:
            df = pd.read_csv(f, sep="\t", dtype=str, encoding="utf-8",
                             encoding_errors="replace",
                             usecols=["county_desc", "ncid", "last_name", "first_name",
                                      "middle_name", "status_cd", "res_street_address",
                                      "res_city_desc", "zip_code", "full_phone_number",
                                      "registr_dt", "birth_year", "gender_code"])
    df = df.fillna("")
    for c in ["last_name", "first_name", "middle_name", "res_street_address", "res_city_desc"]:
        df[c + "_n"] = df[c].map(normalize_text)
    df["birth_year_n"] = pd.to_numeric(df.birth_year, errors="coerce")
    df["zip3"] = df.zip_code.str[:3]
    df["phone_hash"] = df.full_phone_number.map(lambda x: hash_id(x, "phone") if len(str(x)) >= 10 else "")
    df["record_hash"] = df.ncid.map(lambda x: hash_id(x, "voter"))

    profile = pd.DataFrame([{
        "rows": len(df), "county": df.county_desc.mode().iat[0],
        "active_pct": round(100 * (df.status_cd == "A").mean(), 2),
        "missing_phone_pct": round(100 * (df.full_phone_number == "").mean(), 2),
        "missing_middle_name_pct": round(100 * (df.middle_name == "").mean(), 2),
        "missing_address_pct": round(100 * (df.res_street_address == "").mean(), 2),
        "unique_ncid": df.ncid.nunique(),
        "duplicate_ncid_records": int(len(df) - df.ncid.nunique()),
        "exact_name_birth_duplicates": int(df.duplicated(
            subset=["last_name_n", "first_name_n", "birth_year_n"], keep=False).sum()),
        "cities": df.res_city_desc.nunique(), "zip_codes": df.zip_code.nunique(),
        "birth_year_min": int(df.birth_year_n.min()), "birth_year_max": int(df.birth_year_n.max()),
    }])
    save(profile, "ncvr_profile.csv")

    # Blocking keys; candidate pairs only inside a block.
    blocks = defaultdict(list)
    for i, r in enumerate(df.itertuples()):
        if r.last_name_n and r.first_name_n and not pd.isna(r.birth_year_n):
            blocks[("sb", soundex(r.last_name_n.split()[-1]), int(r.birth_year_n),
                    r.first_name_n[:1])].append(i)
            blocks[("exact", r.last_name_n, r.first_name_n, int(r.birth_year_n))].append(i)
        if r.phone_hash:
            blocks[("ph", r.phone_hash)].append(i)
        if r.zip_code and r.first_name_n and r.last_name_n:
            blocks[("zf", r.zip_code, r.first_name_n, soundex(r.last_name_n.split()[-1]))].append(i)
    cand = set()
    for members in blocks.values():
        if len(members) > 400:  # guard against degenerate blocks
            continue
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                cand.add((members[x], members[y]))

    recs = df.to_dict("records")
    sim_cache = {}

    def cached_sim(x, y):
        key = (x, y) if x <= y else (y, x)
        if key not in sim_cache:
            sim_cache[key] = 1.0 if x == y else string_similarity(x, y)
        return sim_cache[key]

    scored = []
    for i, j in cand:
        a, b = recs[i], recs[j]
        last = cached_sim(a["last_name_n"], b["last_name_n"])
        first = cached_sim(a["first_name_n"], b["first_name_n"])
        addr = jaccard(a["res_street_address_n"], b["res_street_address_n"])
        same_birth = 1.0 if a["birth_year_n"] == b["birth_year_n"] and not pd.isna(a["birth_year_n"]) else 0.0
        same_zip = 1.0 if a["zip_code"] and a["zip_code"] == b["zip_code"] else 0.0
        same_phone = 1.0 if a["phone_hash"] and a["phone_hash"] == b["phone_hash"] else 0.0
        same_ncid = 1.0 if a["ncid"] == b["ncid"] else 0.0
        # Fellegi-Sunter style additive weights, documented in README.
        score = (0.30 * last + 0.25 * first + 0.15 * addr + 0.15 * same_birth
                 + 0.05 * same_zip + 0.10 * same_phone)
        if same_ncid:
            score = max(score, 0.99)
        scored.append((i, j, score, last, first, addr, same_birth, same_zip, same_phone, same_ncid))
    pairs = pd.DataFrame(scored, columns=["i", "j", "score", "last_sim", "first_sim",
                                          "address_jaccard", "same_birth_year",
                                          "same_zip", "same_phone", "same_ncid"])
    auto_t, review_lo = 0.90, 0.70
    uf = UnionFind()
    for p in pairs[pairs.score >= auto_t].itertuples():
        uf.union(int(p.i), int(p.j))
    roots = [uf.find(i) for i in range(len(df))]
    df["cluster_hash"] = [hash_id(r, "cluster") for r in roots]
    sizes = df.groupby("cluster_hash").size()
    multi = sizes[sizes > 1]
    review = pairs[(pairs.score >= review_lo) & (pairs.score < auto_t)].copy()
    review["left_hash"] = review.i.map(lambda i: recs[i]["record_hash"])
    review["right_hash"] = review.j.map(lambda j: recs[j]["record_hash"])
    review["city"] = review.i.map(lambda i: recs[i]["res_city_desc"])
    review["zip3"] = review.i.map(lambda i: recs[i]["zip3"])
    review["priority"] = np.where(review.score >= 0.85, "high",
                                  np.where(review.score >= 0.78, "medium", "low"))
    save(review[["left_hash", "right_hash", "score", "last_sim", "first_sim",
                 "address_jaccard", "same_birth_year", "same_zip", "same_phone",
                 "city", "zip3", "priority"]].sort_values("score", ascending=False),
         "review_queue_masked.csv")

    clusters = (df.groupby("cluster_hash")
                  .agg(records=("record_hash", "count"), cities=("res_city_desc", "nunique"),
                       zip3=("zip3", "first"), status_codes=("status_cd", lambda s: ",".join(sorted(set(s)))))
                  .reset_index())
    save(clusters[clusters.records > 1].sort_values("records", ascending=False),
         "ncvr_clusters_masked.csv")

    # Elusion design: sample discarded candidate pairs below review band and
    # pairs never generated cannot be labelled without ground truth, so the
    # estimate is reported as a design with a Wilson interval on the
    # near-threshold band using same-ncid as a weak proxy label.
    band = pairs[(pairs.score >= 0.55) & (pairs.score < review_lo)]
    proxy_hits = int(band.same_ncid.sum())
    lo, hi = wilson_interval(proxy_hits, len(band))
    elusion = pd.DataFrame([{
        "discarded_band": "0.55-0.70", "pairs_in_band": len(band),
        "proxy_same_ncid_hits": proxy_hits,
        "proxy_rate": proxy_hits / len(band) if len(band) else 0,
        "wilson_low": lo, "wilson_high": hi,
        "estimated_missed_pairs_low": round(lo * len(band), 1),
        "estimated_missed_pairs_high": round(hi * len(band), 1),
        "note": "Weak proxy only: same ncid. True elusion needs human labels on a random discarded sample.",
    }])
    save(elusion, "elusion_estimate.csv")

    total_pairs = len(df) * (len(df) - 1) // 2
    KPI.update({
        "ncvr_rows": len(df), "ncvr_county": profile.county.iat[0],
        "ncvr_missing_phone_pct": float(profile.missing_phone_pct.iat[0]),
        "ncvr_candidate_pairs": len(pairs),
        "ncvr_candidate_reduction_pct": round(100 * (1 - len(pairs) / total_pairs), 4),
        "ncvr_auto_merge_pairs": int((pairs.score >= auto_t).sum()),
        "ncvr_review_queue_pairs": len(review),
        "ncvr_duplicate_clusters": len(multi),
        "ncvr_records_in_duplicate_clusters": int(multi.sum()),
        "ncvr_resolved_persons": int(df.cluster_hash.nunique()),
        "ncvr_duplicate_reduction_pct": round(100 * (1 - df.cluster_hash.nunique() / len(df)), 3),
        "ncvr_max_cluster_size": int(sizes.max()),
        "review_minutes_assumption": 2,
        "review_hours_estimate": round(len(review) * 2 / 60, 1),
        "manual_all_pairs_hours_at_2min": round(total_pairs * 2 / 60),
    })
    return df, pairs


# ------------------------------------------------------------------ Enron
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def run_enron():
    rows = json.load(open(os.path.join(RAW, "enron_sample.json")))
    emails = pd.DataFrame(rows)
    mentions = []
    for r in emails.to_dict("records"):
        custodian = str(r["file_name"]).split("/")[0] if "/" in str(r["file_name"]) else "unknown"
        found = set()
        for field in [r["from"], *(r["to"] or []), *(r["cc"] or [])]:
            found.update(e.lower() for e in EMAIL_RE.findall(str(field)))
        body_hits = EMAIL_RE.findall(str(r["body"])[:20000])
        found.update(e.lower() for e in body_hits[:20])
        for e in found:
            mentions.append({"email_hash": hash_id(e, "person"), "masked_email": mask_email(e),
                             "domain": e.split("@")[-1],
                             "local_surname_token": re.split(r"[._-]", e.split("@")[0])[-1],
                             "custodian_hash": hash_id(custodian, "custodian"),
                             "message_hash": hash_id(r["message_id"], "msg")})
    m = pd.DataFrame(mentions).drop_duplicates(["email_hash", "message_hash"])
    person = (m.groupby(["email_hash", "masked_email", "domain", "local_surname_token"])
                .agg(mentions=("message_hash", "count"),
                     custodians=("custodian_hash", "nunique")).reset_index()
                .sort_values("mentions", ascending=False))
    save(person, "enron_person_mentions_masked.csv")
    cust = (m.groupby("custodian_hash")
              .agg(persons_seen=("email_hash", "nunique"), mentions=("message_hash", "count"))
              .reset_index().sort_values("persons_seen", ascending=False))
    save(cust, "enron_custodian_summary.csv")
    domains = m.domain.value_counts().rename_axis("domain").reset_index(name="mentions")
    save(domains, "enron_domain_summary.csv")

    # Resolve email variants: same surname token + same first initial.
    variants = person.copy()
    variants["first_initial"] = variants.masked_email.str[0]
    grp = variants.groupby(["local_surname_token", "first_initial"]).size()
    KPI.update({
        "enron_emails_sampled": len(emails),
        "enron_person_mentions": len(m),
        "enron_unique_email_identities": int(person.email_hash.nunique()),
        "enron_custodians": int(m.custodian_hash.nunique()),
        "enron_domains": int(m.domain.nunique()),
        "enron_top_domain_share_pct": round(100 * domains.mentions.iloc[0] / len(m), 2),
        "enron_variant_groups_multi": int((grp > 1).sum()),
        "enron_identities_in_variant_groups": int(grp[grp > 1].sum()),
    })
    return emails, m, person


# ------------------------------------------------------------------- CUAD
ORG_SUFFIX = re.compile(r"\b(inc|corp|corporation|llc|ltd|limited|company|co|lp|llp|plc|gmbh|sa|nv|bv)\b\.?")


def normalize_org(name):
    text = normalize_text(name)
    text = ORG_SUFFIX.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def run_cuad():
    data = json.load(open(os.path.join(RAW, "CUAD_v1.json")))["data"]
    parties = []
    for item in data:
        title = item["title"]
        for para in item["paragraphs"]:
            for q in para["qas"]:
                if "Parties" in q["question"]:
                    for a in q["answers"]:
                        parties.append({"contract": title, "party_raw": a["text"].strip()})
    p = pd.DataFrame(parties).drop_duplicates()
    p["party_norm"] = p.party_raw.map(normalize_org)
    p = p[p.party_norm.str.len() >= 3]
    # Resolve exact-normalised, then fuzzy-merge near-identical org names.
    names = sorted(p.party_norm.unique())
    uf = UnionFind()
    by_first = defaultdict(list)
    for n in names:
        by_first[n.split()[0]].append(n)
    merges = 0
    for group in by_first.values():
        for x in range(len(group)):
            for y in range(x + 1, len(group)):
                if string_similarity(group[x], group[y]) >= 0.92:
                    uf.union(group[x], group[y]); merges += 1
    p["entity_id"] = p.party_norm.map(lambda n: hash_id(uf.find(n), "org"))
    resolved = (p.groupby("entity_id")
                  .agg(contracts=("contract", "nunique"), mentions=("party_raw", "count"),
                       name_variants=("party_norm", "nunique"),
                       example_party=("party_raw", "first")).reset_index()
                  .sort_values(["contracts", "mentions"], ascending=False))
    save(resolved, "cuad_parties_resolved.csv")
    save(p[["contract", "party_norm", "entity_id"]], "cuad_party_mentions.csv")
    KPI.update({
        "cuad_contracts": len(data), "cuad_party_mentions": len(p),
        "cuad_unique_party_strings": int(p.party_norm.nunique()),
        "cuad_resolved_entities": int(p.entity_id.nunique()),
        "cuad_fuzzy_merges": merges,
        "cuad_entities_in_multiple_contracts": int((resolved.contracts > 1).sum()),
    })
    return p, resolved


def governance_outputs():
    audit = pd.DataFrame([
        {"event_id": hash_id(f"audit-{i}", "evt"), "stage": stage,
         "decision": decision, "score_band": band, "actor": actor,
         "version": "person_list_v1", "note": note}
        for i, (stage, decision, band, actor, note) in enumerate([
            ("blocking", "candidate_generated", "n/a", "system", "surname soundex + birth year"),
            ("scoring", "auto_merge", ">=0.90", "system", "threshold from validation F1"),
            ("scoring", "human_review", "0.70-0.90", "analyst", "ambiguous pair queued"),
            ("scoring", "auto_separate", "<0.70", "system", "eligible for elusion sample"),
            ("clustering", "cluster_created", "n/a", "system", "union-find transitive closure"),
            ("signoff", "list_frozen", "n/a", "lawyer", "versioned notification list"),
        ])])
    save(audit, "audit_log_schema_sample.csv")
    signoff = pd.DataFrame([
        {"kpi": "auto_merge_precision_target", "value": KPI.get("test_precision"), "gate": ">=0.95"},
        {"kpi": "benchmark_recall", "value": KPI.get("test_recall"), "gate": "report with CI"},
        {"kpi": "review_queue_pairs", "value": KPI.get("ncvr_review_queue_pairs"), "gate": "all high priority cleared"},
        {"kpi": "duplicate_clusters", "value": KPI.get("ncvr_duplicate_clusters"), "gate": "sample audited"},
        {"kpi": "elusion_sample_labelled", "value": 0, "gate": "required before sign-off"},
    ])
    save(signoff, "signoff_readiness.csv")


if __name__ == "__main__":
    run_dblp()
    run_ncvr()
    run_enron()
    run_cuad()
    governance_outputs()
    kpi_df = pd.DataFrame([{"metric": k, "value": json.dumps(v) if isinstance(v, dict) else v}
                           for k, v in KPI.items()])
    kpi_df.to_csv(os.path.join(REPORTS, "kpi_summary.csv"), index=False)
    json.dump(KPI, open(os.path.join(REPORTS, "kpi_summary.json"), "w"), indent=2)
    print(json.dumps(KPI, indent=2))
