"""Streamlit dashboard: masked outputs only, no raw personal data."""
import json
import os

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(ROOT, "data", "clean")
REPORTS = os.path.join(ROOT, "reports")

st.set_page_config(page_title="Exposed Person Completeness Monitor", layout="wide")
st.title("Exposed Person Completeness Monitor")
st.caption("Real benchmark + real corpus data. Identifiers are hashed, emails masked. "
           "No real breach data is used anywhere in this project.")

kpi = json.load(open(os.path.join(REPORTS, "kpi_summary.json")))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Benchmark test F1", kpi["test_f1"])
c2.metric("Benchmark precision", kpi["test_precision"])
c3.metric("Benchmark recall", kpi["test_recall"])
c4.metric("Chosen threshold", kpi["chosen_threshold"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("NCVR records", f"{kpi['ncvr_rows']:,}")
c2.metric("Resolved persons", f"{kpi['ncvr_resolved_persons']:,}")
c3.metric("Duplicate clusters", f"{kpi['ncvr_duplicate_clusters']:,}")
c4.metric("Review queue pairs", f"{kpi['ncvr_review_queue_pairs']:,}")

st.subheader("Threshold curve (validation)")
curve = pd.read_csv(os.path.join(CLEAN, "threshold_curve.csv"))
st.line_chart(curve.set_index("threshold")[["precision", "recall", "f1"]])
st.dataframe(curve, use_container_width=True)

st.subheader("Human review queue (masked, highest score first)")
queue = pd.read_csv(os.path.join(CLEAN, "review_queue_masked.csv"))
priority = st.selectbox("Priority", ["all", "high", "medium", "low"])
view = queue if priority == "all" else queue[queue.priority == priority]
st.write(f"{len(view):,} pairs")
st.dataframe(view.head(200), use_container_width=True)

st.subheader("Completeness / elusion estimate")
st.dataframe(pd.read_csv(os.path.join(CLEAN, "elusion_estimate.csv")), use_container_width=True)
st.info("True elusion needs human labels on a random sample of discarded pairs. "
        "The shipped estimate uses a weak same-ID proxy and says so.")

st.subheader("Entity explorer (hashed clusters)")
clusters = pd.read_csv(os.path.join(CLEAN, "ncvr_clusters_masked.csv"))
st.dataframe(clusters.head(200), use_container_width=True)

st.subheader("Enron person mentions (masked)")
persons = pd.read_csv(os.path.join(CLEAN, "enron_person_mentions_masked.csv"))
st.dataframe(persons.head(100), use_container_width=True)

st.subheader("CUAD resolved contract parties")
parties = pd.read_csv(os.path.join(CLEAN, "cuad_parties_resolved.csv"))
st.dataframe(parties.head(100), use_container_width=True)

st.subheader("Sign-off readiness gates")
st.dataframe(pd.read_csv(os.path.join(CLEAN, "signoff_readiness.csv")), use_container_width=True)
