"""Download the real public datasets used by this project into data/raw/.

Raw files are NOT shipped in the project zip and must not be committed:
NCVR and Enron contain real personal information. Outputs of
build_analysis.py are aggregated / hashed / masked.

Sources
-------
1. DBLP-ACM entity-matching benchmark (DeepMatcher / Leipzig benchmark).
   Bibliographic records with labelled match pairs.
2. NCVR: North Carolina State Board of Elections voter file, Durham County
   (county 32). Real public voter-registration records, no ground-truth
   duplicate labels in a single snapshot.
3. Enron Email Corpus sample via the Hugging Face datasets-server rows API
   (corbt/enron-emails mirror of the CMU corpus). Research use; be sensitive
   to the privacy of the people involved.
4. CUAD v1 (The Atticus Project, CC BY 4.0): 510 real commercial contracts
   sourced from SEC EDGAR, expert annotated.
"""
import json
import os
import time

import requests

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")

FILES = {
    "dblp_tableA.csv": "https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/Structured/DBLP-ACM/exp_data/tableA.csv",
    "dblp_tableB.csv": "https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/Structured/DBLP-ACM/exp_data/tableB.csv",
    "dblp_train.csv": "https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/Structured/DBLP-ACM/exp_data/train.csv",
    "dblp_valid.csv": "https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/Structured/DBLP-ACM/exp_data/valid.csv",
    "dblp_test.csv": "https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/Structured/DBLP-ACM/exp_data/test.csv",
    "ncvoter32.zip": "https://s3.amazonaws.com/dl.ncsbe.gov/data/ncvoter32.zip",
    "CUAD_v1.json": "https://huggingface.co/datasets/theatticusproject/cuad/resolve/main/CUAD_v1/CUAD_v1.json",
}


def download_file(name, url):
    path = os.path.join(RAW, name)
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        print(name, "already present", os.path.getsize(path))
        return
    print("downloading", name)
    with requests.get(url, timeout=180, stream=True) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    print(name, os.path.getsize(path), "bytes")


def download_enron_sample(offsets=range(0, 300000, 10000), page=100):
    """Stratified sample of real Enron emails through the rows API."""
    path = os.path.join(RAW, "enron_sample.json")
    rows = json.load(open(path)) if os.path.exists(path) else []
    done = {r.get("_offset") for r in rows}
    for off in offsets:
        if off in done:
            continue
        for attempt in range(3):
            try:
                url = ("https://datasets-server.huggingface.co/rows?"
                       "dataset=corbt%2Fenron-emails&config=default&split=train"
                       f"&offset={off}&length={page}")
                r = requests.get(url, timeout=60)
                r.raise_for_status()
                new = [x["row"] for x in r.json()["rows"]]
                for x in new:
                    x["_offset"] = off
                rows += new
                json.dump(rows, open(path, "w"))
                print("enron offset", off, "total", len(rows))
                break
            except Exception as exc:  # network hiccup: retry, keep checkpoint
                print("retry", off, attempt, type(exc).__name__)
                time.sleep(3)
    print("enron sample rows", len(rows))


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    for name, url in FILES.items():
        download_file(name, url)
    download_enron_sample()
    print("Done. Raw data in", RAW, "- do not commit or share raw NCVR/Enron files.")
