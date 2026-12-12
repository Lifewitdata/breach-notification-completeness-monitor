"""Matching utilities for Exposed Person Completeness Monitor.

Pure standard-library + numpy helpers so the project runs anywhere.
No raw personal data is stored by these functions; callers hash identifiers
before writing outputs.
"""
import hashlib
import math
import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np


def normalize_text(value):
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokens(value):
    return set(normalize_text(value).split())


def jaccard(a, b):
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def containment(a, b):
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def string_similarity(a, b):
    a, b = normalize_text(a), normalize_text(b)
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def soundex(word):
    word = re.sub(r"[^A-Z]", "", str(word).upper())
    if not word:
        return ""
    codes = {**dict.fromkeys("BFPV", "1"), **dict.fromkeys("CGJKQSXZ", "2"),
             **dict.fromkeys("DT", "3"), "L": "4", **dict.fromkeys("MN", "5"), "R": "6"}
    first, prev, out = word[0], codes.get(word[0], ""), [word[0]]
    for ch in word[1:]:
        code = codes.get(ch, "")
        if code and code != prev:
            out.append(code)
        if ch not in "HW":
            prev = code
        if len(out) == 4:
            break
    return "".join(out).ljust(4, "0")[:4]


def hash_id(value, prefix="id", length=12):
    digest = hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def mask_email(email):
    email = str(email).strip().lower()
    if "@" not in email:
        return hash_id(email, "person")
    local, domain = email.split("@", 1)
    return f"{local[:1]}***@{domain}"


def precision_recall_f1(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1}


def fit_logistic(X, y, epochs=800, lr=0.5, l2=0.001):
    """Small transparent logistic regression (no sklearn dependency)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = (X - mu) / sd
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(epochs):
        z = Xs @ w + b
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        err = p - y
        w -= lr * (Xs.T @ err / len(y) + l2 * w)
        b -= lr * err.mean()
    return {"weights": w, "bias": b, "mu": mu, "sd": sd}


def predict_logistic(model, X):
    X = np.asarray(X, dtype=float)
    Xs = (X - model["mu"]) / model["sd"]
    z = Xs @ model["weights"] + model["bias"]
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def wilson_interval(successes, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra
