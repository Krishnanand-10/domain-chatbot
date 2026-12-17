"""Pure-Python TF-IDF and keyword retrieval for the university FAQ knowledge base."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "the",
        "their",
        "there",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization with stopword removal."""
    tokens = _TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in tokens if tok not in _STOPWORDS]
    return filtered if filtered else tokens


def _resolve_faq_path(faq_path: str | Path) -> Path:
    """Resolve an FAQ path against CWD or the project root."""
    candidate = Path(faq_path)
    if candidate.is_absolute():
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"FAQ file not found: {candidate}")

    if candidate.is_file():
        return candidate.resolve()

    project_root = Path(__file__).resolve().parents[2]
    root_candidate = project_root / candidate
    if root_candidate.is_file():
        return root_candidate

    raise FileNotFoundError(
        f"FAQ file not found at '{candidate}' or '{root_candidate}'"
    )


class KnowledgeBase:
    """In-memory university FAQ store with pure-Python TF-IDF + keyword search."""

    def __init__(self, faq_path: str | Path = "data/university_faq.json") -> None:
        self.faq_path = _resolve_faq_path(faq_path)
        with self.faq_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list in {self.faq_path}")

        self.entries: list[dict[str, Any]] = data
        self._doc_vectors: list[dict[str, float]] = []
        self._doc_norms: list[float] = []
        self._doc_keywords: list[list[str]] = []
        self._idf: dict[str, float] = {}
        self._build_index()

    def _build_index(self) -> None:
        """Precompute IDF weights and normalized weighted TF-IDF vectors."""
        num_docs = len(self.entries)
        if num_docs == 0:
            return

        doc_freq: Counter[str] = Counter()
        weighted_tfs: list[dict[str, float]] = []

        for entry in self.entries:
            tf: dict[str, float] = {}
            q_tokens = _tokenize(str(entry.get("question", "")))
            a_tokens = _tokenize(str(entry.get("answer", "")))
            c_tokens = _tokenize(str(entry.get("category", "")).replace("_", " "))
            keywords = [str(k).lower() for k in entry.get("keywords", [])]
            self._doc_keywords.append(keywords)

            kw_tokens: list[str] = []
            for kw in keywords:
                kw_tokens.extend(_tokenize(kw))

            for tok in q_tokens:
                tf[tok] = tf.get(tok, 0.0) + 1.5
            for tok in kw_tokens:
                tf[tok] = tf.get(tok, 0.0) + 2.0
            for tok in c_tokens:
                tf[tok] = tf.get(tok, 0.0) + 1.2
            for tok in a_tokens:
                tf[tok] = tf.get(tok, 0.0) + 1.0

            weighted_tfs.append(tf)
            for tok in tf:
                doc_freq[tok] += 1

        self._idf = {
            tok: math.log((num_docs + 1) / (df + 1)) + 1.0
            for tok, df in doc_freq.items()
        }

        for tf in weighted_tfs:
            vec = {tok: weight * self._idf[tok] for tok, weight in tf.items()}
            norm = math.sqrt(sum(val * val for val in vec.values()))
            self._doc_vectors.append(vec)
            self._doc_norms.append(norm)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return up to `top_k` matching FAQ entries with non-zero relevance scores."""
        if top_k <= 0 or not query or not query.strip() or not self.entries:
            return []

        query_lower = query.lower()
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        q_counts = Counter(query_tokens)
        q_vec: dict[str, float] = {
            tok: count * self._idf.get(tok, 1.0)
            for tok, count in q_counts.items()
            if tok in self._idf
        }
        q_norm = math.sqrt(sum(val * val for val in q_vec.values()))
        q_token_set = set(query_tokens)

        results: list[tuple[float, str, dict[str, Any]]] = []
        for idx, entry in enumerate(self.entries):
            doc_vec = self._doc_vectors[idx]
            doc_norm = self._doc_norms[idx]

            cosine = 0.0
            if q_norm > 0.0 and doc_norm > 0.0:
                dot = sum(
                    q_val * doc_vec[tok]
                    for tok, q_val in q_vec.items()
                    if tok in doc_vec
                )
                cosine = dot / (q_norm * doc_norm)

            keywords = self._doc_keywords[idx]
            kw_bonus = 0.0
            if keywords:
                matched_kw = sum(
                    1
                    for kw in keywords
                    if kw in query_lower or bool(set(_tokenize(kw)) & q_token_set)
                )
                if matched_kw > 0:
                    kw_bonus = 0.15 * (matched_kw / len(keywords))

            score = cosine + kw_bonus
            if score > 0.0:
                item = dict(entry)
                item["score"] = round(score, 4)
                results.append((score, str(entry.get("id", idx)), item))

        results.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in results[:top_k]]

    def format_context(self, query: str, top_k: int = 3) -> str:
        """Format top matching FAQ entries into a prompt-ready reference block."""
        matches = self.search(query, top_k=top_k)
        if not matches:
            return ""

        lines = ["Relevant University FAQ Context:"]
        for i, entry in enumerate(matches, start=1):
            category = entry.get("category", "general")
            question = entry.get("question", "")
            answer = entry.get("answer", "")
            lines.append(f"{i}. [{category}] Q: {question}\n   A: {answer}")
        return "\n".join(lines)

    def categories(self) -> list[str]:
        """Return sorted unique FAQ categories."""
        return sorted(
            {
                str(entry["category"])
                for entry in self.entries
                if entry.get("category")
            }
        )
