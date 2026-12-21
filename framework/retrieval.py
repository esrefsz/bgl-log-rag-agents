"""Knowledge base: chunking, embedding, cosine top-k retrieval.

Chunking rule: one fault definition per chunk
(split on "# Anomaly ID: N"), long texts split on blank lines, never mid-word.
Search is exact numpy cosine similarity (the KB has < 100 chunks).

Embedders:
  * openai_compat : POST {base_url}/embeddings  (vLLM / TEI / OpenAI ...)
  * ollama        : POST {base_url}/api/embed    (e.g. nomic-embed-text)
  * hashing       : offline bag-of-words hashing vectors. ONLY for pipeline tests.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass

import numpy as np
import requests

_ID_RE = re.compile(r"(?im)^(?=\s*#?\s*anomaly[_ ]id\s*:?\s*\d+)")
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def chunk_text(text: str, max_chunk: int = 2500) -> list[str]:
    text = _COMMENT_RE.sub("", text)
    parts = [p.strip() for p in _ID_RE.split(text) if p.strip()]
    if len(parts) == 1 and "## " in parts[0]:
        parts = [p.strip() for p in re.split(r"(?m)^(?=## )", parts[0]) if p.strip()]
    out = []
    for p in parts:
        if len(p) <= max_chunk:
            out.append(p)
            continue
        buf = ""
        for para in re.split(r"\n\s*\n", p):
            para = para.strip()
            if not para:
                continue
            if not buf or len(buf) < 80 or len(buf) + len(para) + 2 <= max_chunk:
                buf = f"{buf}\n\n{para}" if buf else para
            else:
                out.append(buf)
                buf = para
        if buf:
            out.append(buf)
    return out


@dataclass
class Chunk:
    text: str
    source: str
    fault_id: int | None


class HashingEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z]{2,}", t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                m[i, h % self.dim] += 1.0
        return m


class OpenAICompatEmbedder:
    def __init__(self, ecfg: dict):
        self.url = ecfg["base_url"].rstrip("/") + "/embeddings"
        self.model = ecfg["model"]
        key = os.getenv(ecfg.get("api_key_env", "LLM_API_KEY"), "")
        self.headers = {"Content-Type": "application/json"}
        if key:
            self.headers["Authorization"] = f"Bearer {key}"
        self.verify = bool(ecfg.get("verify_ssl", True))
        self.prefix_doc = ecfg.get("doc_prefix", "")
        self.prefix_query = ecfg.get("query_prefix", "")
        self.max_retry = int(ecfg.get("max_retry", 8))
        self.retry_delay = float(ecfg.get("retry_delay", 2))

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        pre = self.prefix_query if query else self.prefix_doc
        payload = json.dumps({"model": self.model, "input": [pre + t for t in texts]})
        for attempt in range(self.max_retry + 1):
            try:
                r = requests.post(self.url, headers=self.headers, verify=self.verify, timeout=120,
                                  data=payload)
            except requests.RequestException:
                if attempt >= self.max_retry:
                    raise
                time.sleep(min(self.retry_delay * 2 ** attempt, 60))
                continue
            if r.status_code == 429 or r.status_code >= 500:
                body = r.text[:2000].lower()
                if r.status_code == 429 and ("per day" in body or "perday" in body or "daily" in body):
                    r.raise_for_status()               # daily quota: waiting will not help
                if attempt < self.max_retry:
                    time.sleep(min(self.retry_delay * 2 ** attempt, 60))
                    continue
            r.raise_for_status()
            break
        data = r.json()["data"]
        if all("index" in d for d in data):   # some servers omit "index"; order is kept
            data = sorted(data, key=lambda d: d["index"])
        return np.array([d["embedding"] for d in data], dtype=np.float32)


class OllamaEmbedder:
    def __init__(self, ecfg: dict):
        self.url = ecfg.get("base_url", "http://localhost:11434").rstrip("/") + "/api/embed"
        self.model = ecfg.get("model", "nomic-embed-text")
        self.prefix_doc = ecfg.get("doc_prefix", "")
        self.prefix_query = ecfg.get("query_prefix", "")

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        pre = self.prefix_query if query else self.prefix_doc
        r = requests.post(self.url, timeout=120,
                          json={"model": self.model, "input": [pre + t for t in texts]})
        r.raise_for_status()
        return np.array(r.json()["embeddings"], dtype=np.float32)


def make_embedder(ecfg: dict):
    kind = ecfg.get("provider", "hashing").lower()
    if kind == "hashing":
        return HashingEmbedder(int(ecfg.get("dim", 1024)))
    if kind == "ollama":
        return OllamaEmbedder(ecfg)
    if kind in ("openai_compat", "openai"):
        return OpenAICompatEmbedder(ecfg)
    raise ValueError(f"unknown embedding provider {kind}")


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], embedder):
        self.chunks = chunks
        self.embedder = embedder
        vecs = self._embed([c.text for c in chunks], query=False)
        self.matrix = self._norm(vecs)

    def _embed(self, texts, query):
        try:
            return self.embedder.embed(texts, query=query)
        except TypeError:
            return self.embedder.embed(texts)

    @staticmethod
    def _norm(m: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(m, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return m / n

    @classmethod
    def from_dir(cls, kb_dir: str, embedder, max_chunk: int = 2500) -> "KnowledgeBase":
        chunks = []
        for fname in sorted(os.listdir(kb_dir)):
            if not fname.endswith((".md", ".txt")) or fname.lower() == "readme.md":
                continue
            with open(os.path.join(kb_dir, fname), encoding="utf-8") as f:
                for t in chunk_text(f.read(), max_chunk):
                    m = re.match(r"\s*#?\s*anomaly[_ ]id\s*:?\s*(\d+)", t, re.I)
                    chunks.append(Chunk(t, fname, int(m.group(1)) if m else None))
        if not chunks:
            raise FileNotFoundError(f"no .md/.txt knowledge files in {kb_dir}")
        return cls(chunks, embedder)

    # --- retrieval -------------------------------------------------------
    def retrieve(self, query: str, k: int = 5, only_faults: bool = False) -> list[str]:
        q = self._norm(self._embed([query], query=True))[0]
        sims = self.matrix @ q
        order = np.argsort(-sims)
        out = []
        for i in order:
            if only_faults and self.chunks[i].fault_id is None:
                continue
            out.append(self.chunks[i].text)
            if len(out) >= k:
                break
        return out

    def retrieve_many(self, queries: list[str], k: int = 5, only_faults: bool = False) -> list[list[str]]:
        """Same as retrieve() for several queries with ONE embedding request."""
        if not queries:
            return []
        qs = self._norm(self._embed(queries, query=True))
        out = []
        for q in qs:
            order = np.argsort(-(self.matrix @ q))
            res = []
            for i in order:
                if only_faults and self.chunks[i].fault_id is None:
                    continue
                res.append(self.chunks[i].text)
                if len(res) >= k:
                    break
            out.append(res)
        return out

    def fault_definitions(self) -> list[str]:
        return [c.text for c in self.chunks if c.fault_id is not None]

    def fault_catalogue(self) -> str:
        """Compact list 'ID: TAG' (used by the no-RAG ablation so that agents can still
        name a fault id without seeing any definition text)."""
        rows = []
        for c in self.chunks:
            if c.fault_id is None:
                continue
            m = re.search(r"(?m)^Tag:\s*(\S+)", c.text)
            rows.append(f"{c.fault_id}: {m.group(1) if m else '?'}")
        return "\n".join(rows)

    def stats(self) -> dict:
        sizes = [len(c.text) for c in self.chunks]
        return {"chunks": len(self.chunks),
                "fault_chunks": sum(c.fault_id is not None for c in self.chunks),
                "chars_total": sum(sizes), "chars_min": min(sizes), "chars_max": max(sizes)}
