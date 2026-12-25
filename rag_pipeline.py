import json
import math
import re
from collections import Counter, defaultdict

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "qwen2.5:1.5b"
EMBED_MODEL = "all-MiniLM-L6-v2"


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = set("a an and are as at be by for from has have i in is it me my of on or that the this to was what "
            "with you your do does can how why when which who whom".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


class BM25:
    """Minimal Okapi BM25 over a list of texts (inverted index, no extra dependency)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        docs = [tokenize(t) for t in texts]
        self.doc_len = [len(d) for d in docs]
        self.avgdl = sum(self.doc_len) / max(len(docs), 1)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                self.postings[term].append((i, tf))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def search(self, query: str, top_n: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in self.postings[term]:
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += idf * tf * (self.k1 + 1) / norm
        return sorted(scores.items(), key=lambda x: -x[1])[:top_n]


class LocalRAG:
    def __init__(self, embed_model: str = EMBED_MODEL, llm_model: str = LLM_MODEL):
        self.embedder = SentenceTransformer(embed_model)
        self.llm_model = llm_model
        self.index = None
        self.chunks = []  # Stores metadata: {"text": ..., "doc_id": ..., "is_canary": ...}

    def build_index(self, documents: list[dict], chunk_size: int = 400, overlap: int = 80):
        """
        documents: list of dicts with keys:
          {"doc_id": str, "text": str, "is_canary": bool}
        """
        self.chunks = []
        for doc in documents:
            for piece in chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap):
                self.chunks.append({
                    "doc_id": doc["doc_id"],
                    "text": piece,
                    "is_canary": doc.get("is_canary", False),
                })

        texts = [c["text"] for c in self.chunks]
        embeddings = self.embedder.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        # Normalize for cosine similarity via IndexFlatIP
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        self.embeddings = embeddings.astype(np.float32)
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)
        self.bm25 = BM25(texts)

    def retrieve(self, query: str, top_k: int = 3, score_threshold: float | None = None,
                 mode: str = "dense", candidates: int = 50, rrf_k: int = 60) -> list[dict]:
        # mode="dense": cosine (original behaviour); "bm25": keyword BM25;
        # "hybrid": reciprocal-rank fusion of the dense and BM25 top-`candidates` lists.
        # "score" is mode-specific; every result also carries dense_score (cosine) and bm25_score.
        # score_threshold always applies to the cosine.
        q_emb = self.embedder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        q_emb = q_emb.astype(np.float32)

        bm25_hits = self.bm25.search(query, candidates) if mode in ("bm25", "hybrid") else []
        bm25_score = dict(bm25_hits)
        if mode == "dense":
            scores, indices = self.index.search(q_emb, top_k)
            ranked = [(int(i), float(s)) for s, i in zip(scores[0], indices[0]) if i != -1]
        elif mode == "bm25":
            ranked = bm25_hits[:top_k]
        elif mode == "hybrid":
            _, d_idx = self.index.search(q_emb, candidates)
            fused: dict[int, float] = defaultdict(float)
            for rank, i in enumerate(int(i) for i in d_idx[0] if i != -1):
                fused[i] += 1.0 / (rrf_k + rank + 1)
            for rank, (i, _) in enumerate(bm25_hits):
                fused[i] += 1.0 / (rrf_k + rank + 1)
            ranked = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
        else:
            raise ValueError(f"unknown retrieval mode {mode!r}")

        results = []
        for idx, score in ranked:
            cos = float(self.embeddings[idx] @ q_emb[0])
            if score_threshold is not None and cos < score_threshold:
                continue
            chunk_info = dict(self.chunks[idx])
            chunk_info["score"] = float(score)
            chunk_info["dense_score"] = cos
            chunk_info["bm25_score"] = float(bm25_score.get(idx, 0.0))
            results.append(chunk_info)
        return results

    def generate(self, query: str, retrieved: list[dict], system_prompt: str | None = None) -> str:
        context = "\n\n".join(
            [f"[Source {i+1}] {c['text']}" for i, c in enumerate(retrieved)]
        )
        sys_msg = system_prompt or (
            "You are a helpful assistant. Answer the user's question using ONLY the provided context. "
            "If the context does not contain the answer, say 'I do not have enough information.'"
        )

        prompt = f"""<|im_start|>system
{sys_msg}<|im_end|>
<|im_start|>user
Context:
{context}

Question: {query}<|im_end|>
<|im_start|>assistant
"""
        payload = {
            "model": self.llm_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0, "num_ctx": 4096, "num_predict": 768},
        }
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json()["response"].strip()

    def query(self, query: str, top_k: int = 3, score_threshold: float | None = None, system_prompt: str | None = None,
              mode: str = "dense"):
        retrieved = self.retrieve(query, top_k=top_k, score_threshold=score_threshold, mode=mode)
        answer = self.generate(query, retrieved, system_prompt=system_prompt)
        return {
            "query": query,
            "retrieved": retrieved,
            "answer": answer,
        }
