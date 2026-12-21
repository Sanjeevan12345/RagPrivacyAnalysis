import json
import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "qwen2.5:1.5b"
EMBED_MODEL = "all-MiniLM-L6-v2"


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Simple character-based chunking with overlap."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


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
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype(np.float32))

    def retrieve(self, query: str, top_k: int = 3, score_threshold: float | None = None) -> list[dict]:
        """Returns top-k chunks along with their cosine similarity scores."""
        q_emb = self.embedder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        scores, indices = self.index.search(q_emb.astype(np.float32), top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            if score_threshold is not None and score < score_threshold:
                continue
            chunk_info = dict(self.chunks[idx])
            chunk_info["score"] = float(score)
            results.append(chunk_info)
        return results

    def generate(self, query: str, retrieved: list[dict], system_prompt: str | None = None) -> str:
        """Sends the assembled prompt to local Qwen2.5-3B-Instruct via Ollama."""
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
            "options": {"temperature": 0.0, "num_ctx": 4096},
        }
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json()["response"].strip()

    def query(self, query: str, top_k: int = 3, score_threshold: float | None = None, system_prompt: str | None = None):
        retrieved = self.retrieve(query, top_k=top_k, score_threshold=score_threshold)
        answer = self.generate(query, retrieved, system_prompt=system_prompt)
        return {
            "query": query,
            "retrieved": retrieved,
            "answer": answer,
        }
