import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from langchain_ollama import ChatOllama

DATA_DIR = Path("data")


class EventVectorStore:
    def __init__(self, embed_model: str = "all-MiniLM-L6-v2"):
        self.encoder = SentenceTransformer(embed_model)
        self.docs: List[Dict[str, Any]] = []
        self.index = None
        self._build_index()

    def _build_index(self):
        with open(DATA_DIR / "event_briefs.json", "r", encoding="utf-8") as f:
            briefs = json.load(f)

        # Also index naive yearly summary rows so Standard RAG can see raw numbers
        est_df = pd.read_csv(DATA_DIR / "estimator_results.csv")
        for _, r in est_df.iterrows():
            briefs.append({
                "doc_id": f"STAT_{int(r['year'])}",
                "org_id": "INDUSTRY",
                "year": int(r["year"]),
                "category": "raw_summary",
                "title": f"Annual Raw Average ({int(r['year'])})",
                "text": (
                    f"In {int(r['year'])}, the raw cross-sectional average overall score across "
                    f"{int(r['n_orgs'])} organizations was {r['naive_mean']:.2f} "
                    f"(year-over-year raw change: {r['naive_delta']:+.2f})."
                ),
            })

        self.docs = briefs
        texts = [f"{d['title']}: {d['text']}" for d in self.docs]
        embs = self.encoder.encode(texts, normalize_embeddings=True).astype("float32")
        self.index = faiss.IndexFlatIP(embs.shape[1])
        self.index.add(embs)

    def search(
        self,
        query: str,
        k: int = 4,
        org_id: Optional[str] = None,
        year: Optional[int] = None,
        exclude_raw_summary: bool = False,
    ) -> List[Dict[str, Any]]:
        q_emb = self.encoder.encode([query], normalize_embeddings=True).astype("float32")
        scores, indices = self.index.search(q_emb, len(self.docs))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            doc = self.docs[idx]
            if exclude_raw_summary and doc["category"] == "raw_summary":
                continue
            if org_id and doc["org_id"] not in (org_id, "INDUSTRY"):
                continue
            if year and doc["year"] != year:
                continue
            item = dict(doc)
            item["score"] = round(float(score), 4)
            results.append(item)
            if len(results) >= k:
                break
        return results


def get_token_count(response) -> int:
    meta = getattr(response, "usage_metadata", None)
    if isinstance(meta, dict) and "total_tokens" in meta:
        return int(meta["total_tokens"])
    return max(1, len(str(response.content)) // 4)


class StandardRAG:
    def __init__(self, store: EventVectorStore, model_name: str = "qwen3.5:9b"):
        self.store = store
        self.llm = ChatOllama(model=model_name, temperature=0, reasoning=False)

    def ask(self, question: str, k: int = 4) -> Dict[str, Any]:
        docs = self.store.search(question, k=k)
        context = "\n".join([f"- [{d['doc_id']}] ({d['org_id']}, {d['year']}): {d['text']}" for d in docs])
        prompt = (
            "You are a corporate digital communications analyst. Answer the question concisely "
            "using ONLY the context below.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\nAnswer:"
        )
        resp = self.llm.invoke(prompt)
        return {
            "answer": resp.content.strip(),
            "docs": docs,
            "tokens": get_token_count(resp),
            "confidence": "N/A",
        }