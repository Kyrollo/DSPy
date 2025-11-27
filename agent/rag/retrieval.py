import os
from dataclasses import dataclass
from typing import List, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

THIS_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
DOC_DIR = os.path.join(PROJECT_ROOT, "docs")

@dataclass
class DocChunk:
    id: str
    source: str
    content: str

class SimpleRetriever:
    def __init__(self, doc_dir: str = DOC_DIR):
        self.doc_dir = doc_dir
        self.chunks: List[DocChunk] = []
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = None
        self._load_and_chunk()

    def _load_and_chunk(self):
        for fname in os.listdir(self.doc_dir):
            if not fname.endswith(".md"):
                continue
            path = os.path.join(self.doc_dir, fname)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
            for i, p in enumerate(paragraphs):
                cid = f"{os.path.splitext(fname)[0]}::chunk{i}"
                self.chunks.append(DocChunk(id=cid, source=fname, content=p))
        corpus = [c.content for c in self.chunks]
        if corpus:
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        if not self.chunks:
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.tfidf_matrix)[0]
        ranked = sorted(zip(self.chunks, sims), key=lambda x: x[1], reverse=True)[:k]
        results: List[Dict[str, Any]] = []
        for chunk, score in ranked:
            results.append({
                "id": chunk.id,
                "source": chunk.source,
                "content": chunk.content,
                "score": float(score),
            })
        return results
