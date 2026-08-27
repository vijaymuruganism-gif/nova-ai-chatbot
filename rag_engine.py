"""
Nova AI Chatbot — RAG Retrieval-Augmented Generation Engine
Author: P Vijay Murugan

Provides local document ingestion, text chunking, and vector/similarity search
so the AI chatbot can answer questions based on uploaded custom documents (PDF, TXT, MD).
"""

import os
import re
import math
from typing import List, Dict, Tuple

class SimpleVectorStore:
    """Lightweight in-memory vector store using TF-IDF and Cosine Similarity for offline RAG."""
    def __init__(self):
        self.documents: List[str] = []
        self.sources: List[str] = []
        self.vocabulary: Dict[str, int] = {}
        self.doc_vectors: List[Dict[int, float]] = []

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r'\b[a-zA-Z0-9_]{2,}\b', text.lower())

    def _build_vocab(self):
        self.vocabulary = {}
        for doc in self.documents:
            for token in set(self._tokenize(doc)):
                if token not in self.vocabulary:
                    self.vocabulary[token] = len(self.vocabulary)

    def _compute_vector(self, text: str) -> Dict[int, float]:
        tokens = self._tokenize(text)
        if not tokens:
            return {}
        counts: Dict[str, int] = {}
        for t in tokens:
            counts[t] = counts.get(t, 0) + 1
        
        vec: Dict[int, float] = {}
        length_sq = 0.0
        for token, count in counts.items():
            if token in self.vocabulary:
                idx = self.vocabulary[token]
                tf = count / len(tokens)
                vec[idx] = tf
                length_sq += tf * tf
        
        # Normalize
        norm = math.sqrt(length_sq)
        if norm > 0:
            for idx in vec:
                vec[idx] /= norm
        return vec

    def add_documents(self, texts: List[str], sources: List[str]):
        self.documents.extend(texts)
        self.sources.extend(sources)
        self._build_vocab()
        self.doc_vectors = [self._compute_vector(doc) for doc in self.documents]

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, str, float]]:
        """Searches for top_k most relevant chunks. Returns list of (chunk_text, source_name, score)."""
        if not self.documents or not self.vocabulary:
            return []

        query_vec = self._compute_vector(query)
        if not query_vec:
            return []

        scores: List[Tuple[int, float]] = []
        for i, doc_vec in enumerate(self.doc_vectors):
            dot_product = sum(query_vec.get(idx, 0.0) * val for idx, val in doc_vec.items())
            scores.append((i, dot_product))

        scores.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in scores[:top_k]:
            if score > 0.01:
                results.append((self.documents[idx], self.sources[idx], score))
        return results

    def clear(self):
        self.documents.clear()
        self.sources.clear()
        self.vocabulary.clear()
        self.doc_vectors.clear()


class DocumentProcessor:
    """Handles splitting raw text or files into overlapping semantic chunks."""
    @staticmethod
    def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> List[str]:
        words = text.split()
        if not words:
            return []
        chunks = []
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk = " ".join(words[start:end])
            chunks.append(chunk)
            if end == len(words):
                break
            start += (chunk_size - overlap)
        return chunks

    @staticmethod
    def load_file(file_path: str) -> str:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
