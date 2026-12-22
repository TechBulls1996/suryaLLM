"""
Knowledge Base with BM25 search for RAG (Retrieval-Augmented Generation).

Pure Python — no extra dependencies. Stores text chunks and retrieves
the most relevant ones for any query using BM25 ranking.

Usage:
    kb = KnowledgeBase()
    kb.add_document("Einstein developed the theory of relativity...", source="physics.txt")
    kb.build_index()
    results = kb.search("who developed relativity?", top_k=3)

    kb.save("checkpoints/knowledge_base.json")
    kb = KnowledgeBase.load("checkpoints/knowledge_base.json")
"""

import json
import math
import os
import re


def tokenize(text):
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    stop_words = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "can", "shall", "to", "of", "in", "for",
        "on", "with", "at", "by", "from", "as", "into", "through", "during",
        "before", "after", "above", "below", "between", "out", "off", "over",
        "under", "again", "further", "then", "once", "here", "there", "when",
        "where", "why", "how", "all", "each", "every", "both", "few", "more",
        "most", "other", "some", "such", "no", "not", "only", "own", "same",
        "so", "than", "too", "very", "just", "because", "but", "and", "or",
        "if", "while", "about", "up", "it", "its", "this", "that", "these",
        "those", "i", "me", "my", "we", "our", "you", "your", "he", "him",
        "his", "she", "her", "they", "them", "their", "what", "which", "who",
    }
    return [t for t in tokens if t not in stop_words and len(t) > 1]


class KnowledgeBase:
    def __init__(self):
        self.chunks = []
        self.sources = []
        self.chunk_tokens = []
        self.doc_freq = {}
        self.avg_dl = 0
        self.k1 = 1.5
        self.b = 0.75

    def add_document(self, text, source="unknown"):
        paragraphs = self._chunk_text(text)
        for para in paragraphs:
            if len(para.strip()) < 50:
                continue
            self.chunks.append(para.strip())
            self.sources.append(source)

    def add_qa(self, question, answer, source="qa"):
        combined = f"Q: {question}\nA: {answer}"
        self.chunks.append(combined)
        self.sources.append(source)

    def _chunk_text(self, text, max_words=150, overlap_words=30):
        paragraphs = text.split("\n\n")
        chunks = []
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            words = para.split()
            if len(words) <= max_words:
                chunks.append(para)
            else:
                start = 0
                while start < len(words):
                    end = start + max_words
                    chunk = " ".join(words[start:end])
                    chunks.append(chunk)
                    start = end - overlap_words
        return chunks

    def build_index(self):
        self.chunk_tokens = []
        self.doc_freq = {}

        for chunk in self.chunks:
            tokens = tokenize(chunk)
            self.chunk_tokens.append(tokens)
            seen = set()
            for t in tokens:
                if t not in seen:
                    self.doc_freq[t] = self.doc_freq.get(t, 0) + 1
                    seen.add(t)

        total_len = sum(len(t) for t in self.chunk_tokens)
        self.avg_dl = total_len / max(len(self.chunk_tokens), 1)

    def search(self, query, top_k=3):
        if not self.chunk_tokens:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        n = len(self.chunks)
        scores = []

        for i, doc_tokens in enumerate(self.chunk_tokens):
            score = 0.0
            dl = len(doc_tokens)
            tf_map = {}
            for t in doc_tokens:
                tf_map[t] = tf_map.get(t, 0) + 1

            for qt in query_tokens:
                if qt not in tf_map:
                    continue
                tf = tf_map[qt]
                df = self.doc_freq.get(qt, 0)
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
                score += idf * numerator / denominator

            scores.append((score, i))

        scores.sort(reverse=True)

        results = []
        for score, idx in scores[:top_k]:
            if score > 0:
                results.append({
                    "text": self.chunks[idx],
                    "source": self.sources[idx],
                    "score": round(score, 4),
                })
        return results

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "chunks": self.chunks,
            "sources": self.sources,
            "doc_freq": self.doc_freq,
            "avg_dl": self.avg_dl,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"  Knowledge base saved: {path} ({len(self.chunks)} chunks)")

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        kb = cls()
        kb.chunks = data["chunks"]
        kb.sources = data["sources"]
        kb.doc_freq = data["doc_freq"]
        kb.avg_dl = data["avg_dl"]
        kb.chunk_tokens = [tokenize(c) for c in kb.chunks]
        print(f"  Knowledge base loaded: {len(kb.chunks)} chunks")
        return kb

    def build_from_data_dir(self, data_dir="data"):
        print("Building knowledge base from training data...")
        txt_files = sorted(f for f in os.listdir(data_dir) if f.endswith(".txt"))
        for fname in txt_files:
            path = os.path.join(data_dir, fname)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            self.add_document(text, source=fname)
            print(f"  Indexed: {fname} ({len(text) // 1024} KB)")

        self.build_index()
        print(f"  Total: {len(self.chunks)} chunks indexed")
        return self

    def stats(self):
        return {
            "total_chunks": len(self.chunks),
            "unique_terms": len(self.doc_freq),
            "avg_chunk_length": self.avg_dl,
            "sources": list(set(self.sources)),
        }


def build_knowledge_base(data_dir="data", save_path="checkpoints/knowledge_base.json"):
    kb = KnowledgeBase()
    kb.build_from_data_dir(data_dir)
    kb.save(save_path)
    return kb


if __name__ == "__main__":
    kb = build_knowledge_base()
    s = kb.stats()
    print(f"\nKnowledge Base Stats:")
    print(f"  Chunks: {s['total_chunks']}")
    print(f"  Terms:  {s['unique_terms']}")
    print(f"  Sources: {', '.join(s['sources'])}")

    print("\nTest search:")
    test_queries = [
        "who is Surya Pratap?",
        "what is photosynthesis?",
        "capital of India",
        "Newton's laws of motion",
        "what is democracy?",
    ]
    for q in test_queries:
        results = kb.search(q, top_k=2)
        print(f"\n  Q: {q}")
        for r in results:
            preview = r['text'][:100].replace('\n', ' ')
            print(f"    [{r['score']:.2f}] {preview}...")
