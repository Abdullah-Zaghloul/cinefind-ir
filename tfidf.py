"""
tfidf.py
--------
Manual TF-IDF implementation from scratch.
No scikit-learn. Pure math.

Formula:
    TF(t, d)  = count(t in d) / |d|
    IDF(t)    = log((N + 1) / (df(t) + 1)) + 1    ← smoothed IDF
    TF-IDF    = TF × IDF

Similarity:
    cosine_similarity(query_vec, doc_vec) = (q · d) / (|q| × |d|)
"""

import math
import json
from collections import Counter
from preprocessing import preprocess, build_document_text


# ─── TF-IDF Engine ───────────────────────────────────────────────────────────

class TFIDFEngine:
    """
    A complete TF-IDF search engine built from scratch.

    Attributes
    ----------
    documents     : list[dict]   — original movie dicts
    corpus        : list[str]    — raw combined text per movie
    tokenized     : list[list]   — preprocessed tokens per movie
    vocab         : set          — all unique terms across corpus
    tf_matrix     : list[dict]   — TF scores per document
    idf_scores    : dict         — IDF score per term
    tfidf_matrix  : list[dict]   — TF-IDF vectors per document
    doc_norms     : list[float]  — L2 norm of each document vector
    """

    def __init__(self):
        self.documents = []
        self.corpus = []
        self.tokenized = []
        self.vocab = set()
        self.tf_matrix = []
        self.idf_scores = {}
        self.tfidf_matrix = []
        self.doc_norms = []

    # ── Step 1: Load & Tokenize ───────────────────────────────────────────

    def load_documents(self, movies: list[dict]):
        """Load movie documents and build the search index."""
        print(f"📚 Loading {len(movies)} documents...")
        self.documents = movies

        # Build raw text and tokenize each document
        for movie in movies:
            raw_text = build_document_text(movie)
            self.corpus.append(raw_text)
            tokens = preprocess(raw_text, stem=True)
            self.tokenized.append(tokens)

        # Build vocabulary from all tokens
        for tokens in self.tokenized:
            self.vocab.update(tokens)

        print(f"📖 Vocabulary size: {len(self.vocab)} unique terms")

        # Build the index
        self._compute_tf()
        self._compute_idf()
        self._compute_tfidf()
        self._compute_norms()

        print("✅ Index built successfully!")

    # ── Step 2: Term Frequency ────────────────────────────────────────────

    def _compute_tf(self):
        """
        TF(t, d) = count(t in d) / total_terms_in_d
        Result: self.tf_matrix — list of dicts {term: tf_score}
        """
        for tokens in self.tokenized:
            total = len(tokens)
            if total == 0:
                self.tf_matrix.append({})
                continue

            counts = Counter(tokens)
            tf = {term: count / total for term, count in counts.items()}
            self.tf_matrix.append(tf)

    # ── Step 3: Inverse Document Frequency ───────────────────────────────

    def _compute_idf(self):
        """
        IDF(t) = log((N + 1) / (df(t) + 1)) + 1   ← smoothed to avoid zero-division

        N     = total number of documents
        df(t) = number of documents containing term t
        +1 smoothing prevents zero IDF for very common terms
        """
        N = len(self.tokenized)

        # Document frequency: how many docs contain each term?
        df = Counter()
        for tokens in self.tokenized:
            # Use set to count each term once per document
            unique_tokens = set(tokens)
            df.update(unique_tokens)

        # Compute smoothed IDF for every term in vocab
        for term in self.vocab:
            self.idf_scores[term] = math.log((N + 1) / (df[term] + 1)) + 1

    # ── Step 4: TF-IDF Matrix ─────────────────────────────────────────────

    def _compute_tfidf(self):
        """
        TF-IDF(t, d) = TF(t, d) × IDF(t)
        Result: self.tfidf_matrix — sparse dicts (only non-zero terms stored)
        """
        for tf_dict in self.tf_matrix:
            tfidf_doc = {}
            for term, tf_val in tf_dict.items():
                idf_val = self.idf_scores.get(term, 0)
                score = tf_val * idf_val
                if score > 0:
                    tfidf_doc[term] = score
            self.tfidf_matrix.append(tfidf_doc)

    # ── Step 5: Document Norms (for cosine similarity) ────────────────────

    def _compute_norms(self):
        """
        L2 norm of each document vector: ||d|| = sqrt(Σ tfidf²)
        Precomputed once for efficiency during search.
        """
        for tfidf_doc in self.tfidf_matrix:
            norm = math.sqrt(sum(v ** 2 for v in tfidf_doc.values()))
            self.doc_norms.append(norm if norm > 0 else 1e-10)

    # ── Step 6: Query Processing ──────────────────────────────────────────

    def _vectorize_query(self, query: str) -> dict:
        """
        Convert a raw query string into a TF-IDF vector.
        Uses the same preprocessing pipeline as documents.
        """
        tokens = preprocess(query, stem=True)
        if not tokens:
            return {}

        total = len(tokens)
        counts = Counter(tokens)

        query_vector = {}
        for term, count in counts.items():
            tf = count / total
            idf = self.idf_scores.get(term, 0)  # 0 if term not in corpus
            score = tf * idf
            if score > 0:
                query_vector[term] = score

        return query_vector

    # ── Step 7: Cosine Similarity ─────────────────────────────────────────

    def _cosine_similarity(self, query_vec: dict, doc_idx: int) -> float:
        """
        cosine_sim(q, d) = (q · d) / (||q|| × ||d||)

        Dot product computed only over shared terms (sparse optimization).
        """
        doc_vec = self.tfidf_matrix[doc_idx]
        doc_norm = self.doc_norms[doc_idx]

        # Dot product (only shared terms contribute)
        dot_product = sum(
            query_vec[term] * doc_vec.get(term, 0)
            for term in query_vec
        )

        if dot_product == 0:
            return 0.0

        # Query norm
        query_norm = math.sqrt(sum(v ** 2 for v in query_vec.values()))
        if query_norm == 0:
            return 0.0

        return dot_product / (query_norm * doc_norm)

    # ── Step 8: Search ────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Main search function. Returns top_k most relevant movies.

        Parameters
        ----------
        query : str
            User's search query.
        top_k : int
            Number of results to return (default 5).

        Returns
        -------
        list[dict]
            Ranked list of results with movie data + similarity score.
        """
        if not query.strip():
            return []

        query_vec = self._vectorize_query(query)
        if not query_vec:
            return []

        # Score every document
        scores = []
        for idx in range(len(self.documents)):
            sim = self._cosine_similarity(query_vec, idx)
            if sim > 0:
                scores.append((idx, sim))

        # Sort descending by similarity
        scores.sort(key=lambda x: x[1], reverse=True)

        # Build result list
        results = []
        for idx, score in scores[:top_k]:
            movie = dict(self.documents[idx])
            movie['similarity_score'] = round(score, 6)
            movie['score_percent'] = round(score * 100, 2)

            # Highlight matched query terms in description
            query_tokens = set(preprocess(query, stem=False))
            movie['matched_terms'] = [
                t for t in query_tokens
                if t.lower() in movie.get('description', '').lower()
                or t.lower() in movie.get('title', '').lower()
            ]

            results.append(movie)

        return results

    # ── Debug / Inspection ────────────────────────────────────────────────

    def get_top_terms(self, doc_idx: int, n: int = 10) -> list[tuple]:
        """Return the top-n TF-IDF terms for a given document."""
        tfidf_doc = self.tfidf_matrix[doc_idx]
        sorted_terms = sorted(tfidf_doc.items(), key=lambda x: x[1], reverse=True)
        return sorted_terms[:n]

    def get_stats(self) -> dict:
        """Return engine statistics."""
        return {
            'total_documents': len(self.documents),
            'vocabulary_size': len(self.vocab),
            'avg_doc_length': round(
                sum(len(t) for t in self.tokenized) / max(len(self.tokenized), 1), 1
            ),
        }


# ─── Singleton Engine (loaded once at startup) ────────────────────────────────

_engine = None


def get_engine() -> TFIDFEngine:
    """Return the singleton TFIDFEngine, building it on first call."""
    global _engine
    if _engine is None:
        _engine = TFIDFEngine()
        with open('movies.json', 'r') as f:
            movies = json.load(f)
        _engine.load_documents(movies)
    return _engine


# ─── Quick test ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    engine = get_engine()
    print("\nEngine Stats:", engine.get_stats())
    print("\n🔍 Test: 'crime family mafia'")
    results = engine.search('crime family mafia', top_k=3)
    for r in results:
        print(f"  [{r['score_percent']:.1f}%] {r['title']} ({r['year']})")

    print("\n🔍 Test: 'space sci-fi future'")
    results = engine.search('space sci-fi future', top_k=3)
    for r in results:
        print(f"  [{r['score_percent']:.1f}%] {r['title']} ({r['year']})")

    print("\n🔍 Test: 'psychological thriller'")
    results = engine.search('psychological thriller', top_k=3)
    for r in results:
        print(f"  [{r['score_percent']:.1f}%] {r['title']} ({r['year']})")