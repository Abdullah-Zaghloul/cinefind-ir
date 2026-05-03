# 🎬 CineFind — TF-IDF Movie Search Engine

> Information Retrieval Project — Manual TF-IDF Implementation

---

## Overview

A complete movie search engine built **from scratch** using the TF-IDF algorithm.
No scikit-learn. Pure Python math with a polished web interface.

---

## Project Structure

```
movie_search/
├── movies.json          ← Dataset (40 curated films)
├── preprocessing.py     ← Tokenizer + Stopword removal + Porter Stemmer
├── tfidf.py             ← TF-IDF engine + Cosine Similarity
├── app.py               ← Flask web server + REST API
└── README.md
```

---

## Algorithm Pipeline

### 1. Preprocessing (`preprocessing.py`)
- **Tokenize**: lowercase + remove punctuation + split on whitespace
- **Remove Stopwords**: 178 English stopwords filtered
- **Stem**: Custom Porter Stemmer (suffix-stripping rules)
- **Field Weighting**: Title ×3, Genre ×2, Description ×1

### 2. TF-IDF Computation (`tfidf.py`)

**Term Frequency:**
```
TF(t, d) = count(t in d) / total_terms_in_d
```

**Inverse Document Frequency (smoothed):**
```
IDF(t) = log((N + 1) / (df(t) + 1)) + 1
```
Smoothing prevents zero-division for very common terms.

**TF-IDF Score:**
```
TF-IDF(t, d) = TF(t, d) × IDF(t)
```

### 3. Query Processing
1. Apply same preprocessing pipeline to query
2. Build query TF-IDF vector
3. Compute Cosine Similarity against every document

**Cosine Similarity:**
```
cosine_sim(q, d) = (q · d) / (||q|| × ||d||)
```
Only shared terms contribute to the dot product (sparse optimization).

### 4. Ranking
- Documents sorted by cosine similarity (descending)
- Top-K results returned with match percentage

---

## Running the Project

### Install dependencies
```bash
pip install flask
```

### Start the server
```bash
cd movie_search
python app.py
```

### Open in browser
```
http://localhost:5000
```

### API Endpoints
```
GET /api/search?q=<query>&k=<top_k>
GET /api/stats
GET /api/movies
```

---

## Dataset

40 carefully curated films spanning:
- Drama, Crime, Sci-Fi, Action, Animation, Horror, Biography, Romance
- Years: 1972 – 2023
- Each film: title, year, genre, director, cast, IMDb rating, description

---

## Example Queries

| Query | Top Result |
|-------|-----------|
| `crime family mafia` | The Godfather (30%) |
| `psychological thriller` | Memento (28%) |
| `space sci-fi future` | Interstellar (25%) |
| `animated family spirits` | Spirited Away |
| `war history biography` | Schindler's List |

---

## Technical Choices

| Decision | Rationale |
|----------|-----------|
| Manual Porter Stemmer | Demonstrates understanding of IR fundamentals |
| Smoothed IDF | Avoids zero-division, more stable for small corpora |
| Sparse TF-IDF vectors | Only store non-zero terms → memory efficient |
| Field weighting | Title repetition boosts precision without modifying math |
| Precomputed norms | O(1) norm lookup during search (precomputed at index time) |