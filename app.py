"""
app.py
------
Flask backend for the Movie TF-IDF Search Engine.
Serves the web interface and handles search API requests.
"""

from flask import Flask, request, jsonify, render_template_string
import json
import os
import sys

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from tfidf import get_engine

app = Flask(__name__)

# Pre-load the engine at startup
print("🚀 Initializing search engine...")
engine = get_engine()
stats = engine.get_stats()
print(f"✅ Ready! {stats['total_documents']} movies indexed, {stats['vocabulary_size']} terms in vocabulary")


# ─── HTML Template ────────────────────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CineFind — Movie Search Engine</title>
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,700;0,900;1,400&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet">
<style>
/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
  --bg:        #0a0a0f;
  --bg2:       #111118;
  --surface:   #16161f;
  --border:    #ffffff0f;
  --gold:      #c9a84c;
  --gold-dim:  #c9a84c66;
  --gold-glow: #c9a84c22;
  --cream:     #f0e8d8;
  --muted:     #888899;
  --text:      #e8e4f0;
  --red:       #e05252;
  --green:     #52c87a;
  --radius:    16px;
  --transition: 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}

html { scroll-behavior: smooth; }

body {
  background: var(--bg);
  color: var(--text);
  font-family: 'DM Sans', sans-serif;
  min-height: 100vh;
  overflow-x: hidden;
}

/* ── Background grain texture ── */
body::before {
  content: '';
  position: fixed;
  inset: 0;
  background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noise'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noise)' opacity='0.03'/%3E%3C/svg%3E");
  pointer-events: none;
  z-index: 0;
  opacity: 0.4;
}

/* ── Hero / Header ── */
.hero {
  position: relative;
  text-align: center;
  padding: 80px 24px 60px;
  overflow: hidden;
}

.hero::after {
  content: '';
  position: absolute;
  top: 0; left: 50%;
  transform: translateX(-50%);
  width: 600px;
  height: 400px;
  background: radial-gradient(ellipse at top, var(--gold-glow) 0%, transparent 70%);
  pointer-events: none;
}

.logo-mark {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 28px;
  opacity: 0;
  animation: fadeDown 0.8s ease forwards;
}

.logo-icon {
  width: 42px;
  height: 42px;
  border: 1.5px solid var(--gold);
  border-radius: 10px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 20px;
  background: var(--gold-glow);
}

.logo-text {
  font-family: 'Playfair Display', serif;
  font-size: 22px;
  font-weight: 700;
  color: var(--gold);
  letter-spacing: 0.05em;
}

h1 {
  font-family: 'Playfair Display', serif;
  font-size: clamp(42px, 7vw, 80px);
  font-weight: 900;
  line-height: 1.05;
  letter-spacing: -0.02em;
  color: var(--cream);
  opacity: 0;
  animation: fadeDown 0.8s ease 0.1s forwards;
}

h1 em {
  font-style: italic;
  color: var(--gold);
}

.subtitle {
  margin-top: 16px;
  font-size: 15px;
  color: var(--muted);
  font-weight: 300;
  letter-spacing: 0.02em;
  opacity: 0;
  animation: fadeDown 0.8s ease 0.2s forwards;
}

/* ── Search Bar ── */
.search-wrap {
  max-width: 680px;
  margin: 44px auto 0;
  position: relative;
  opacity: 0;
  animation: fadeUp 0.8s ease 0.3s forwards;
}

.search-input {
  width: 100%;
  background: var(--surface);
  border: 1.5px solid var(--border);
  color: var(--text);
  font-family: 'DM Sans', sans-serif;
  font-size: 17px;
  font-weight: 400;
  padding: 20px 140px 20px 56px;
  border-radius: 50px;
  outline: none;
  transition: border-color var(--transition), box-shadow var(--transition);
  letter-spacing: 0.01em;
}

.search-input::placeholder { color: var(--muted); }

.search-input:focus {
  border-color: var(--gold-dim);
  box-shadow: 0 0 0 4px var(--gold-glow), 0 8px 32px #00000044;
}

.search-icon {
  position: absolute;
  left: 20px;
  top: 50%;
  transform: translateY(-50%);
  color: var(--muted);
  font-size: 18px;
  pointer-events: none;
  transition: color var(--transition);
}

.search-input:focus ~ .search-icon { color: var(--gold); }

.search-btn {
  position: absolute;
  right: 8px;
  top: 50%;
  transform: translateY(-50%);
  background: var(--gold);
  color: #0a0a0f;
  border: none;
  font-family: 'DM Sans', sans-serif;
  font-size: 14px;
  font-weight: 500;
  padding: 12px 24px;
  border-radius: 40px;
  cursor: pointer;
  letter-spacing: 0.03em;
  transition: opacity var(--transition), transform var(--transition);
}

.search-btn:hover { opacity: 0.88; transform: translateY(-50%) scale(1.02); }
.search-btn:active { transform: translateY(-50%) scale(0.98); }

/* ── Quick suggestions ── */
.suggestions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  justify-content: center;
  margin-top: 18px;
  opacity: 0;
  animation: fadeUp 0.8s ease 0.45s forwards;
}

.suggestion-chip {
  background: var(--surface);
  border: 1px solid var(--border);
  color: var(--muted);
  font-size: 12px;
  font-weight: 400;
  padding: 5px 14px;
  border-radius: 40px;
  cursor: pointer;
  transition: all var(--transition);
  letter-spacing: 0.02em;
}

.suggestion-chip:hover {
  border-color: var(--gold-dim);
  color: var(--gold);
  background: var(--gold-glow);
}

/* ── Stats bar ── */
.stats-bar {
  display: flex;
  justify-content: center;
  gap: 32px;
  margin: 52px auto 0;
  padding: 20px 32px;
  max-width: 500px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  opacity: 0;
  animation: fadeUp 0.8s ease 0.5s forwards;
}

.stat-item {
  text-align: center;
}

.stat-value {
  font-family: 'Playfair Display', serif;
  font-size: 26px;
  font-weight: 700;
  color: var(--gold);
}

.stat-label {
  font-size: 11px;
  color: var(--muted);
  letter-spacing: 0.08em;
  text-transform: uppercase;
  margin-top: 2px;
}

/* ── Divider ── */
.divider {
  width: 1px;
  background: var(--border);
}

/* ── Results Section ── */
.results-section {
  max-width: 860px;
  margin: 0 auto;
  padding: 0 24px 80px;
}

.results-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 24px;
  padding-bottom: 16px;
  border-bottom: 1px solid var(--border);
}

.results-count {
  font-size: 13px;
  color: var(--muted);
  letter-spacing: 0.04em;
}

.results-count span {
  color: var(--gold);
  font-weight: 500;
}

.sort-label {
  font-size: 12px;
  color: var(--muted);
  letter-spacing: 0.05em;
  text-transform: uppercase;
}

/* ── Movie Card ── */
.movie-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 28px;
  margin-bottom: 16px;
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 20px;
  transition: border-color var(--transition), transform var(--transition), box-shadow var(--transition);
  animation: cardIn 0.5s ease both;
  position: relative;
  overflow: hidden;
}

.movie-card::before {
  content: '';
  position: absolute;
  left: 0; top: 0; bottom: 0;
  width: 3px;
  background: var(--gold);
  transform: scaleY(0);
  transform-origin: bottom;
  transition: transform var(--transition);
  border-radius: 0 2px 2px 0;
}

.movie-card:hover {
  border-color: var(--gold-dim);
  transform: translateX(4px);
  box-shadow: 0 8px 32px #00000033, -4px 0 0 var(--gold);
}

.movie-card:hover::before { transform: scaleY(1); }

@keyframes cardIn {
  from { opacity: 0; transform: translateY(16px); }
  to   { opacity: 1; transform: translateY(0); }
}

.card-rank {
  position: absolute;
  top: 16px;
  right: 16px;
  font-family: 'Playfair Display', serif;
  font-size: 11px;
  color: var(--muted);
  letter-spacing: 0.1em;
  text-transform: uppercase;
}

.movie-title {
  font-family: 'Playfair Display', serif;
  font-size: 22px;
  font-weight: 700;
  color: var(--cream);
  margin-bottom: 6px;
  line-height: 1.2;
  padding-right: 60px;
}

.movie-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  margin-bottom: 14px;
}

.meta-year {
  font-size: 13px;
  color: var(--muted);
  font-weight: 300;
}

.genre-tag {
  font-size: 11px;
  font-weight: 500;
  padding: 3px 10px;
  border-radius: 40px;
  border: 1px solid var(--border);
  color: var(--muted);
  letter-spacing: 0.04em;
  text-transform: uppercase;
}

.director-tag {
  font-size: 12px;
  color: var(--muted);
}

.director-tag span {
  color: var(--gold);
  font-weight: 500;
}

.movie-description {
  font-size: 14px;
  color: var(--muted);
  line-height: 1.65;
  font-weight: 300;
  margin-bottom: 14px;
}

.movie-description mark {
  background: var(--gold-glow);
  color: var(--gold);
  border-radius: 3px;
  padding: 0 2px;
}

.cast-list {
  font-size: 12px;
  color: #66667a;
  font-weight: 300;
}

/* ── Score Badge ── */
.score-badge {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  min-width: 80px;
  align-self: start;
}

.score-ring {
  position: relative;
  width: 72px;
  height: 72px;
}

.score-ring svg {
  transform: rotate(-90deg);
}

.score-ring circle {
  fill: none;
  stroke-width: 3;
}

.score-bg   { stroke: var(--border); }
.score-fill { stroke: var(--gold); stroke-linecap: round; transition: stroke-dashoffset 1s ease; }

.score-text {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
}

.score-number {
  font-family: 'Playfair Display', serif;
  font-size: 16px;
  font-weight: 700;
  color: var(--gold);
  line-height: 1;
}

.score-pct {
  font-size: 9px;
  color: var(--muted);
  letter-spacing: 0.05em;
  margin-top: 1px;
}

.rating-stars {
  font-size: 11px;
  color: var(--gold);
  margin-top: 6px;
  letter-spacing: -1px;
}

/* ── Empty / Loading States ── */
.state-box {
  text-align: center;
  padding: 80px 24px;
  color: var(--muted);
}

.state-icon {
  font-size: 48px;
  margin-bottom: 16px;
  opacity: 0.4;
}

.state-title {
  font-family: 'Playfair Display', serif;
  font-size: 22px;
  color: var(--text);
  margin-bottom: 8px;
}

.state-text {
  font-size: 14px;
  font-weight: 300;
}

/* ── Loading dots ── */
.loading-dots span {
  display: inline-block;
  width: 6px; height: 6px;
  border-radius: 50%;
  background: var(--gold);
  margin: 0 3px;
  animation: dot-bounce 1.2s ease infinite;
}
.loading-dots span:nth-child(2) { animation-delay: 0.2s; }
.loading-dots span:nth-child(3) { animation-delay: 0.4s; }
@keyframes dot-bounce {
  0%, 80%, 100% { transform: translateY(0); opacity: 0.4; }
  40%           { transform: translateY(-8px); opacity: 1; }
}

/* ── Footer ── */
footer {
  text-align: center;
  padding: 32px;
  border-top: 1px solid var(--border);
  font-size: 12px;
  color: #444455;
  letter-spacing: 0.04em;
}

footer span { color: var(--gold-dim); }

/* ── Animations ── */
@keyframes fadeDown {
  from { opacity: 0; transform: translateY(-12px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeUp {
  from { opacity: 0; transform: translateY(12px); }
  to   { opacity: 1; transform: translateY(0); }
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--gold-dim); }
</style>
</head>
<body>

<!-- ── HERO ── -->
<header class="hero">
  <div class="logo-mark">
    <div class="logo-icon">🎬</div>
    <div class="logo-text">CineFind</div>
  </div>

  <h1>Find Your Next<br><em>Masterpiece</em></h1>
  <p class="subtitle">TF-IDF powered semantic movie search · {{ stats.total_documents }} films indexed</p>

  <!-- Search -->
  <div class="search-wrap">
    <span class="search-icon">🔍</span>
    <input
      id="searchInput"
      class="search-input"
      type="text"
      placeholder="Try 'psychological thriller' or 'space adventure'..."
      autocomplete="off"
      spellcheck="false"
    >
    <button class="search-btn" onclick="doSearch()">Search</button>
  </div>

  <!-- Quick suggestions -->
  <div class="suggestions">
    <div class="suggestion-chip" onclick="suggest('crime mafia')">crime mafia</div>
    <div class="suggestion-chip" onclick="suggest('sci-fi space')">sci-fi space</div>
    <div class="suggestion-chip" onclick="suggest('psychological thriller')">psychological thriller</div>
    <div class="suggestion-chip" onclick="suggest('animated family')">animated family</div>
    <div class="suggestion-chip" onclick="suggest('war history biography')">war biography</div>
    <div class="suggestion-chip" onclick="suggest('romance drama')">romance drama</div>
    <div class="suggestion-chip" onclick="suggest('dark knight batman')">batman</div>
    <div class="suggestion-chip" onclick="suggest('music passion dreams')">music passion</div>
  </div>

  <!-- Stats -->
  <div class="stats-bar">
    <div class="stat-item">
      <div class="stat-value">{{ stats.total_documents }}</div>
      <div class="stat-label">Films</div>
    </div>
    <div class="divider"></div>
    <div class="stat-item">
      <div class="stat-value">{{ stats.vocabulary_size }}</div>
      <div class="stat-label">Terms</div>
    </div>
    <div class="divider"></div>
    <div class="stat-item">
      <div class="stat-value">TF-IDF</div>
      <div class="stat-label">Algorithm</div>
    </div>
  </div>
</header>

<!-- ── RESULTS ── -->
<main class="results-section">
  <div id="resultsArea">
    <div class="state-box">
      <div class="state-icon">🎞️</div>
      <div class="state-title">What are you in the mood for?</div>
      <div class="state-text">Search by theme, genre, director, mood, or anything you remember about a film</div>
    </div>
  </div>
</main>

<footer>
  Built with <span>TF-IDF</span> · Manual implementation · Information Retrieval Project
</footer>

<script>
const input = document.getElementById('searchInput');
const area  = document.getElementById('resultsArea');

// Enter key triggers search
input.addEventListener('keydown', e => {
  if (e.key === 'Enter') doSearch();
});

function suggest(term) {
  input.value = term;
  doSearch();
  input.focus();
}

async function doSearch() {
  const query = input.value.trim();
  if (!query) return;

  // Loading state
  area.innerHTML = `
    <div class="state-box">
      <div class="loading-dots">
        <span></span><span></span><span></span>
      </div>
      <div class="state-text" style="margin-top:16px">Searching the corpus...</div>
    </div>`;

  try {
    const res  = await fetch(`/api/search?q=${encodeURIComponent(query)}&k=8`);
    const data = await res.json();
    renderResults(data, query);
  } catch (err) {
    area.innerHTML = `<div class="state-box">
      <div class="state-icon">⚠️</div>
      <div class="state-title">Search failed</div>
      <div class="state-text">${err.message}</div>
    </div>`;
  }
}

function renderResults(data, query) {
  if (!data.results || data.results.length === 0) {
    area.innerHTML = `<div class="state-box">
      <div class="state-icon">🎭</div>
      <div class="state-title">No matches found</div>
      <div class="state-text">Try different keywords — genre, theme, director, or mood</div>
    </div>`;
    return;
  }

  const { results, query: q, total } = data;
  const queryWords = query.toLowerCase().split(/\s+/);

  let html = `<div class="results-header">
    <div class="results-count">Showing <span>${total}</span> results for "<span>${escHtml(q)}</span>"</div>
    <div class="sort-label">Ranked by relevance</div>
  </div>`;

  results.forEach((m, i) => {
    const pct     = Math.min(m.score_percent, 99.9);
    const circum  = 2 * Math.PI * 30;   // r=30
    const offset  = circum * (1 - pct / 100);
    const stars   = ratingToStars(m.rating);
    const genres  = (m.genre || []).map(g => `<span class="genre-tag">${g}</span>`).join('');
    const cast    = (m.cast || []).slice(0, 3).join(' · ');
    const desc    = highlight(m.description || '', queryWords);
    const delay   = i * 0.07;

    html += `
    <div class="movie-card" style="animation-delay:${delay}s">
      <div class="card-rank">#${i + 1}</div>
      <div class="card-body">
        <div class="movie-title">${escHtml(m.title)}</div>
        <div class="movie-meta">
          <span class="meta-year">${m.year}</span>
          ${genres}
          <span class="director-tag">dir. <span>${escHtml(m.director)}</span></span>
        </div>
        <p class="movie-description">${desc}</p>
        <div class="cast-list">🎭 ${escHtml(cast)}</div>
      </div>
      <div class="score-badge">
        <div class="score-ring">
          <svg width="72" height="72" viewBox="0 0 72 72">
            <circle class="score-bg"   cx="36" cy="36" r="30" stroke-dasharray="${circum}"/>
            <circle class="score-fill" cx="36" cy="36" r="30"
              stroke-dasharray="${circum}"
              stroke-dashoffset="${offset}"/>
          </svg>
          <div class="score-text">
            <div class="score-number">${pct.toFixed(0)}</div>
            <div class="score-pct">MATCH %</div>
          </div>
        </div>
        <div class="rating-stars">${stars}</div>
      </div>
    </div>`;
  });

  area.innerHTML = html;
}

function highlight(text, words) {
  let result = escHtml(text);
  words.forEach(w => {
    if (w.length < 3) return;
    const re = new RegExp(`(${w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})`, 'gi');
    result = result.replace(re, '<mark>$1</mark>');
  });
  return result;
}

function ratingToStars(rating) {
  const full  = Math.floor(rating / 2);
  const half  = (rating / 2 - full) >= 0.5 ? 1 : 0;
  const empty = 5 - full - half;
  return '★'.repeat(full) + (half ? '½' : '') + '☆'.repeat(empty);
}

function escHtml(s) {
  return String(s)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;')
    .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
</script>
</body>
</html>"""


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the main search page."""
    return render_template_string(HTML, stats=stats)


@app.route('/api/search')
def search_api():
    """
    Search endpoint.
    GET /api/search?q=<query>&k=<top_k>

    Returns JSON: { query, total, results: [...] }
    """
    query = request.args.get('q', '').strip()
    top_k = int(request.args.get('k', 5))

    if not query:
        return jsonify({'error': 'Query parameter `q` is required'}), 400

    results = engine.search(query, top_k=top_k)

    return jsonify({
        'query':   query,
        'total':   len(results),
        'results': results,
    })


@app.route('/api/stats')
def stats_api():
    """Return engine statistics."""
    return jsonify(engine.get_stats())


@app.route('/api/movies')
def movies_api():
    """Return all movies (for browsing)."""
    return jsonify(engine.documents)


# ─── Run ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    app.run(debug=False, port=5000, host='0.0.0.0')