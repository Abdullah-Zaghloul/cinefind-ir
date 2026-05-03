"""
preprocessing.py
----------------
Text cleaning and normalization pipeline for the movie search engine.
Handles tokenization, stopword removal, and stemming — all from scratch.
"""

import re
import math


# ─── Stopwords (built-in, no NLTK dependency) ────────────────────────────────

STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you',
    "you're", "you've", "you'll", "you'd", 'your', 'yours', 'yourself',
    'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her',
    'hers', 'herself', 'it', "it's", 'its', 'itself', 'they', 'them',
    'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom',
    'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are',
    'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having',
    'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
    'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for',
    'with', 'about', 'against', 'between', 'into', 'through', 'during',
    'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down',
    'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further',
    'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how',
    'all', 'both', 'each', 'few', 'more', 'most', 'other', 'some',
    'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than',
    'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't",
    'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y',
    'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't",
    'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven',
    "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn',
    "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn',
    "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't",
    'wouldn', "wouldn't", 'also', 'yet', 'however', 'although', 'though',
    'since', 'upon', 'within', 'without', 'along', 'following', 'across'
}


# ─── Porter Stemmer (simplified, from scratch) ───────────────────────────────

class PorterStemmer:
    """
    Simplified Porter Stemmer — implements the core suffix-stripping rules.
    Good enough for IR tasks without external dependencies.
    """

    def _has_vowel(self, word):
        return bool(re.search(r'[aeiou]', word))

    def _ends_double_consonant(self, word):
        return (len(word) >= 2 and
                word[-1] == word[-2] and
                word[-1] not in 'aeiou')

    def stem(self, word):
        if len(word) <= 2:
            return word

        word = word.lower()

        # Step 1a: plurals
        if word.endswith('sses'):
            word = word[:-2]
        elif word.endswith('ies'):
            word = word[:-2]
        elif word.endswith('ss'):
            pass
        elif word.endswith('s') and len(word) > 3:
            word = word[:-1]

        # Step 1b: -ed, -ing
        if word.endswith('eed'):
            if len(word[:-3]) > 0:
                word = word[:-1]
        elif word.endswith('ed') and self._has_vowel(word[:-2]):
            word = word[:-2]
            if word.endswith('at') or word.endswith('bl') or word.endswith('iz'):
                word += 'e'
            elif self._ends_double_consonant(word) and not word.endswith(('l', 's', 'z')):
                word = word[:-1]
        elif word.endswith('ing') and self._has_vowel(word[:-3]):
            word = word[:-3]
            if word.endswith('at') or word.endswith('bl') or word.endswith('iz'):
                word += 'e'
            elif self._ends_double_consonant(word) and not word.endswith(('l', 's', 'z')):
                word = word[:-1]

        # Step 1c: -y → -i
        if word.endswith('y') and self._has_vowel(word[:-1]):
            word = word[:-1] + 'i'

        # Step 2: common suffixes
        suffixes_2 = [
            ('ational', 'ate'), ('tional', 'tion'), ('enci', 'ence'),
            ('anci', 'ance'), ('izer', 'ize'), ('bli', 'ble'),
            ('alli', 'al'), ('entli', 'ent'), ('eli', 'e'),
            ('ousli', 'ous'), ('ization', 'ize'), ('ation', 'ate'),
            ('ator', 'ate'), ('alism', 'al'), ('iveness', 'ive'),
            ('fulness', 'ful'), ('ousness', 'ous'), ('aliti', 'al'),
            ('iviti', 'ive'), ('biliti', 'ble'),
        ]
        for suffix, replacement in suffixes_2:
            if word.endswith(suffix):
                stem = word[:-len(suffix)]
                if len(stem) > 1:
                    word = stem + replacement
                break

        # Step 3: more suffixes
        suffixes_3 = [
            ('icate', 'ic'), ('ative', ''), ('alize', 'al'),
            ('iciti', 'ic'), ('ical', 'ic'), ('ful', ''), ('ness', ''),
        ]
        for suffix, replacement in suffixes_3:
            if word.endswith(suffix):
                stem = word[:-len(suffix)]
                if len(stem) > 1:
                    word = stem + replacement
                break

        # Step 4: remove derivational suffixes
        suffixes_4 = [
            'ement', 'ment', 'ance', 'ence', 'able', 'ible',
            'ant', 'ent', 'ion', 'ism', 'ate', 'iti', 'ous',
            'ive', 'ize', 'al', 'er', 'ic',
        ]
        for suffix in suffixes_4:
            if word.endswith(suffix):
                stem = word[:-len(suffix)]
                if len(stem) > 2:
                    word = stem
                break

        # Step 5: clean up
        if word.endswith('e') and len(word) > 4:
            word = word[:-1]

        if self._ends_double_consonant(word) and word.endswith('l') and len(word) > 3:
            word = word[:-1]

        return word


# ─── Main Preprocessing Pipeline ─────────────────────────────────────────────

_stemmer = PorterStemmer()


def tokenize(text: str) -> list[str]:
    """Lowercase and split text into word tokens."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()     # normalize whitespace
    return text.split()


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Filter out stopwords from token list."""
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def stem_tokens(tokens: list[str]) -> list[str]:
    """Apply Porter stemming to each token."""
    return [_stemmer.stem(t) for t in tokens]


def preprocess(text: str, stem: bool = True) -> list[str]:
    """
    Full pipeline: tokenize → remove stopwords → (optionally) stem.

    Parameters
    ----------
    text : str
        Raw input text.
    stem : bool
        Whether to apply stemming (default True).

    Returns
    -------
    list[str]
        Cleaned and normalized tokens.
    """
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    if stem:
        tokens = stem_tokens(tokens)
    return tokens


def build_document_text(movie: dict) -> str:
    """
    Combine all relevant movie fields into a single searchable text blob.
    Weights important fields by repeating them (title × 3, genre × 2).
    """
    parts = []

    # Title repeated for higher weight
    parts.extend([movie.get('title', '')] * 3)

    # Genres repeated for medium weight
    genres = movie.get('genre', [])
    if isinstance(genres, list):
        parts.extend(genres * 2)
    else:
        parts.extend([genres] * 2)

    # Director
    parts.append(movie.get('director', ''))

    # Cast members
    cast = movie.get('cast', [])
    parts.extend(cast)

    # Description (most content)
    parts.append(movie.get('description', ''))

    # Year as string
    parts.append(str(movie.get('year', '')))

    return ' '.join(parts)