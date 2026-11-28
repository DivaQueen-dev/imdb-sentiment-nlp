"""Text preprocessing utilities for sentiment analysis.

Pure Python + regex, so there are no heavy NLP dependencies to install.
Steps:
    1. Lowercase
    2. Remove HTML tags (IMDB reviews contain <br /> tags), URLs and numbers
    3. Expand common contractions ("don't" -> "do not")
    4. Remove punctuation
    5. Remove stopwords (but KEEP negation words like "not", "no", "never")
    6. Negation handling: "not good" -> "not_good" so the model can tell
       "good" and "not good" apart
"""

import re

# A compact English stopword list. Negation words are deliberately left out
# because they flip sentiment ("not good" vs "good").
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "so", "than", "too",
    "of", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from",
    "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "once", "here", "there", "when", "where", "why", "how", "all",
    "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "only", "own", "same", "very", "s", "t", "can", "will", "just", "should",
    "now", "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
    "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself",
    "she", "her", "hers", "herself", "it", "its", "itself", "they", "them",
    "their", "theirs", "themselves", "what", "which", "who", "whom", "this",
    "that", "these", "those", "am", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "having", "do", "does", "did", "doing",
    "would", "could", "also", "movie", "film", "one", "even", "get", "got",
    "really", "much", "make", "made", "see", "seen", "watch", "watched",
}

NEGATIONS = {"not", "no", "never", "nor", "nothing", "nobody", "neither", "nowhere", "hardly"}

CONTRACTIONS = {
    "won't": "will not",
    "can't": "can not",
    "cannot": "can not",
    "n't": " not",
    "'re": " are",
    "'s": " is",
    "'d": " would",
    "'ll": " will",
    "'ve": " have",
    "'m": " am",
}

_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_SPACES_RE = re.compile(r"\s+")
_CLAUSE_RE = re.compile(r"[.!?,;:]+")


def expand_contractions(text: str) -> str:
    """Expand English contractions. Order matters: whole words first."""
    text = text.replace("’", "'")  # curly apostrophe -> straight
    for short, full in CONTRACTIONS.items():
        text = text.replace(short, full)
    return text


def tokenize(text: str) -> list[str]:
    """Clean text and return a list of tokens (before stopword removal)."""
    text = text.lower()
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = expand_contractions(text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _SPACES_RE.sub(" ", text).strip()
    return text.split() if text else []


def handle_negation(tokens: list[str], window: int = 2) -> list[str]:
    """Attach negation words to the next `window` non-stopword tokens.

    ["not", "good", "acting", "plot"] -> ["not_good", "not_acting", "plot"]
    """
    result = []
    negate_left = 0
    for tok in tokens:
        if tok in NEGATIONS:
            negate_left = window
            continue
        if tok in STOPWORDS:
            continue
        if negate_left > 0:
            result.append(f"not_{tok}")
            negate_left -= 1
        else:
            result.append(tok)
    return result


def clean_text(text: str, negation: bool = True) -> str:
    """Full preprocessing pipeline. Returns a single cleaned string."""
    if not isinstance(text, str):
        return ""
    # Split into clauses so negation never leaks past . ! ? , ; :
    # ("not bad. The acting was great" must keep "great" positive)
    text = _URL_RE.sub(" ", _HTML_RE.sub(" . ", text))
    clauses = _CLAUSE_RE.split(text)
    tokens = []
    for clause in clauses:
        clause_tokens = tokenize(clause)
        if negation:
            tokens.extend(handle_negation(clause_tokens))
        else:
            tokens.extend(t for t in clause_tokens if t not in STOPWORDS)
    tokens = [t for t in tokens if len(t) > 1]
    return " ".join(tokens)


if __name__ == "__main__":
    demo = "I didn't like this movie at all.<br /><br />The acting was NOT good!"
    print("Original:", demo)
    print("Cleaned: ", clean_text(demo))
