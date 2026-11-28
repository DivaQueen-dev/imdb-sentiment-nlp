"""Load the bundled sample dataset or the full IMDB dataset."""

import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SAMPLE_PATH = DATA_DIR / "sample_reviews.csv"
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
IMDB_DIR = DATA_DIR / "aclImdb"
IMDB_CSV = DATA_DIR / "imdb_reviews.csv"


def load_sample() -> pd.DataFrame:
    """Small hand-written dataset bundled with the repo (runs instantly)."""
    return pd.read_csv(SAMPLE_PATH)


def download_imdb() -> Path:
    """Download and extract the Stanford Large Movie Review Dataset (~80 MB)."""
    if IMDB_DIR.exists():
        print(f"IMDB data already present at {IMDB_DIR}")
        return IMDB_DIR
    archive = DATA_DIR / "aclImdb_v1.tar.gz"
    if not archive.exists():
        print(f"Downloading {IMDB_URL} (about 80 MB)...")
        urllib.request.urlretrieve(IMDB_URL, archive)
    print("Extracting...")
    with tarfile.open(archive, "r:gz") as tar:
        try:
            tar.extractall(DATA_DIR, filter="data")  # safe mode (Python 3.12+)
        except TypeError:
            tar.extractall(DATA_DIR)  # older Python versions
    archive.unlink()
    return IMDB_DIR


def load_imdb() -> pd.DataFrame:
    """Load all 50,000 IMDB reviews into one DataFrame (cached as CSV)."""
    if IMDB_CSV.exists():
        return pd.read_csv(IMDB_CSV)
    download_imdb()
    rows = []
    for split in ("train", "test"):
        for label in ("pos", "neg"):
            for f in sorted((IMDB_DIR / split / label).glob("*.txt")):
                rows.append({
                    "review": f.read_text(encoding="utf-8"),
                    "sentiment": "positive" if label == "pos" else "negative",
                })
    df = pd.DataFrame(rows)
    df.to_csv(IMDB_CSV, index=False)
    print(f"Saved {len(df):,} reviews to {IMDB_CSV}")
    return df


def load_dataset(name: str) -> pd.DataFrame:
    if name == "sample":
        return load_sample()
    if name == "imdb":
        return load_imdb()
    raise ValueError(f"Unknown dataset '{name}'. Use 'sample' or 'imdb'.")


if __name__ == "__main__":
    download_imdb()
