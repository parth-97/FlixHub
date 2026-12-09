"""Build model artifacts from the Netflix CSV.

Usage: python -m scripts.train_model [--data data/netflix_data.csv] [--out artifacts]
"""
import argparse
import hashlib
import json
import logging
import pickle
from typing import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from app.config import BASE_DIR
from app.utils.preprocessing import TextCleaner, clean_dataset

logger = logging.getLogger("train")
ARTIFACT_FILES = ["movie_data.csv", "tfidf_matrix.npz", "tfidf_vectorizer.pkl"]
EMBEDDING_FILE = "embeddings.npy"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def embedding_text(row: dict) -> str:
    """Natural text for the sentence model: it reads meaning, so no tokenised features here."""
    return f"{row['type']}. {row['listed_in']}. {row['description']}"


def sentence_encoder(model_name: str) -> Callable[[list[str]], np.ndarray]:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit("Embeddings need: pip install -r requirements-train.txt "
                         "(or run with --no-embeddings for TF-IDF only)") from exc
    model = SentenceTransformer(model_name)
    return lambda texts: model.encode(texts, batch_size=64, show_progress_bar=True)


def train(data_path: Path, out_dir: Path, embedder: Callable[[list[str]], np.ndarray] | None = None,
          embedding_model: str = "custom") -> dict:
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    raw = pd.read_csv(data_path)
    df = clean_dataset(raw)
    if df.empty:
        raise ValueError("No usable rows after cleaning")
    cleaner = TextCleaner()
    documents = [cleaner.build_document(row) for row in df.to_dict("records")]

    # Documents are already normalised, so split on whitespace only.
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\S\S+", lowercase=False,
                                 sublinear_tf=True, dtype=np.float32)
    matrix = vectorizer.fit_transform(documents).tocsr()

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "movie_data.csv", index=False, lineterminator="\n")
    save_npz(out_dir / "tfidf_matrix.npz", matrix)
    with open(out_dir / "tfidf_vectorizer.pkl", "wb") as handle:
        pickle.dump(vectorizer, handle)

    files = list(ARTIFACT_FILES)
    if embedder is not None:
        vectors = np.asarray(embedder([embedding_text(r) for r in df.to_dict("records")]),
                             dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(df):
            raise ValueError("Embedder must return one vector per title")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.where(norms == 0, 1, norms)   # unit length: dot product = cosine
        np.save(out_dir / EMBEDDING_FILE, vectors.astype(np.float16), allow_pickle=False)
        files.append(EMBEDDING_FILE)
    else:
        (out_dir / EMBEDDING_FILE).unlink(missing_ok=True)   # never leave stale vectors behind

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_rows": len(raw), "rows": len(df), "features": matrix.shape[1],
        "nonzeros": int(matrix.nnz), "sklearn_version": sklearn.__version__,
        "embedding_model": embedding_model if embedder is not None else None,
        "sha256": {name: sha256(out_dir / name) for name in files},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info("Trained on %d rows (%d removed), %d features -> %s",
                len(df), len(raw) - len(df), matrix.shape[1], out_dir)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE_DIR / "data" / "netflix_data.csv")
    parser.add_argument("--out", type=Path, default=BASE_DIR / "artifacts")
    parser.add_argument("--no-embeddings", action="store_true", help="TF-IDF only")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="sentence-transformers model name")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    embedder = None if args.no_embeddings else sentence_encoder(args.model)
    train(args.data, args.out, embedder, args.model)


if __name__ == "__main__":
    main()
