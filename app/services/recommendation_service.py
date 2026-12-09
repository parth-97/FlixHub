"""Content-based recommendations: TF-IDF rows compared by cosine similarity on demand."""
import difflib
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from app.utils.preprocessing import TextCleaner

logger = logging.getLogger(__name__)
TYPES = {"movies": "Movie", "tv_shows": "TV Show"}


class ArtifactError(RuntimeError):
    """Model artifacts are missing, corrupt or inconsistent."""


class TitleNotFound(LookupError):
    def __init__(self, query: str, suggestions: list[str]):
        super().__init__(query)
        self.query, self.suggestions = query, suggestions


def title_key(title: str) -> str:
    # Titles made only of symbols normalise to "", so fall back to the raw text.
    return TextCleaner.normalize(title) or " ".join(str(title).casefold().split())


class RecommendationService:
    def __init__(self, items: pd.DataFrame, matrix, embeddings: np.ndarray | None = None,
                 semantic_weight: float = 0.6):
        if matrix.shape[0] != len(items):
            raise ArtifactError(f"Row mismatch: {matrix.shape[0]} vectors, {len(items)} titles")
        if embeddings is not None and embeddings.shape[0] != len(items):
            raise ArtifactError("Embedding rows do not match titles")
        if not 0 <= semantic_weight <= 1:
            raise ValueError("semantic_weight must be between 0 and 1")
        self.matrix = matrix.tocsr()
        self.embeddings = None if embeddings is None else embeddings.astype(np.float32)
        self.semantic_weight = semantic_weight
        self.records = [self._record(row) for row in items.to_dict("records")]
        self.types = np.array([r["type"] for r in self.records])
        self.ids = {r["id"]: i for i, r in enumerate(self.records)}
        if len(self.ids) != len(self.records):
            raise ArtifactError("show_id values are not unique")
        self.keys = [title_key(r["title"]) for r in self.records]
        self.by_key: dict[str, list[int]] = {}
        for i, key in enumerate(self.keys):
            self.by_key.setdefault(key, []).append(i)
        added = pd.to_datetime(items["date_added"].str.strip(), format="%B %d, %Y", errors="coerce")
        order = added.reset_index(drop=True).dropna().sort_values(ascending=False, kind="stable")
        self.recent_order = order.index.to_numpy()

    @staticmethod
    def _record(row: dict) -> dict:
        year = str(row["release_year"]).strip()
        return {
            "id": row["show_id"], "title": row["title"], "type": row["type"],
            "release_year": int(float(year)) if year else None,
            "genres": [g.strip() for g in row["listed_in"].split(",") if g.strip()],
            **{name: row[name] or None for name in
               ("rating", "duration", "description", "director", "cast", "country", "date_added")},
        }

    @classmethod
    def load(cls, directory: Path, semantic_weight: float = 0.6) -> "RecommendationService":
        """Load and verify artifacts. The pickled vectorizer is never unpickled when serving."""
        directory = Path(directory)
        try:
            manifest = json.loads((directory / "manifest.json").read_text())
            for name in ("movie_data.csv", "tfidf_matrix.npz", *(["embeddings.npy"] if "embeddings.npy" in manifest["sha256"] else [])):
                digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
                if digest != manifest["sha256"][name]:
                    raise ArtifactError(f"Checksum mismatch for {name}; retrain the model")
            items = pd.read_csv(directory / "movie_data.csv", dtype=str, keep_default_na=False)
            matrix = load_npz(directory / "tfidf_matrix.npz")
            if matrix.shape[0] != manifest["rows"]:
                raise ArtifactError("Matrix does not match manifest")
            embeddings = None
            if "embeddings.npy" in manifest["sha256"]:
                embeddings = np.load(directory / "embeddings.npy", allow_pickle=False)
            service = cls(items, matrix, embeddings, semantic_weight)
        except ArtifactError:
            raise
        except (OSError, KeyError, ValueError) as exc:
            raise ArtifactError(f"Cannot load artifacts from {directory}: {exc}") from exc
        logger.info("Loaded %d titles, %d features, semantic=%s", *matrix.shape,
                    service.semantic_enabled)
        return service

    # ---- lookup -------------------------------------------------------------
    def _rank_matches(self, query: str, indices: list[int]) -> list[int]:
        """Exact spelling first, then newest release."""
        return sorted(indices, key=lambda i: (self.records[i]["title"] != query,
                                              -(self.records[i]["release_year"] or 0), i))

    def find(self, title: str | None = None, item_id: str | None = None) -> tuple[int, list[int]]:
        """Return (row index, other rows sharing the title). Only whole titles match."""
        if item_id:
            if item_id not in self.ids:
                raise TitleNotFound(item_id, [])
            index = self.ids[item_id]
            return index, [i for i in self.by_key[self.keys[index]] if i != index]
        query = (title or "").strip()
        matches = self.by_key.get(title_key(query), []) if query else []
        if not matches:
            raise TitleNotFound(query, [r["title"] for r in self.search(query, 5)])
        ranked = self._rank_matches(query, matches)
        return ranked[0], ranked[1:]

    def search(self, query: str, limit: int = 8) -> list[dict]:
        """Autocomplete: exact, prefix, word prefix, substring; fuzzy only if nothing else."""
        needle = title_key(query)
        if not needle:
            return []
        hits = []
        for i, key in enumerate(self.keys):
            if key == needle:
                tier = 0
            elif key.startswith(needle):
                tier = 1
            elif f" {needle}" in key:
                tier = 2
            elif needle in key:
                tier = 3
            else:
                continue
            hits.append((tier, len(key), -(self.records[i]["release_year"] or 0), i))
        indices = [h[-1] for h in sorted(hits)[:limit]]
        if not indices:
            close = difflib.get_close_matches(needle, list(self.by_key), n=limit, cutoff=0.65)
            indices = [i for key in close for i in self.by_key[key]][:limit]
        return [self.records[i] for i in indices]

    def details(self, title: str | None = None, item_id: str | None = None) -> dict:
        index, others = self.find(title, item_id)
        return {**self.records[index], "other_matches": [self.records[i] for i in others]}

    def recent(self, limit: int = 12) -> dict:
        return {name: [self.records[i] for i in
                       self.recent_order[self.types[self.recent_order] == kind][:limit]]
                for name, kind in TYPES.items()}

    # ---- recommendations ----------------------------------------------------
    @property
    def semantic_enabled(self) -> bool:
        return self.embeddings is not None and self.semantic_weight > 0

    def similarities(self, index: int) -> np.ndarray:
        """One row of the cosine matrix. Rows are L2-normalised, so dot = cosine.

        Blends keyword similarity (TF-IDF: shared cast, genres, words) with meaning
        similarity (sentence embeddings) when embeddings are available."""
        keyword = (self.matrix @ self.matrix[index].T).toarray().ravel()
        if not self.semantic_enabled:
            return keyword
        meaning = np.clip(self.embeddings @ self.embeddings[index], 0, 1)
        return (1 - self.semantic_weight) * keyword + self.semantic_weight * meaning

    def recommend(self, title: str | None = None, item_id: str | None = None,
                  limit: int = 10, min_score: float = 0.01) -> dict:
        """Up to `limit` movies and `limit` TV shows scoring at least `min_score`."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be between 0 and 1")
        index, others = self.find(title, item_id)
        scores = self.similarities(index)
        eligible = (scores >= min_score) & (scores > 0)
        # Exclude the selected title, including any re-listing of the same work.
        source = self.records[index]
        for i in self.by_key[self.keys[index]]:
            other = self.records[i]
            if i == index or (other["type"], other["release_year"], other["description"]) == (
                    source["type"], source["release_year"], source["description"]):
                eligible[i] = False
        result = {"query": source, "other_matches": [self.records[i] for i in others]}
        for name, kind in TYPES.items():
            candidates = np.flatnonzero(eligible & (self.types == kind))
            if len(candidates) > limit:
                # Keep everything tied with the cut-off score so ordering stays deterministic.
                cutoff = -np.partition(-scores[candidates], limit - 1)[limit - 1]
                candidates = candidates[scores[candidates] >= cutoff]
            top = candidates[np.argsort(-scores[candidates], kind="stable")][:limit]
            result[name] = [{**self.records[i], "score": round(min(float(scores[i]), 1.0), 4)}
                            for i in top]
        return result
