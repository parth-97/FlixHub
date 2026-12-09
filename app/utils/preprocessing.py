"""Cleaning and feature engineering, grown from the notebook's TextCleaner."""
import re
import unicodedata

import pandas as pd

REQUIRED_COLUMNS = ["title", "type"]
TEXT_COLUMNS = ["show_id", "type", "title", "director", "cast", "country",
                "date_added", "rating", "duration", "listed_in", "description"]

# How many times each field is repeated in the document; higher = more influence.
# Titles are deliberately excluded: shared words ("Water", "Love") created false matches.
FIELD_WEIGHTS = {"director": 2, "cast": 1, "listed_in": 2,
                 "country": 1, "rating": 1, "type": 1, "description": 1}
MAX_CAST = 10

# Generic words in descriptions. Applied to prose only, so names are never filtered.
STOP_WORDS = frozenset("""a about after all also an and are as at be been before but by can for from
had has have he her hers him his how i if in into is it its more most must new no not of off on one
only or other our out over she so some than that the their them then there these they this those to
two under up us was we were what when where which while who whom why will with you your""".split())


class TextCleaner:
    """Text normalisation used for both training features and title lookup."""

    @staticmethod
    def normalize(text: str) -> str:
        """Casefold, strip accents and punctuation, collapse whitespace. Keeps non-Latin text."""
        decomposed = unicodedata.normalize("NFKD", str(text).casefold())
        # Drop Latin-style accents only; other scripts keep their combining marks.
        stripped = "".join(c for c in decomposed if not "̀" <= c <= "ͯ")
        stripped = unicodedata.normalize("NFC", stripped).replace("&", " and ")
        stripped = re.sub(r"['’]", "", stripped)
        return " ".join(re.sub(r"[^\wऀ-෿฀-๿]+|_", " ", stripped).split())

    def join_entities(self, texts: str, limit: int | None = None) -> list[str]:
        """'Mike Flanagan, Kate Siegel' -> ['mikeflanagan', 'katesiegel'] (one token per entity)."""
        tokens = (self.normalize(part).replace(" ", "") for part in str(texts).split(","))
        return list(dict.fromkeys(t for t in tokens if t))[:limit]

    def clean_description(self, text: str) -> str:
        return " ".join(w for w in self.normalize(text).split() if w not in STOP_WORDS)

    def build_document(self, row: dict) -> str:
        fields = {
            # Prefixes keep a person, genre, etc. from colliding with an ordinary word.
            "director": " ".join(f"dir_{t}" for t in self.join_entities(row["director"])),
            "cast": " ".join(f"cast_{t}" for t in self.join_entities(row["cast"], MAX_CAST)),
            "listed_in": " ".join(f"genre_{t}" for t in self.join_entities(row["listed_in"])),
            "country": " ".join(f"country_{t}" for t in self.join_entities(row["country"])),
            "rating": " ".join(f"rating_{t}" for t in self.join_entities(row["rating"])),
            "type": " ".join(f"type_{t}" for t in self.join_entities(row["type"])),
            "description": self.clean_description(row["description"]),
        }
        return " ".join(" ".join([fields[name]] * weight)
                        for name, weight in FIELD_WEIGHTS.items() if fields[name])


def clean_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values, repair misplaced values and drop duplicate / untitled rows."""
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df = raw.copy()
    for col in TEXT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).str.strip()
    year = df["release_year"] if "release_year" in df.columns else pd.Series(pd.NA, index=df.index)
    df["release_year"] = pd.to_numeric(year, errors="coerce").astype("Int64")

    # Some rows of the public dataset hold the duration in the rating column.
    misplaced = df["rating"].str.fullmatch(r"\d+ min")
    df.loc[misplaced & (df["duration"] == ""), "duration"] = df.loc[misplaced, "rating"]
    df.loc[misplaced, "rating"] = ""

    df = df[df["title"] != ""]
    # Same title alone is not a duplicate (remakes exist), so compare identifying fields too.
    key = pd.DataFrame({
        "t": df["title"].map(TextCleaner.normalize), "k": df["type"], "y": df["release_year"],
        "d": df["director"], "x": df["description"],
    })
    df = df[~key.duplicated()].reset_index(drop=True)

    # Guarantee a unique, non-empty identifier per row.
    bad_id = (df["show_id"] == "") | df["show_id"].duplicated()
    df.loc[bad_id, "show_id"] = [f"row{i}" for i in df.index[bad_id]]
    return df[TEXT_COLUMNS[:7] + ["release_year"] + TEXT_COLUMNS[7:]]
