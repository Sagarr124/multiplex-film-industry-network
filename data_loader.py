"""
data_loader.py
--------------
Load and preprocess the TMDB 5000 Movies and Credits datasets.

Datasets used:
  - tmdb_5000_movies.csv   : movie metadata including production companies (JSON)
  - tmdb_5000_credits.csv  : cast and crew per film (JSON arrays)

Output: a merged, cleaned DataFrame ready for network construction.
"""

import json
import ast
import pandas as pd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_parse_json(value):
    """Safely parse a JSON string or Python-literal string into a Python object."""
    if pd.isna(value) or value == "":
        return []
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        try:
            return ast.literal_eval(str(value))
        except (ValueError, SyntaxError):
            return []


def _extract_directors(crew_list):
    """Return a list of {id, name} dicts for everyone whose job is 'Director'."""
    return [
        {"id": member["id"], "name": member["name"]}
        for member in crew_list
        if member.get("job") == "Director"
    ]


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

def load_and_preprocess(
    movies_path: str = "tmdb_5000_movies.csv",
    credits_path: str = "tmdb_5000_credits.csv",
) -> pd.DataFrame:
    """
    Load, parse and merge the two TMDB CSV files.

    Returns
    -------
    pd.DataFrame with columns:
        id, movie_title, budget, revenue, vote_average, release_date,
        genres, production_companies, cast, crew, directors
    """
    # ---- Movies --------------------------------------------------------
    print("Loading movies …")
    movies = pd.read_csv(movies_path)
    for col in ("production_companies", "genres", "keywords",
                "production_countries", "spoken_languages"):
        if col in movies.columns:
            movies[col] = movies[col].apply(safe_parse_json)
    print(f"  {len(movies):,} movies loaded.")

    # ---- Credits -------------------------------------------------------
    print("Loading credits …")
    credits = pd.read_csv(credits_path)
    credits["cast"] = credits["cast"].apply(safe_parse_json)
    credits["crew"] = credits["crew"].apply(safe_parse_json)
    print(f"  {len(credits):,} credit entries loaded.")

    # ---- Merge ---------------------------------------------------------
    print("Merging …")
    merged = movies.merge(credits, left_on="id", right_on="movie_id", how="inner")

    # Resolve duplicate title column
    if "title_x" in merged.columns:
        merged = merged.rename(columns={"title_x": "movie_title"})
    elif "title" in merged.columns:
        merged = merged.rename(columns={"title": "movie_title"})

    # Drop rows with empty cast (unusable for actor layers)
    merged = merged[merged["cast"].apply(lambda c: len(c) > 0)].reset_index(drop=True)

    # Derive director list from crew
    merged["directors"] = merged["crew"].apply(_extract_directors)

    # Keep a tidy subset of columns
    keep = [
        "id", "movie_title", "budget", "revenue", "vote_average",
        "release_date", "genres", "production_companies",
        "cast", "crew", "directors",
    ]
    merged = merged[[c for c in keep if c in merged.columns]]

    print(f"  Merged dataset: {len(merged):,} films with cast/crew data.\n")
    return merged


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def get_dataset_summary(df: pd.DataFrame) -> dict:
    """
    Print and return high-level statistics about the loaded dataset.
    Actors are counted from the top-10 billed cast per film.
    """
    actors, directors, companies = set(), set(), set()

    for _, row in df.iterrows():
        for actor in row["cast"][:10]:
            actors.add(actor["id"])
        for d in row["directors"]:
            directors.add(d["id"])
        for c in row["production_companies"]:
            companies.add(c["id"])

    summary = {
        "movies":    len(df),
        "actors":    len(actors),
        "directors": len(directors),
        "companies": len(companies),
    }

    print("=" * 50)
    print("  DATASET SUMMARY")
    print("=" * 50)
    print(f"  Movies                : {summary['movies']:>6,}")
    print(f"  Unique actors (top-10): {summary['actors']:>6,}")
    print(f"  Unique directors      : {summary['directors']:>6,}")
    print(f"  Unique companies      : {summary['companies']:>6,}")
    print("=" * 50 + "\n")

    return summary

