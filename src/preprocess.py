import re
import pandas as pd

from config import (
    RAW_DATA_PATH,
    PYTHON_DEBUG_POSTS_PATH,
    DEBUG_KEYWORDS,
    EXCLUDE_TITLE_PREFIXES,
    MIN_YEAR,
)


KEEP_COLUMNS = [
    "question_id",
    "title",
    "body",
    "tags",
    "programming_language",
    "creation_date",
    "creation_year",
    "score",
    "answer_count",
    "has_accepted_answer",
    "accepted_answer_score",
    "top_answer_score",
    "quality_score",
    "difficulty_score",
    "has_code",
]


def strip_html(text: str) -> str:
    """Remove HTML tags and decode common entities."""
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    text = text.replace("&quot;", '"').replace("&#39;", "'")
    return re.sub(r"\s+", " ", text).strip()


def build_keyword_pattern(keywords: list[str]) -> str:
    escaped = [re.escape(keyword) for keyword in keywords]
    return "|".join(escaped)


def contains_debug_keywords(series: pd.Series, pattern: str) -> pd.Series:
    return series.fillna("").str.contains(pattern, case=False, regex=True)


def exclude_non_debug_titles(series: pd.Series, prefixes: list[str]) -> pd.Series:
    series = series.fillna("").str.lower().str.strip()
    mask = pd.Series(False, index=series.index)
    for prefix in prefixes:
        mask = mask | series.str.startswith(prefix)
    return ~mask


def preprocess_data() -> pd.DataFrame:
    print(f"Loading raw data from: {RAW_DATA_PATH}")
    df = pd.read_csv(RAW_DATA_PATH)

    print(f"Initial shape: {df.shape}")

    # Filter to Python posts
    python_mask = (
        df["programming_language"].fillna("").str.lower().eq("python")
        | df["tags"].fillna("").str.contains("python", case=False)
    )
    df = df[python_mask]
    print(f"After Python filter: {df.shape}")

    # Filter by year
    df = df[df["creation_year"] >= MIN_YEAR]
    print(f"After year filter ({MIN_YEAR}+): {df.shape}")

    # Strip HTML from body
    df["body"] = df["body"].fillna("").apply(strip_html)

    # Filter to debugging/error-related posts
    debug_pattern = build_keyword_pattern(DEBUG_KEYWORDS)
    debug_mask = (
        contains_debug_keywords(df["title"], debug_pattern)
        | contains_debug_keywords(df["body"], debug_pattern)
    )
    df = df[debug_mask]
    print(f"After debug keyword filter: {df.shape}")

    # Exclude broad how-to / conceptual titles
    title_mask = exclude_non_debug_titles(df["title"], EXCLUDE_TITLE_PREFIXES)
    df = df[title_mask]
    print(f"After title exclusion filter: {df.shape}")

    # Keep only posts with at least one answer
    df = df[df["answer_count"] > 0]
    print(f"After answer_count > 0 filter: {df.shape}")

    # Keep only selected columns that exist
    available_columns = [col for col in KEEP_COLUMNS if col in df.columns]
    df = df[available_columns]

    # Drop duplicates
    df = df.drop_duplicates(subset=["question_id"])
    print(f"After duplicate removal: {df.shape}")

    # Save the output to interim folder
    df.to_csv(PYTHON_DEBUG_POSTS_PATH, index=False)
    print(f"Saved filtered dataset to: {PYTHON_DEBUG_POSTS_PATH}")

    return df


if __name__ == "__main__":
    filtered_df = preprocess_data()

    print("\nSample rows:")
    print(filtered_df[["question_id", "title", "tags"]].head(10))
