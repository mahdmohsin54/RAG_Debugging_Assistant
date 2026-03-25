import re
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import LABELED_DATA_PATH, TOP_K, STOPWORDS, RRF_K


def improved_tokenize(text: str) -> list[str]:
    """Tokenize with HTML stripping, lowercasing, stopword removal, and suffix stemming."""
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = text.lower()
    text = re.sub(r"[^a-z0-9_ ]", " ", text)
    tokens = text.split()

    result = []
    for t in tokens:
        if len(t) < 2 or t in STOPWORDS:
            continue
        # Simple suffix stemming (Porter-lite)
        stemmed = _simple_stem(t)
        result.append(stemmed)
    return result


def _simple_stem(word: str) -> str:
    """Lightweight suffix stripping."""
    if word.endswith("ation"):
        return word[:-5] if len(word) > 7 else word
    if word.endswith("ness"):
        return word[:-4] if len(word) > 6 else word
    if word.endswith("ment"):
        return word[:-4] if len(word) > 6 else word
    if word.endswith("ing"):
        base = word[:-3]
        if len(base) > 2:
            return base
    if word.endswith("tion"):
        return word[:-4] if len(word) > 6 else word
    if word.endswith("sion"):
        return word[:-4] if len(word) > 6 else word
    if word.endswith("ally"):
        return word[:-4] if len(word) > 6 else word
    if word.endswith("ies"):
        return word[:-3] + "y" if len(word) > 4 else word
    if word.endswith("ly"):
        return word[:-2] if len(word) > 4 else word
    if word.endswith("ed"):
        base = word[:-2]
        if len(base) > 2:
            return base
    if word.endswith("er"):
        base = word[:-2]
        if len(base) > 2:
            return base
    if word.endswith("es"):
        return word[:-2] if len(word) > 4 else word
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1] if len(word) > 3 else word
    return word


def load_labeled_corpus() -> tuple[pd.DataFrame, list[list[str]]]:
    """Load the labeled dataset and create tokenized text for retrieval."""
    df = pd.read_csv(LABELED_DATA_PATH)

    df["combined_text"] = (
        df["title"].fillna("") + " " + df["body"].fillna("")
    )

    tokenized_corpus = df["combined_text"].apply(improved_tokenize).tolist()
    return df, tokenized_corpus


def build_bm25_index(tokenized_corpus: list[list[str]]) -> BM25Okapi:
    """Build the BM25 index from the tokenized corpus."""
    return BM25Okapi(tokenized_corpus)


class TfidfRetriever:
    """TF-IDF based retriever using cosine similarity."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            tokenizer=improved_tokenize,
            preprocessor=lambda x: x,
            token_pattern=None,
            max_features=10000,
            sublinear_tf=True,
        )
        self.tfidf_matrix = None

    def fit(self, corpus_texts: pd.Series):
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus_texts)

    def score(self, query: str) -> np.ndarray:
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        return scores


RETRIEVE_COLUMNS = [
    "question_id",
    "title",
    "fix_pattern",
    "tags",
    "score",
    "quality_score",
    "has_accepted_answer",
    "answer_count",
    "bm25_score",
]


def retrieve(
    query: str,
    bm25: BM25Okapi,
    df: pd.DataFrame,
    top_k: int = TOP_K,
    tfidf: TfidfRetriever = None,
) -> pd.DataFrame:
    """Retrieve top-k posts using BM25, optionally fused with TF-IDF via RRF."""
    tokenized_query = improved_tokenize(query)
    bm25_scores = bm25.get_scores(tokenized_query)

    results = df.copy()
    results["bm25_score"] = bm25_scores

    if tfidf is not None:
        tfidf_scores = tfidf.score(query)
        results["tfidf_score"] = tfidf_scores

        # Reciprocal rank fusion
        bm25_ranks = bm25_scores.argsort()[::-1].argsort() + 1
        tfidf_ranks = tfidf_scores.argsort()[::-1].argsort() + 1
        results["rrf_score"] = 1.0 / (RRF_K + bm25_ranks) + 1.0 / (RRF_K + tfidf_ranks)
        sort_col = "rrf_score"
    else:
        sort_col = "bm25_score"

    results = results.sort_values(sort_col, ascending=False).head(top_k)

    available = [c for c in RETRIEVE_COLUMNS if c in results.columns]
    if tfidf is not None:
        available += ["tfidf_score", "rrf_score"]
    return results[available]


def aggregate_fix_patterns(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate retrieved posts into fix-pattern candidates with rich features."""
    agg_dict = {
        "fix_pattern": "size",
        "bm25_score": ["mean", "max", "min", "std", "sum"],
    }

    # Add optional columns if present
    if "score" in results.columns:
        agg_dict["score"] = "mean"
    if "quality_score" in results.columns:
        agg_dict["quality_score"] = "mean"
    if "has_accepted_answer" in results.columns:
        agg_dict["has_accepted_answer"] = "mean"

    grouped = results.groupby("fix_pattern").agg(agg_dict)
    grouped.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else col
        for col in grouped.columns
    ]

    # Rename columns for clarity
    rename_map = {
        "fix_pattern_size": "count",
        "bm25_score_mean": "avg_bm25_score",
        "bm25_score_max": "max_bm25_score",
        "bm25_score_min": "min_bm25_score",
        "bm25_score_std": "std_bm25_score",
        "bm25_score_sum": "sum_bm25_score",
        "score_mean": "avg_post_score",
        "quality_score_mean": "avg_quality_score",
        "has_accepted_answer_mean": "accepted_answer_ratio",
    }
    grouped = grouped.rename(columns=rename_map)
    grouped = grouped.fillna(0)
    grouped = grouped.reset_index()

    grouped = grouped.sort_values(
        ["count", "avg_bm25_score"], ascending=[False, False]
    )
    return grouped


def build_candidate_table(
    query: str,
    aggregated: pd.DataFrame,
    corpus_pattern_counts: dict = None,
    corpus_size: int = None,
    top_k: int = TOP_K,
) -> pd.DataFrame:
    """Build feature-rich candidate table for ranking."""
    candidate_df = aggregated.copy()
    candidate_df["query"] = query

    # Count ratio
    candidate_df["count_ratio"] = candidate_df["count"] / top_k

    # Pattern prior (corpus frequency)
    if corpus_pattern_counts is not None and corpus_size is not None:
        candidate_df["pattern_prior"] = candidate_df["fix_pattern"].map(
            lambda p: corpus_pattern_counts.get(p, 0) / corpus_size
        )
    else:
        candidate_df["pattern_prior"] = 0.0

    # Score gap: difference between this pattern's max and the overall second-best max
    sorted_maxes = candidate_df["max_bm25_score"].sort_values(ascending=False).values
    second_best = sorted_maxes[1] if len(sorted_maxes) > 1 else 0.0
    candidate_df["score_gap"] = candidate_df["max_bm25_score"] - second_best

    # Query-level features
    query_tokens = improved_tokenize(query)
    candidate_df["query_length"] = len(query_tokens)
    candidate_df["query_has_exception"] = int(
        any(t in query.lower() for t in [
            "error", "exception", "traceback", "attributeerror", "typeerror",
            "importerror", "keyerror", "valueerror", "modulenotfounderror",
            "indexerror", "runtimeerror", "permissionerror", "filenotfounderror",
        ])
    )
    candidate_df["max_bm25_overall"] = candidate_df["max_bm25_score"].max()

    return candidate_df


def get_corpus_pattern_counts(df: pd.DataFrame) -> dict:
    """Get pattern frequency counts from the corpus."""
    return df["fix_pattern"].value_counts().to_dict()


def demo_queries():
    """Run sample retrieval queries with hybrid retrieval."""
    df, tokenized_corpus = load_labeled_corpus()
    bm25 = build_bm25_index(tokenized_corpus)

    tfidf = TfidfRetriever()
    tfidf.fit(df["combined_text"])

    corpus_counts = get_corpus_pattern_counts(df)

    sample_queries = [
        "ModuleNotFoundError: No module named torch",
        "AttributeError: 'NoneType' object has no attribute 'get'",
        "KeyError: user_id",
        "ValueError: math domain error",
        "PermissionError: access denied",
    ]

    for query in sample_queries:
        print("\n" + "=" * 80)
        print(f"QUERY: {query}")
        print("=" * 80)

        results = retrieve(query, bm25, df, top_k=TOP_K, tfidf=tfidf)
        print(f"\nTop {TOP_K} retrieved posts:\n")
        print(results[["question_id", "title", "fix_pattern", "bm25_score"]].to_string(index=False))

        aggregated = aggregate_fix_patterns(results)
        print("\nAggregated fix-pattern candidates:\n")
        print(aggregated.to_string(index=False))

        candidate_table = build_candidate_table(
            query, aggregated, corpus_counts, len(df)
        )
        print("\nCandidate ranking table:\n")
        print(candidate_table.to_string(index=False))


if __name__ == "__main__":
    demo_queries()
