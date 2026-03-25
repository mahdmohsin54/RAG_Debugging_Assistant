import numpy as np
import pandas as pd
import pickle
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

from config import (
    RANKING_MODEL_PATH,
    FIX_PATTERNS,
    TOP_K,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    RANDOM_SEED,
)

FEATURE_COLUMNS = [
    "count",
    "count_ratio",
    "avg_bm25_score",
    "max_bm25_score",
    "min_bm25_score",
    "std_bm25_score",
    "sum_bm25_score",
    "score_gap",
    "pattern_prior",
    "query_length",
    "query_has_exception",
    "max_bm25_overall",
]

OPTIONAL_FEATURES = [
    "avg_post_score",
    "avg_quality_score",
    "accepted_answer_ratio",
]


def extract_features(candidate_table: pd.DataFrame) -> np.ndarray:
    """Extract features from aggregated fix-pattern candidates for ranking."""
    all_cols = FEATURE_COLUMNS + OPTIONAL_FEATURES
    available = [c for c in all_cols if c in candidate_table.columns]
    features = candidate_table[available].fillna(0).values
    return features


def get_feature_names(candidate_table: pd.DataFrame) -> list[str]:
    """Get the feature column names available in the candidate table."""
    all_cols = FEATURE_COLUMNS + OPTIONAL_FEATURES
    return [c for c in all_cols if c in candidate_table.columns]


def split_corpus(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split labeled corpus into train/val/test sets, stratified by fix_pattern."""
    # For stratification, group rare patterns into 'other' for split purposes
    strat_col = df["fix_pattern"].copy()
    counts = strat_col.value_counts()
    rare = counts[counts < 5].index
    strat_col[strat_col.isin(rare)] = "other"

    train_df, temp_df = train_test_split(
        df, test_size=(VAL_RATIO + TEST_RATIO),
        stratify=strat_col, random_state=RANDOM_SEED,
    )

    strat_temp = temp_df["fix_pattern"].copy()
    counts_temp = strat_temp.value_counts()
    rare_temp = counts_temp[counts_temp < 2].index
    strat_temp[strat_temp.isin(rare_temp)] = "other"

    relative_test = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df, test_size=relative_test,
        stratify=strat_temp, random_state=RANDOM_SEED,
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def generate_training_data(
    query_df: pd.DataFrame,
    corpus_df: pd.DataFrame,
    bm25,
    tfidf=None,
    top_k: int = TOP_K,
    max_samples: int = None,
) -> tuple[list[pd.DataFrame], list[str]]:
    """Generate training data using labeled posts as pseudo-queries.

    Uses query_df posts as queries and retrieves from corpus_df.
    """
    from retrieval import retrieve, aggregate_fix_patterns, build_candidate_table
    from retrieval import get_corpus_pattern_counts

    corpus_counts = get_corpus_pattern_counts(corpus_df)
    corpus_size = len(corpus_df)

    candidate_tables = []
    true_labels = []

    labeled = query_df[query_df["fix_pattern"] != "other"]
    if max_samples and len(labeled) > max_samples:
        labeled = labeled.sample(n=max_samples, random_state=RANDOM_SEED)

    for _, row in labeled.iterrows():
        query = str(row["title"])
        results = retrieve(query, bm25, corpus_df, top_k=top_k, tfidf=tfidf)
        aggregated = aggregate_fix_patterns(results)
        candidate_table = build_candidate_table(
            query, aggregated, corpus_counts, corpus_size, top_k,
        )

        if len(candidate_table) > 1:
            candidate_tables.append(candidate_table)
            true_labels.append(row["fix_pattern"])

    return candidate_tables, true_labels


def build_Xy(
    candidate_tables: list[pd.DataFrame], true_labels: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Build feature matrix X and label vector y from candidate tables."""
    X_list = []
    y_list = []

    for candidate_table, true_pattern in zip(candidate_tables, true_labels):
        features = extract_features(candidate_table)
        labels = (candidate_table["fix_pattern"] == true_pattern).astype(int).values
        X_list.append(features)
        y_list.append(labels)

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    return X, y


class PointwiseRanker:
    """Pointwise learning-to-rank model using Gradient Boosted Trees."""

    def __init__(self):
        self.model = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            min_samples_leaf=10,
            subsample=0.8,
            random_state=RANDOM_SEED,
        )
        self.is_fitted = False
        self.feature_names = None

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str] = None):
        """Train the pointwise ranking model."""
        self.model.fit(X, y)
        self.is_fitted = True
        self.feature_names = feature_names

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """Return relevance scores (probability of being the correct pattern)."""
        return self.model.predict_proba(X)[:, 1]

    def rank_candidates(self, candidate_table: pd.DataFrame) -> pd.DataFrame:
        """Score and sort fix-pattern candidates by predicted relevance."""
        features = extract_features(candidate_table)
        scores = self.predict_scores(features)

        ranked = candidate_table.copy()
        ranked["relevance_score"] = scores
        ranked = ranked.sort_values("relevance_score", ascending=False).reset_index(
            drop=True
        )
        ranked["rank"] = range(1, len(ranked) + 1)
        return ranked

    def feature_importances(self) -> pd.DataFrame:
        """Return feature importances from the gradient boosted model."""
        if not self.is_fitted or self.feature_names is None:
            return pd.DataFrame()
        return pd.DataFrame({
            "feature": self.feature_names,
            "importance": self.model.feature_importances_,
        }).sort_values("importance", ascending=False)

    def save(self, path=RANKING_MODEL_PATH):
        with open(path, "wb") as f:
            pickle.dump({
                "model": self.model,
                "feature_names": self.feature_names,
            }, f)

    def load(self, path=RANKING_MODEL_PATH):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.feature_names = data.get("feature_names")
        self.is_fitted = True


def train_ranker(
    candidate_tables: list[pd.DataFrame], true_labels: list[str]
) -> PointwiseRanker:
    """Train a pointwise ranker from candidate tables and their true labels."""
    X, y = build_Xy(candidate_tables, true_labels)

    feature_names = get_feature_names(candidate_tables[0]) if candidate_tables else []
    ranker = PointwiseRanker()
    ranker.fit(X, y, feature_names=feature_names)
    ranker.save()

    print(f"  Trained on {len(X)} samples ({y.sum():.0f} positive, {len(y) - y.sum():.0f} negative)")
    print(f"\n  Feature importances:")
    print(ranker.feature_importances().to_string(index=False))

    return ranker


if __name__ == "__main__":
    from retrieval import load_labeled_corpus, build_bm25_index, TfidfRetriever
    from retrieval import retrieve, aggregate_fix_patterns, build_candidate_table

    print("Loading corpus and building indexes...")
    df, tokenized_corpus = load_labeled_corpus()
    bm25 = build_bm25_index(tokenized_corpus)

    tfidf = TfidfRetriever()
    tfidf.fit(df["combined_text"])

    print("Splitting corpus...")
    train_df, val_df, test_df = split_corpus(df)
    print(f"  Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    print("Generating training data...")
    candidate_tables, true_labels = generate_training_data(
        train_df, df, bm25, tfidf=tfidf
    )
    print(f"  Generated {len(candidate_tables)} training examples")

    print("Training pointwise ranker...")
    ranker = train_ranker(candidate_tables, true_labels)

    # Demo
    query = "ModuleNotFoundError: No module named torch"
    results = retrieve(query, bm25, df, tfidf=tfidf)
    from retrieval import get_corpus_pattern_counts
    aggregated = aggregate_fix_patterns(results)
    candidate_table = build_candidate_table(
        query, aggregated, get_corpus_pattern_counts(df), len(df)
    )
    ranked = ranker.rank_candidates(candidate_table)
    print(f"\nRanked candidates for: '{query}'")
    print(ranked[["rank", "fix_pattern", "count", "relevance_score"]].to_string(index=False))
