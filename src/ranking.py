import numpy as np
import pandas as pd
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import RANKING_MODEL_PATH, FIX_PATTERNS


def extract_features(candidate_table: pd.DataFrame) -> np.ndarray:
    """Extract features from aggregated fix-pattern candidates for ranking.

    Features per candidate pattern:
      - count: number of retrieved posts with this pattern
      - avg_bm25_score: mean BM25 score across retrieved posts
      - max_bm25_score: max BM25 score across retrieved posts
    """
    feature_cols = ["count", "avg_bm25_score", "max_bm25_score"]
    return candidate_table[feature_cols].values


def build_training_data(
    all_candidate_tables: list[pd.DataFrame],
    all_labels: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Build training data from multiple queries.

    Each query produces a candidate table with one row per fix pattern.
    The label indicates which fix pattern is the correct one for that query.
    Positive label = 1 for the correct pattern, 0 for all others.
    """
    X_list = []
    y_list = []

    for candidate_table, true_pattern in zip(all_candidate_tables, all_labels):
        features = extract_features(candidate_table)
        labels = (candidate_table["fix_pattern"] == true_pattern).astype(int).values
        X_list.append(features)
        y_list.append(labels)

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    return X, y


class PointwiseRanker:
    """Pointwise learning-to-rank model over fix-pattern candidate features."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(max_iter=1000, random_state=42)
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Train the pointwise ranking model."""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_fitted = True

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """Return relevance scores (probability of being the correct pattern)."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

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

    def save(self, path=RANKING_MODEL_PATH):
        with open(path, "wb") as f:
            pickle.dump({"scaler": self.scaler, "model": self.model}, f)

    def load(self, path=RANKING_MODEL_PATH):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.scaler = data["scaler"]
        self.model = data["model"]
        self.is_fitted = True


def train_ranker_from_corpus(
    candidate_tables: list[pd.DataFrame], true_labels: list[str]
) -> PointwiseRanker:
    """Train a pointwise ranker from a list of candidate tables and their true labels."""
    X, y = build_training_data(candidate_tables, true_labels)
    ranker = PointwiseRanker()
    ranker.fit(X, y)
    ranker.save()
    return ranker


def generate_synthetic_training_data(
    df: pd.DataFrame, bm25, top_k: int = 5
) -> tuple[list[pd.DataFrame], list[str]]:
    """Generate training data by using labeled posts as pseudo-queries.

    For each labeled post (where fix_pattern != 'other'), use its title as a
    query, retrieve candidates, and use the post's own label as ground truth.
    """
    from retrieval import simple_tokenize, retrieve, aggregate_fix_patterns, build_candidate_table

    candidate_tables = []
    true_labels = []

    labeled = df[df["fix_pattern"] != "other"]
    sample_size = min(500, len(labeled))
    sample = labeled.sample(n=sample_size, random_state=42)

    for _, row in sample.iterrows():
        query = str(row["title"])
        results = retrieve(query, bm25, df, top_k=top_k)
        aggregated = aggregate_fix_patterns(results)
        candidate_table = build_candidate_table(query, aggregated)

        if len(candidate_table) > 0:
            candidate_tables.append(candidate_table)
            true_labels.append(row["fix_pattern"])

    return candidate_tables, true_labels


if __name__ == "__main__":
    from retrieval import load_labeled_corpus, build_bm25_index

    print("Loading corpus and building BM25 index...")
    df, tokenized_corpus = load_labeled_corpus()
    bm25 = build_bm25_index(tokenized_corpus)

    print("Generating synthetic training data...")
    candidate_tables, true_labels = generate_synthetic_training_data(df, bm25)
    print(f"Generated {len(candidate_tables)} training examples")

    print("Training pointwise ranker...")
    ranker = train_ranker_from_corpus(candidate_tables, true_labels)
    print(f"Model saved to {RANKING_MODEL_PATH}")

    # Demo: rank candidates for a sample query
    from retrieval import retrieve, aggregate_fix_patterns, build_candidate_table

    query = "ModuleNotFoundError: No module named torch"
    results = retrieve(query, bm25, df)
    aggregated = aggregate_fix_patterns(results)
    candidate_table = build_candidate_table(query, aggregated)

    ranked = ranker.rank_candidates(candidate_table)
    print(f"\nRanked candidates for: '{query}'")
    print(ranked.to_string(index=False))
