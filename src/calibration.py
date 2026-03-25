import numpy as np
import pandas as pd
import pickle
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

from config import CALIBRATION_MODEL_PATH, ABSTENTION_THRESHOLD


class TemperatureScaling:
    """Post-hoc calibration using a single learned temperature parameter.

    Softmax(z / T) -> calibrated probabilities.
    Preserves ranking order but adjusts the spread of probabilities.
    """

    def __init__(self):
        self.temperature = 1.0

    def fit(self, logits: np.ndarray, labels: np.ndarray):
        """Learn optimal temperature T on a validation set via NLL minimization."""
        def nll(T):
            scaled = logits / T
            # Numerically stable sigmoid
            p = np.where(
                scaled >= 0,
                1.0 / (1.0 + np.exp(-scaled)),
                np.exp(scaled) / (1.0 + np.exp(scaled)),
            )
            p = np.clip(p, 1e-10, 1 - 1e-10)
            return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))

        result = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
        self.temperature = result.x

    def calibrate(self, scores: np.ndarray) -> np.ndarray:
        """Apply temperature scaling to raw scores."""
        logits = np.log(np.clip(scores, 1e-10, 1 - 1e-10) / (1 - np.clip(scores, 1e-10, 1 - 1e-10)))
        scaled = logits / self.temperature
        return np.where(
            scaled >= 0,
            1.0 / (1.0 + np.exp(-scaled)),
            np.exp(scaled) / (1.0 + np.exp(scaled)),
        )


class PlattScaling:
    """Platt scaling: logistic regression on model outputs.

    Learns parameters A and B: P(y|f) = sigmoid(A*f + B).
    Maps raw scores to well-calibrated probabilities.
    """

    def __init__(self):
        self.model = LogisticRegression(max_iter=1000, random_state=42)

    def fit(self, scores: np.ndarray, labels: np.ndarray):
        """Fit Platt scaling on validation scores and labels."""
        self.model.fit(scores.reshape(-1, 1), labels)

    def calibrate(self, scores: np.ndarray) -> np.ndarray:
        """Apply Platt scaling to map raw scores to calibrated probabilities."""
        return self.model.predict_proba(scores.reshape(-1, 1))[:, 1]


class CalibratedAbstainer:
    """Combines calibration with abstention.

    If the max calibrated probability falls below threshold tau,
    the system abstains rather than returning a low-confidence fix pattern.
    """

    def __init__(self, method: str = "platt", threshold: float = ABSTENTION_THRESHOLD):
        self.threshold = threshold
        self.method = method
        if method == "temperature":
            self.calibrator = TemperatureScaling()
        else:
            self.calibrator = PlattScaling()

    def fit(self, scores: np.ndarray, labels: np.ndarray):
        """Fit the calibrator on validation data."""
        if self.method == "temperature":
            logits = np.log(np.clip(scores, 1e-10, 1 - 1e-10) / (1 - np.clip(scores, 1e-10, 1 - 1e-10)))
            self.calibrator.fit(logits, labels)
        else:
            self.calibrator.fit(scores, labels)

    def calibrate_and_decide(
        self, ranked_candidates: pd.DataFrame
    ) -> tuple[pd.DataFrame, bool]:
        """Calibrate scores and decide whether to abstain.

        Returns:
            - DataFrame with calibrated probabilities
            - bool: True if the system should abstain
        """
        scores = ranked_candidates["relevance_score"].values
        calibrated = self.calibrator.calibrate(scores)

        result = ranked_candidates.copy()
        result["calibrated_confidence"] = calibrated
        result = result.sort_values("calibrated_confidence", ascending=False).reset_index(
            drop=True
        )
        result["rank"] = range(1, len(result) + 1)

        max_confidence = result["calibrated_confidence"].max()
        should_abstain = max_confidence < self.threshold

        return result, should_abstain

    def save(self, path=CALIBRATION_MODEL_PATH):
        with open(path, "wb") as f:
            pickle.dump({
                "method": self.method,
                "threshold": self.threshold,
                "calibrator": self.calibrator,
            }, f)

    def load(self, path=CALIBRATION_MODEL_PATH):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.method = data["method"]
        self.threshold = data["threshold"]
        self.calibrator = data["calibrator"]


def select_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    target_accuracy: float = 0.80,
) -> float:
    """Select abstention threshold that achieves target accuracy with max coverage.

    Sweeps thresholds and picks the one achieving target accuracy on val set
    with the highest coverage (lowest abstention rate).
    """
    best_threshold = 0.5
    best_coverage = 0.0

    for threshold in np.arange(0.05, 0.95, 0.01):
        mask = scores >= threshold
        if mask.sum() == 0:
            continue
        acc = labels[mask].mean()
        coverage = mask.mean()
        if acc >= target_accuracy and coverage > best_coverage:
            best_threshold = threshold
            best_coverage = coverage

    # If no threshold achieves target accuracy, use the one with best accuracy
    if best_coverage == 0:
        best_acc = 0
        for threshold in np.arange(0.05, 0.95, 0.01):
            mask = scores >= threshold
            if mask.sum() == 0:
                continue
            acc = labels[mask].mean()
            if acc > best_acc:
                best_acc = acc
                best_threshold = threshold

    return best_threshold


def train_calibrator(
    ranker,
    candidate_tables: list[pd.DataFrame],
    true_labels: list[str],
    method: str = "platt",
    threshold: float = None,
) -> CalibratedAbstainer:
    """Train a calibrator from ranked candidate tables (should use val data)."""
    all_scores = []
    all_labels = []

    for candidate_table, true_pattern in zip(candidate_tables, true_labels):
        ranked = ranker.rank_candidates(candidate_table)
        scores = ranked["relevance_score"].values
        labels = (ranked["fix_pattern"] == true_pattern).astype(int).values
        all_scores.append(scores)
        all_labels.append(labels)

    all_scores = np.concatenate(all_scores)
    all_labels = np.concatenate(all_labels)

    # Determine threshold adaptively if not specified
    if threshold is None:
        threshold = select_threshold(all_scores, all_labels, target_accuracy=0.70)
        print(f"  Adaptive threshold selected: {threshold:.2f}")

    calibrator = CalibratedAbstainer(method=method, threshold=threshold)
    calibrator.fit(all_scores, all_labels)
    calibrator.save()
    return calibrator


if __name__ == "__main__":
    from retrieval import load_labeled_corpus, build_bm25_index, TfidfRetriever
    from retrieval import retrieve, aggregate_fix_patterns, build_candidate_table
    from retrieval import get_corpus_pattern_counts
    from ranking import PointwiseRanker, generate_training_data, split_corpus

    print("Loading corpus and building index...")
    df, tokenized_corpus = load_labeled_corpus()
    bm25 = build_bm25_index(tokenized_corpus)
    tfidf = TfidfRetriever()
    tfidf.fit(df["combined_text"])

    _, val_df, _ = split_corpus(df)

    print("Generating validation data...")
    val_tables, val_labels = generate_training_data(val_df, df, bm25, tfidf=tfidf)

    print("Loading ranker...")
    ranker = PointwiseRanker()
    ranker.load()

    print("Training calibrator on validation data...")
    calibrator = train_calibrator(ranker, val_tables, val_labels)

    # Demo
    query = "ModuleNotFoundError: No module named torch"
    results = retrieve(query, bm25, df, tfidf=tfidf)
    aggregated = aggregate_fix_patterns(results)
    corpus_counts = get_corpus_pattern_counts(df)
    candidate_table = build_candidate_table(query, aggregated, corpus_counts, len(df))
    ranked = ranker.rank_candidates(candidate_table)
    calibrated, should_abstain = calibrator.calibrate_and_decide(ranked)

    print(f"\nQuery: '{query}'")
    print(f"Abstain: {should_abstain}")
    print("\nCalibrated ranked candidates:")
    print(calibrated[["rank", "fix_pattern", "relevance_score", "calibrated_confidence"]].to_string(index=False))
