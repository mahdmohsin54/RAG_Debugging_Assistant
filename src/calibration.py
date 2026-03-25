import numpy as np
import pandas as pd
import pickle
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from config import CALIBRATION_MODEL_PATH, ABSTENTION_THRESHOLD


class TemperatureScaling:
    """Post-hoc calibration using a single learned temperature parameter.

    Softmax(z / T) -> calibrated probabilities.
    Preserves ranking order but adjusts the spread of probabilities.
    """

    def __init__(self):
        self.temperature = 1.0

    def _nll_loss(self, T, logits, labels):
        """Negative log-likelihood loss for temperature scaling."""
        T = T[0]
        scaled = logits / T
        # Numerically stable softmax for binary case
        log_probs = scaled - np.log(np.exp(scaled) + np.exp(0))
        log_probs_neg = -np.log(np.exp(scaled) + np.exp(0))
        loss = -np.mean(labels * log_probs + (1 - labels) * log_probs_neg)
        return loss

    def fit(self, logits: np.ndarray, labels: np.ndarray):
        """Learn optimal temperature T on a validation set."""
        result = minimize(
            self._nll_loss,
            x0=[1.0],
            args=(logits, labels),
            method="Nelder-Mead",
            bounds=[(0.01, 10.0)],
        )
        self.temperature = result.x[0]

    def calibrate(self, scores: np.ndarray) -> np.ndarray:
        """Apply temperature scaling to raw scores."""
        scaled = scores / self.temperature
        calibrated = 1.0 / (1.0 + np.exp(-scaled))
        return calibrated


class PlattScaling:
    """Platt scaling: logistic regression on model outputs.

    Learns parameters A and B: P(y|f) = sigmoid(A*f + B).
    Maps raw scores to well-calibrated probabilities.
    More expressive than temperature scaling (shift + scale).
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
            logits = np.log(scores / (1 - scores + 1e-10))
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

        if self.method == "temperature":
            logits = np.log(scores / (1 - scores + 1e-10))
            calibrated = self.calibrator.calibrate(logits)
        else:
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
            pickle.dump(
                {
                    "method": self.method,
                    "threshold": self.threshold,
                    "calibrator": self.calibrator,
                },
                f,
            )

    def load(self, path=CALIBRATION_MODEL_PATH):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.method = data["method"]
        self.threshold = data["threshold"]
        self.calibrator = data["calibrator"]


def train_calibrator(
    ranker, candidate_tables: list[pd.DataFrame], true_labels: list[str],
    method: str = "platt", threshold: float = ABSTENTION_THRESHOLD,
) -> CalibratedAbstainer:
    """Train a calibrator from ranked candidate tables."""
    from ranking import extract_features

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

    calibrator = CalibratedAbstainer(method=method, threshold=threshold)
    calibrator.fit(all_scores, all_labels)
    calibrator.save()
    return calibrator


if __name__ == "__main__":
    from retrieval import load_labeled_corpus, build_bm25_index
    from retrieval import retrieve, aggregate_fix_patterns, build_candidate_table
    from ranking import PointwiseRanker, generate_synthetic_training_data

    print("Loading corpus and building index...")
    df, tokenized_corpus = load_labeled_corpus()
    bm25 = build_bm25_index(tokenized_corpus)

    print("Generating training data...")
    candidate_tables, true_labels = generate_synthetic_training_data(df, bm25)

    print("Loading ranker...")
    ranker = PointwiseRanker()
    ranker.load()

    print("Training Platt scaling calibrator...")
    calibrator = train_calibrator(ranker, candidate_tables, true_labels)
    print(f"Calibrator saved to {CALIBRATION_MODEL_PATH}")

    # Demo
    query = "ModuleNotFoundError: No module named torch"
    results = retrieve(query, bm25, df)
    aggregated = aggregate_fix_patterns(results)
    candidate_table = build_candidate_table(query, aggregated)

    ranked = ranker.rank_candidates(candidate_table)
    calibrated, should_abstain = calibrator.calibrate_and_decide(ranked)

    print(f"\nQuery: '{query}'")
    print(f"Abstain: {should_abstain}")
    print("\nCalibrated ranked candidates:")
    print(calibrated.to_string(index=False))
