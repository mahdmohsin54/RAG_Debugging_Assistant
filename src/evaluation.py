"""Comprehensive evaluation module for the debugging assistant pipeline.

Computes retrieval, ranking, calibration, and abstention metrics.
"""

import numpy as np
import pandas as pd

from config import TOP_K, ABSTENTION_THRESHOLD


# ── Retrieval Metrics ─────────────────────────────────────────────────────────

def hit_rate_at_k(retrieved_patterns_list: list[list[str]], true_labels: list[str]) -> float:
    """Fraction of queries where the correct pattern appears in the retrieved set."""
    hits = 0
    for patterns, true in zip(retrieved_patterns_list, true_labels):
        if true in patterns:
            hits += 1
    return hits / len(true_labels) if true_labels else 0.0


def mrr(ranked_patterns_list: list[list[str]], true_labels: list[str]) -> float:
    """Mean Reciprocal Rank: average of 1/rank of the first correct result."""
    rr_sum = 0.0
    for patterns, true in zip(ranked_patterns_list, true_labels):
        for i, p in enumerate(patterns):
            if p == true:
                rr_sum += 1.0 / (i + 1)
                break
    return rr_sum / len(true_labels) if true_labels else 0.0


# ── Ranking Metrics ───────────────────────────────────────────────────────────

def precision_at_k(ranked_patterns_list: list[list[str]], true_labels: list[str], k: int) -> float:
    """Fraction of queries where the top-k ranked patterns include the correct one."""
    hits = 0
    for patterns, true in zip(ranked_patterns_list, true_labels):
        if true in patterns[:k]:
            hits += 1
    return hits / len(true_labels) if true_labels else 0.0


def ndcg_at_k(ranked_patterns_list: list[list[str]], true_labels: list[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k (binary relevance)."""
    ndcg_sum = 0.0
    for patterns, true in zip(ranked_patterns_list, true_labels):
        dcg = 0.0
        for i, p in enumerate(patterns[:k]):
            if p == true:
                dcg += 1.0 / np.log2(i + 2)
        idcg = 1.0  # Best case: correct at rank 1 = 1/log2(2) = 1.0
        ndcg_sum += dcg / idcg
    return ndcg_sum / len(true_labels) if true_labels else 0.0


# ── Calibration Metrics ───────────────────────────────────────────────────────

def expected_calibration_error(predicted_probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE).

    Bins predictions by predicted probability, computes |accuracy - avg_predicted|
    weighted by bin size.
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (predicted_probs >= bin_edges[i]) & (predicted_probs < bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = labels[mask].mean()
        bin_conf = predicted_probs[mask].mean()
        ece += mask.sum() * abs(bin_acc - bin_conf)
    return ece / len(labels) if len(labels) > 0 else 0.0


def brier_score(predicted_probs: np.ndarray, labels: np.ndarray) -> float:
    """Brier Score: mean squared error between predicted probabilities and labels."""
    return np.mean((predicted_probs - labels) ** 2)


def reliability_diagram_data(predicted_probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Generate data for reliability diagram plotting."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        mask = (predicted_probs >= bin_edges[i]) & (predicted_probs < bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        rows.append({
            "bin_center": (bin_edges[i] + bin_edges[i + 1]) / 2,
            "accuracy": labels[mask].mean(),
            "confidence": predicted_probs[mask].mean(),
            "count": int(mask.sum()),
        })
    return pd.DataFrame(rows)


# ── Abstention Metrics ────────────────────────────────────────────────────────

def abstention_metrics(
    max_confidences: np.ndarray,
    is_correct: np.ndarray,
    threshold: float = ABSTENTION_THRESHOLD,
) -> dict:
    """Compute abstention-related metrics."""
    abstain_mask = max_confidences < threshold
    answer_mask = ~abstain_mask

    abstention_rate = abstain_mask.mean()
    coverage = answer_mask.mean()

    if answer_mask.sum() > 0:
        accuracy_when_answering = is_correct[answer_mask].mean()
    else:
        accuracy_when_answering = 0.0

    if abstain_mask.sum() > 0:
        accuracy_on_abstained = is_correct[abstain_mask].mean()
    else:
        accuracy_on_abstained = 0.0

    overall_accuracy = is_correct.mean()

    return {
        "abstention_rate": abstention_rate,
        "coverage": coverage,
        "accuracy_when_answering": accuracy_when_answering,
        "accuracy_on_abstained": accuracy_on_abstained,
        "overall_accuracy": overall_accuracy,
    }


def coverage_accuracy_curve(
    max_confidences: np.ndarray, is_correct: np.ndarray
) -> pd.DataFrame:
    """Sweep thresholds and compute accuracy vs coverage."""
    rows = []
    for threshold in np.arange(0.0, 1.01, 0.05):
        mask = max_confidences >= threshold
        if mask.sum() == 0:
            continue
        rows.append({
            "threshold": threshold,
            "coverage": mask.mean(),
            "accuracy": is_correct[mask].mean(),
            "n_answered": int(mask.sum()),
        })
    return pd.DataFrame(rows)


# ── Full Pipeline Evaluation ──────────────────────────────────────────────────

def evaluate_pipeline(
    test_df: pd.DataFrame,
    corpus_df: pd.DataFrame,
    bm25,
    ranker,
    calibrator,
    tfidf=None,
    top_k: int = TOP_K,
) -> dict:
    """Run full evaluation on test set and return all metrics."""
    from retrieval import (
        retrieve, aggregate_fix_patterns, build_candidate_table,
        get_corpus_pattern_counts,
    )

    corpus_counts = get_corpus_pattern_counts(corpus_df)
    corpus_size = len(corpus_df)

    labeled_test = test_df[test_df["fix_pattern"] != "other"]

    retrieval_patterns_list = []
    ranked_patterns_list = []
    true_labels = []
    all_cal_scores = []
    all_cal_labels = []
    max_confidences = []
    is_correct = []

    for _, row in labeled_test.iterrows():
        query = str(row["title"])
        true_pattern = row["fix_pattern"]
        true_labels.append(true_pattern)

        # Retrieval
        results = retrieve(query, bm25, corpus_df, top_k=top_k, tfidf=tfidf)
        retrieval_patterns_list.append(results["fix_pattern"].tolist())

        # Aggregation + ranking
        aggregated = aggregate_fix_patterns(results)
        candidate_table = build_candidate_table(
            query, aggregated, corpus_counts, corpus_size, top_k,
        )

        if len(candidate_table) == 0:
            ranked_patterns_list.append([])
            max_confidences.append(0.0)
            is_correct.append(False)
            continue

        ranked = ranker.rank_candidates(candidate_table)
        ranked_patterns = ranked.sort_values("relevance_score", ascending=False)["fix_pattern"].tolist()
        ranked_patterns_list.append(ranked_patterns)

        # Calibration
        calibrated, should_abstain = calibrator.calibrate_and_decide(ranked)
        cal_scores = calibrated["calibrated_confidence"].values
        cal_labels = (calibrated["fix_pattern"] == true_pattern).astype(int).values
        all_cal_scores.append(cal_scores)
        all_cal_labels.append(cal_labels)

        top_pattern = calibrated.iloc[0]["fix_pattern"]
        max_conf = calibrated.iloc[0]["calibrated_confidence"]
        max_confidences.append(max_conf)
        is_correct.append(top_pattern == true_pattern)

    # Compute metrics
    metrics = {}

    # Retrieval
    metrics["retrieval_hit_rate@k"] = hit_rate_at_k(retrieval_patterns_list, true_labels)
    metrics["retrieval_mrr"] = mrr(retrieval_patterns_list, true_labels)

    # Ranking
    metrics["ranking_mrr"] = mrr(ranked_patterns_list, true_labels)
    metrics["ranking_p@1"] = precision_at_k(ranked_patterns_list, true_labels, k=1)
    metrics["ranking_p@3"] = precision_at_k(ranked_patterns_list, true_labels, k=3)
    metrics["ranking_ndcg@3"] = ndcg_at_k(ranked_patterns_list, true_labels, k=3)
    metrics["ranking_ndcg@5"] = ndcg_at_k(ranked_patterns_list, true_labels, k=5)

    # Calibration
    if all_cal_scores:
        all_cal_scores_flat = np.concatenate(all_cal_scores)
        all_cal_labels_flat = np.concatenate(all_cal_labels)
        metrics["calibration_ece"] = expected_calibration_error(all_cal_scores_flat, all_cal_labels_flat)
        metrics["calibration_brier"] = brier_score(all_cal_scores_flat, all_cal_labels_flat)

    # Abstention
    max_confidences_arr = np.array(max_confidences, dtype=float)
    is_correct_arr = np.array(is_correct, dtype=float)
    abs_metrics = abstention_metrics(max_confidences_arr, is_correct_arr, calibrator.threshold)
    metrics.update({f"abstention_{k}": v for k, v in abs_metrics.items()})

    metrics["n_test_queries"] = len(true_labels)

    return metrics


def print_evaluation_report(metrics: dict):
    """Print a formatted evaluation report."""
    print("\n" + "=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)

    print(f"\nTest queries: {metrics.get('n_test_queries', 'N/A')}")

    print("\n── Retrieval ──")
    print(f"  Hit Rate@K:          {metrics.get('retrieval_hit_rate@k', 0):.3f}")
    print(f"  MRR:                 {metrics.get('retrieval_mrr', 0):.3f}")

    print("\n── Ranking ──")
    print(f"  MRR:                 {metrics.get('ranking_mrr', 0):.3f}")
    print(f"  Precision@1:         {metrics.get('ranking_p@1', 0):.3f}")
    print(f"  Precision@3:         {metrics.get('ranking_p@3', 0):.3f}")
    print(f"  NDCG@3:              {metrics.get('ranking_ndcg@3', 0):.3f}")
    print(f"  NDCG@5:              {metrics.get('ranking_ndcg@5', 0):.3f}")

    print("\n── Calibration ──")
    print(f"  ECE:                 {metrics.get('calibration_ece', 0):.4f}")
    print(f"  Brier Score:         {metrics.get('calibration_brier', 0):.4f}")

    print("\n── Abstention ──")
    print(f"  Overall Accuracy:    {metrics.get('abstention_overall_accuracy', 0):.3f}")
    print(f"  Accuracy (answered): {metrics.get('abstention_accuracy_when_answering', 0):.3f}")
    print(f"  Coverage:            {metrics.get('abstention_coverage', 0):.3f}")
    print(f"  Abstention Rate:     {metrics.get('abstention_abstention_rate', 0):.3f}")
    print(f"  Acc. on Abstained:   {metrics.get('abstention_accuracy_on_abstained', 0):.3f}")

    # Coverage-accuracy summary
    print("\n── Coverage–Accuracy Tradeoff ──")
    print(f"  When answering ({metrics.get('abstention_coverage', 0):.0%} coverage), "
          f"accuracy = {metrics.get('abstention_accuracy_when_answering', 0):.1%}")


def print_coverage_curve(
    test_df, corpus_df, bm25, ranker, calibrator, tfidf=None, top_k=TOP_K
):
    """Print the coverage-accuracy curve across thresholds."""
    from retrieval import (
        retrieve, aggregate_fix_patterns, build_candidate_table,
        get_corpus_pattern_counts,
    )

    corpus_counts = get_corpus_pattern_counts(corpus_df)
    corpus_size = len(corpus_df)

    labeled_test = test_df[test_df["fix_pattern"] != "other"]

    max_confidences = []
    is_correct_arr = []

    for _, row in labeled_test.iterrows():
        query = str(row["title"])
        true_pattern = row["fix_pattern"]

        results = retrieve(query, bm25, corpus_df, top_k=top_k, tfidf=tfidf)
        aggregated = aggregate_fix_patterns(results)
        candidate_table = build_candidate_table(
            query, aggregated, corpus_counts, corpus_size, top_k,
        )
        if len(candidate_table) == 0:
            max_confidences.append(0.0)
            is_correct_arr.append(False)
            continue

        ranked = ranker.rank_candidates(candidate_table)
        calibrated, _ = calibrator.calibrate_and_decide(ranked)
        top = calibrated.iloc[0]
        max_confidences.append(top["calibrated_confidence"])
        is_correct_arr.append(top["fix_pattern"] == true_pattern)

    curve = coverage_accuracy_curve(
        np.array(max_confidences), np.array(is_correct_arr, dtype=float)
    )

    print("\n── Coverage–Accuracy Curve ──")
    print(f"{'Threshold':>10} {'Coverage':>10} {'Accuracy':>10} {'N Answered':>12}")
    print("-" * 45)
    for _, row in curve.iterrows():
        print(f"{row['threshold']:>10.2f} {row['coverage']:>10.1%} {row['accuracy']:>10.1%} {int(row['n_answered']):>12}")
