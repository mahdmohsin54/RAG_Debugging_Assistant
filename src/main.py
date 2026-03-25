"""End-to-End Reliable Debugging Pipeline.

Pipeline stages:
  1. Load raw Stack Overflow data
  2. Preprocess: filter to Python debugging posts
  3. Label: assign heuristic fix-pattern labels
  4. Retrieve: BM25 retrieval over labeled corpus
  5. Rank: pointwise learning-to-rank over candidates
  6. Calibrate: confidence calibration + abstention
"""

import pandas as pd

from config import TOP_K, ABSTENTION_THRESHOLD
from load_data import load_raw_data
from preprocess import preprocess_data
from label_patterns import label_patterns
from retrieval import (
    load_labeled_corpus,
    build_bm25_index,
    retrieve,
    aggregate_fix_patterns,
    build_candidate_table,
)
from ranking import (
    PointwiseRanker,
    generate_synthetic_training_data,
    train_ranker_from_corpus,
)
from calibration import CalibratedAbstainer, train_calibrator


def run_pipeline():
    """Run the full data pipeline: preprocess -> label -> train ranker -> train calibrator."""
    print("=" * 60)
    print("STEP 1: Preprocessing")
    print("=" * 60)
    preprocess_data()

    print("\n" + "=" * 60)
    print("STEP 2: Fix-Pattern Labeling")
    print("=" * 60)
    label_patterns()

    print("\n" + "=" * 60)
    print("STEP 3: Building BM25 Index")
    print("=" * 60)
    df, tokenized_corpus = load_labeled_corpus()
    bm25 = build_bm25_index(tokenized_corpus)
    print(f"Indexed {len(df)} documents")

    print("\n" + "=" * 60)
    print("STEP 4: Generating Training Data")
    print("=" * 60)
    candidate_tables, true_labels = generate_synthetic_training_data(df, bm25, top_k=TOP_K)
    print(f"Generated {len(candidate_tables)} training examples")

    print("\n" + "=" * 60)
    print("STEP 5: Training Pointwise Ranker")
    print("=" * 60)
    ranker = train_ranker_from_corpus(candidate_tables, true_labels)
    print("Ranker trained and saved")

    print("\n" + "=" * 60)
    print("STEP 6: Training Calibrator")
    print("=" * 60)
    calibrator = train_calibrator(ranker, candidate_tables, true_labels)
    print("Calibrator trained and saved")

    return df, bm25, ranker, calibrator


def query_pipeline(
    query: str,
    df: pd.DataFrame,
    bm25,
    ranker: PointwiseRanker,
    calibrator: CalibratedAbstainer,
    top_k: int = TOP_K,
) -> tuple[pd.DataFrame, bool]:
    """Run the inference pipeline for a single error query.

    Returns ranked fix patterns with calibrated confidence and abstention decision.
    """
    # Retrieve
    results = retrieve(query, bm25, df, top_k=top_k)

    # Aggregate into candidates
    aggregated = aggregate_fix_patterns(results)
    candidate_table = build_candidate_table(query, aggregated)

    # Rank
    ranked = ranker.rank_candidates(candidate_table)

    # Calibrate + abstention
    calibrated, should_abstain = calibrator.calibrate_and_decide(ranked)

    return calibrated, should_abstain


def demo():
    """Run the full pipeline and demonstrate inference on sample queries."""
    df, bm25, ranker, calibrator = run_pipeline()

    sample_queries = [
        "ModuleNotFoundError: No module named torch",
        "AttributeError: 'NoneType' object has no attribute 'get'",
        "KeyError: user_id",
        "ValueError: math domain error",
        "PermissionError: access denied",
    ]

    print("\n" + "=" * 60)
    print("END-TO-END INFERENCE DEMO")
    print("=" * 60)

    for query in sample_queries:
        print("\n" + "-" * 60)
        print(f"QUERY: {query}")
        print("-" * 60)

        calibrated, should_abstain = query_pipeline(
            query, df, bm25, ranker, calibrator
        )

        if should_abstain:
            print(f">> ABSTAIN (max confidence below {ABSTENTION_THRESHOLD})")
        else:
            top = calibrated.iloc[0]
            print(
                f">> Top fix pattern: {top['fix_pattern']} "
                f"(confidence: {top['calibrated_confidence']:.3f})"
            )

        print("\nAll candidates:")
        display_cols = [
            "rank", "fix_pattern", "count",
            "avg_bm25_score", "relevance_score", "calibrated_confidence",
        ]
        available = [c for c in display_cols if c in calibrated.columns]
        print(calibrated[available].to_string(index=False))


if __name__ == "__main__":
    demo()
