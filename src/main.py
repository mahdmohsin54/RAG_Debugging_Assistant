"""End-to-End Reliable Debugging Pipeline.

Pipeline stages:
  1. Preprocess: filter raw SO data to Python debugging posts
  2. Label: assign heuristic fix-pattern labels
  3. Split: stratified train/val/test split
  4. Index: BM25 + TF-IDF hybrid retrieval over labeled corpus
  5. Rank: pointwise learning-to-rank (gradient boosted trees) over candidates
  6. Calibrate: Platt scaling + adaptive abstention threshold
  7. Evaluate: MRR, P@K, NDCG, ECE, Brier, coverage-accuracy analysis
"""

import pandas as pd

from config import TOP_K, ABSTENTION_THRESHOLD
from preprocess import preprocess_data
from label_patterns import label_patterns
from retrieval import (
    load_labeled_corpus,
    build_bm25_index,
    TfidfRetriever,
    retrieve,
    aggregate_fix_patterns,
    build_candidate_table,
    get_corpus_pattern_counts,
)
from ranking import (
    PointwiseRanker,
    split_corpus,
    generate_training_data,
    train_ranker,
)
from calibration import CalibratedAbstainer, train_calibrator
from evaluation import evaluate_pipeline, print_evaluation_report, print_coverage_curve


def run_pipeline():
    """Run the full data pipeline with proper train/val/test splits."""
    print("=" * 60)
    print("STEP 1: Preprocessing")
    print("=" * 60)
    preprocess_data()

    print("\n" + "=" * 60)
    print("STEP 2: Fix-Pattern Labeling")
    print("=" * 60)
    label_patterns()

    print("\n" + "=" * 60)
    print("STEP 3: Building Retrieval Indexes")
    print("=" * 60)
    df, tokenized_corpus = load_labeled_corpus()
    bm25 = build_bm25_index(tokenized_corpus)
    tfidf = TfidfRetriever()
    tfidf.fit(df["combined_text"])
    print(f"  Indexed {len(df)} documents (BM25 + TF-IDF)")

    print("\n" + "=" * 60)
    print("STEP 4: Train/Val/Test Split")
    print("=" * 60)
    train_df, val_df, test_df = split_corpus(df)
    print(f"  Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")

    print("\n" + "=" * 60)
    print("STEP 5: Training Pointwise Ranker")
    print("=" * 60)
    train_tables, train_labels = generate_training_data(
        train_df, df, bm25, tfidf=tfidf
    )
    print(f"  Generated {len(train_tables)} training queries")
    ranker = train_ranker(train_tables, train_labels)

    print("\n" + "=" * 60)
    print("STEP 6: Training Calibrator (on validation set)")
    print("=" * 60)
    val_tables, val_labels = generate_training_data(
        val_df, df, bm25, tfidf=tfidf
    )
    print(f"  Generated {len(val_tables)} validation queries")
    calibrator = train_calibrator(ranker, val_tables, val_labels)

    print("\n" + "=" * 60)
    print("STEP 7: Evaluation (on test set)")
    print("=" * 60)
    metrics = evaluate_pipeline(
        test_df, df, bm25, ranker, calibrator, tfidf=tfidf
    )
    print_evaluation_report(metrics)
    print_coverage_curve(test_df, df, bm25, ranker, calibrator, tfidf=tfidf)

    return df, bm25, tfidf, ranker, calibrator, metrics


def query_pipeline(
    query: str,
    df: pd.DataFrame,
    bm25,
    ranker: PointwiseRanker,
    calibrator: CalibratedAbstainer,
    tfidf: TfidfRetriever = None,
    top_k: int = TOP_K,
) -> tuple[pd.DataFrame, bool]:
    """Run the inference pipeline for a single error query.

    Returns ranked fix patterns with calibrated confidence and abstention decision.
    """
    corpus_counts = get_corpus_pattern_counts(df)

    # Retrieve
    results = retrieve(query, bm25, df, top_k=top_k, tfidf=tfidf)

    # Aggregate into candidates
    aggregated = aggregate_fix_patterns(results)
    candidate_table = build_candidate_table(
        query, aggregated, corpus_counts, len(df), top_k,
    )

    # Rank
    ranked = ranker.rank_candidates(candidate_table)

    # Calibrate + abstention
    calibrated, should_abstain = calibrator.calibrate_and_decide(ranked)

    return calibrated, should_abstain


def demo(df, bm25, tfidf, ranker, calibrator):
    """Demonstrate inference on diverse sample queries."""
    sample_queries = [
        "ModuleNotFoundError: No module named torch",
        "AttributeError: 'NoneType' object has no attribute 'get'",
        "KeyError: user_id when accessing dictionary",
        "TypeError: unsupported operand type(s) for +: 'int' and 'str'",
        "ValueError: math domain error in numpy calculation",
        "PermissionError: [Errno 13] Permission denied writing to /var/log",
        "ImportError: cannot import name 'get_config' from 'setuptools'",
        "Getting JSONDecodeError when parsing API response with requests",
        "pytest fixture not found: db_session",
        "pip install fails with version conflict between numpy and scipy",
    ]

    print("\n" + "=" * 60)
    print("END-TO-END INFERENCE DEMO")
    print("=" * 60)

    for query in sample_queries:
        print("\n" + "-" * 60)
        print(f"QUERY: {query}")
        print("-" * 60)

        calibrated, should_abstain = query_pipeline(
            query, df, bm25, ranker, calibrator, tfidf=tfidf
        )

        if should_abstain:
            print(f"  >> ABSTAIN (max confidence below {calibrator.threshold:.2f})")
        else:
            top = calibrated.iloc[0]
            print(
                f"  >> Recommended: {top['fix_pattern']} "
                f"(confidence: {top['calibrated_confidence']:.3f})"
            )

        display_cols = [
            "rank", "fix_pattern", "count",
            "relevance_score", "calibrated_confidence",
        ]
        available = [c for c in display_cols if c in calibrated.columns]
        print(calibrated[available].to_string(index=False))


if __name__ == "__main__":
    df, bm25, tfidf, ranker, calibrator, metrics = run_pipeline()
    demo(df, bm25, tfidf, ranker, calibrator)
