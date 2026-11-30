"""Electronics topic-count sweep and optional researcher-selected final run."""

import os

import kagglehub

from pipeline import AspectSentimentPipeline


counts = tuple(range(5, 20, 2))
selected = os.environ.get("NLP_FINAL_TOPIC_COUNT")
if selected is not None:
    try:
        final_count = int(selected)
    except ValueError as exc:
        raise ValueError("NLP_FINAL_TOPIC_COUNT must be one of 5, 7, ..., 19.") from exc
    if final_count not in counts:
        raise ValueError("NLP_FINAL_TOPIC_COUNT must be one of 5, 7, ..., 19.")

print("Fetching Amazon Electronics reviews from Kaggle...")
reviews_path = kagglehub.dataset_download(
    "cynthiarempel/amazon-us-customer-reviews-dataset",
    path="amazon_reviews_us_Electronics_v1_00.tsv",
)
print(f"Review data: {reviews_path}")

pipeline = AspectSentimentPipeline(output_dir="results_electronics")
if selected is None:
    pipeline.load_data(filepath=reviews_path, use_demo=False, sample_per_rating=1000)
    pipeline.preprocess_data()
    comparison = pipeline.compare_topic_counts(topic_range=counts)
    print(comparison.to_string(index=False))
    print(
        "Review coherence audits, diversity and topic sizes before selecting a "
        "final count. Set NLP_FINAL_TOPIC_COUNT to a candidate and rerun for "
        "the full analysis."
    )
else:
    pipeline.run_full_pipeline(
        filepath=reviews_path, use_demo=False, num_topics=final_count,
        sample_per_rating=1000, optimize_lda=True,
    )
