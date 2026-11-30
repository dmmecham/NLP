"""Electronics sweep followed by multi-metric or explicitly selected models."""

import os

import kagglehub

from pipeline import AspectSentimentPipeline


counts = tuple(range(5, 20, 2))


def selected_count(name):
    value = os.environ.get(name)
    if value is None:
        return None
    try:
        count = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be one of {counts}.") from exc
    if count not in counts:
        raise ValueError(f"{name} must be one of {counts}.")
    return count


shared = selected_count("NLP_FINAL_TOPIC_COUNT")
lda_count = selected_count("NLP_LDA_TOPIC_COUNT")
bertopic_count = selected_count("NLP_BERTOPIC_TOPIC_COUNT")
mode = os.environ.get("NLP_TOPIC_SELECTION_MODE", "independent")
if mode not in {"independent", "matched"}:
    raise ValueError("NLP_TOPIC_SELECTION_MODE must be 'independent' or 'matched'.")
matched_count = selected_count("NLP_MATCHED_TOPIC_COUNT")
if matched_count is None and mode == "independent":
    matched_count = 7

print("Fetching Amazon Electronics reviews from Kaggle...")
reviews_path = kagglehub.dataset_download(
    "cynthiarempel/amazon-us-customer-reviews-dataset",
    path="amazon_reviews_us_Electronics_v1_00.tsv",
)
print(f"Review data: {reviews_path}")

pipeline = AspectSentimentPipeline(output_dir="results_electronics")
pipeline.run_full_pipeline(
    filepath=reviews_path, use_demo=False, num_topics=shared,
    lda_num_topics=lda_count, bertopic_num_topics=bertopic_count,
    selection_mode=mode, sample_per_rating=1000, optimize_lda=True,
    matched_topic_count=matched_count,
)
