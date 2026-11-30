# Aspect-Based Topic Modeling and Sentiment Analysis

Implementation of the system described in "Aspect-Based Topic Modeling and Sentiment Analysis on Amazon Reviews" by Matt Robinson and Drew Mecham.

## Overview

This project compares two approaches for identifying product aspects/features in customer reviews and determining their association with product ratings:

1. **LDA (Latent Dirichlet Allocation)** - Traditional topic modeling based on word frequency
2. **BERTopic** - Modern approach using semantic embeddings and deep learning

## Project Structure

```
aspect_sentiment_analysis/
├── preprocessing.py          # Text preprocessing pipeline
├── lda_model.py             # LDA implementation and training
├── bertopic_model.py        # BERTopic implementation
├── sentiment_analysis.py    # Aspect-level sentiment analysis
├── data_loader.py           # Data loading and utilities
├── evaluation.py            # Model comparison and evaluation
├── pipeline.py              # End-to-end pipeline orchestrator
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Key Features

### 1. Preprocessing Pipeline
- **Classical Stream (for LDA)**: Tokenization, lemmatization, stopword removal, TF-IDF vectorization
- **Contextual Stream (for BERTopic)**: Light normalization preserving sentence structure for transformers

### 2. Topic Modeling
- **LDA**: Train on term frequencies; inspect topic-count sweeps as exploratory results
- **BERTopic**: Generate embeddings from lightly normalized text, cluster reviews,
  and extract c-TF-IDF keywords using English stopwords and unigrams/bigrams
- BERTopic uses KMeans: each review receives one topic, not a probability distribution.
  Its output topic columns are one-hot assignments (1 for the assigned topic, 0 otherwise).
  `train()` returns `None` for probabilities, and `min_topic_size` does not apply to KMeans.

### 3. Sentiment & Aspect Synthesis
- Map review star ratings to extracted topics
- Compute aspect-level sentiment distribution
- Identify features tied to low ratings (1-2 stars)
- Compare negative-rating rates inside and outside each assigned topic

### 4. Evaluation
- Coherence scores for topic quality
- Semantic grouping assessment
- Comparative analysis of both approaches
- Comprehensive reports and visualizations

## Installation

```bash
pip install -r requirements.txt
```

NLTK data is separate from the Python packages. On first use, the
preprocessor downloads missing resources automatically. If that fails,
install them manually with:

```bash
python -m nltk.downloader stopwords wordnet omw-1.4 punkt
```

NLTK can use these resources either extracted or in their downloaded ZIP
archives.

### GPU usage

BERTopic's sentence embeddings use CUDA automatically when PyTorch detects
an NVIDIA GPU. Otherwise, Sentence Transformers selects an available device
(including CPU). The selected embedding device is printed when the model
loads and is reused for later topic predictions. LDA, preprocessing, UMAP,
KMeans, and the remaining analysis run on the CPU.

In Google Colab, choose **Runtime > Change runtime type > GPU**, then verify
that PyTorch can see it:

```python
import torch
print(torch.cuda.is_available())
```

If this prints `False`, check the Colab runtime and that the installed
PyTorch build supports CUDA. The first run may also download the sentence
transformer model.

## Quick Start

### Using Demo Data

```python
from pipeline import AspectSentimentPipeline

pipeline = AspectSentimentPipeline(output_dir="results")
pipeline.run_full_pipeline(use_demo=True, num_topics=5)
```

### Using Real Data

`real_reviews.py` automatically downloads the Electronics TSV from
[Amazon US Customer Reviews on Kaggle](https://www.kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset)
using KaggleHub, which caches the file for subsequent runs. The file is
approximately 1.7 GB. The script scans the entire file and samples up to
1,000 distinct reviews per rating with seed 42. Allow enough disk and memory
space and download time. Download errors are reported; the script never
falls back to demo data.

The script first runs the full 5, 7, 9, 11, 13, 15, 17, 19 topic-count
sweep for both models, selects candidates using coherence, diversity and topic
size, and runs the final analysis in `results_electronics/`. The automatic
selection is exploratory, not proof of optimality. Review the metrics, audits,
stability and human assessments before reporting conclusions. For example, to
override the counts independently in Colab:

```python
import os
os.environ["NLP_LDA_TOPIC_COUNT"] = "7"       # Example only; review current results.
os.environ["NLP_BERTOPIC_TOPIC_COUNT"] = "5"
%run real_reviews.py
```

For a controlled matched-count comparison set
`NLP_TOPIC_SELECTION_MODE=matched`; optionally set `NLP_FINAL_TOPIC_COUNT`
to a shared explicit count. Model-specific overrides take precedence over a
shared override; conflicting counts are rejected in matched mode. Runs in a
directory with existing human worksheets are rejected to protect annotations.
Use a new output directory for subsequent comparisons.

If Kaggle requires authentication or consent, accept the dataset's terms
on its page and configure authentication as described in the
[KaggleHub documentation](https://github.com/Kaggle/kagglehub#authenticate).
In Colab, if running the script in a subprocess, expose your
`KAGGLE_API_TOKEN` secret to that subprocess without printing it:

```python
import os
from google.colab import userdata
os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN")
```

Do not put credentials in the notebook or repository.

To use your own CSV or TSV instead:

```python
pipeline = AspectSentimentPipeline(output_dir="results")
pipeline.run_full_pipeline(
    filepath="path/to/amazon_reviews.csv",
    use_demo=False,
    num_topics=10,
    sample_per_rating=500,
    optimize_lda=False
)
```

When `use_demo` is omitted, `run_full_pipeline` uses the file if `filepath`
is supplied; otherwise it uses demo data. Explicit `use_demo=True` selects
demo data even if a path is supplied.

### Step-by-Step Usage

```python
from pipeline import AspectSentimentPipeline

pipeline = AspectSentimentPipeline(output_dir="results")

# 1. Load data
pipeline.load_data(use_demo=True)

# 2. Preprocess
pipeline.preprocess_data()

# 3. Train both models
pipeline.train_lda(num_topics=10)
pipeline.train_bertopic(num_topics=10)

# 4. Analyze sentiment
pipeline.analyze_sentiment_lda()
pipeline.analyze_sentiment_bertopic()

# 5. Compare and evaluate
results = pipeline.evaluate_and_compare()

# 6. Generate visualizations
pipeline.generate_visualizations()
```

## Input Data Format

CSV or TSV file with columns:
- `text` (or `review_text`): Review text
- `rating` (or `star_rating`): Rating from 1-5

Example:
```csv
text,rating
"This product is amazing!",5
"Battery drains too quickly",1
```

## Output Files

- `coherence_comparison.csv` - Coherence, diversity, actual topic counts and size ranges for the sweep
- `topic_count_sizes.csv` - Per-topic assigned-review counts for each sweep configuration
- `dataset_manifest.json` - Sampling seed, validation counts and sampled content IDs
- `lda_topic_distribution.csv` - Dominant one-hot assignments (LDA)
- `lda_soft_topic_distribution.csv`, `lda_soft_aspect_sentiment.csv` - Supplementary LDA soft-membership results
- `lda_aspect_sentiment.csv` - Average ratings per topic (LDA)
- `lda_negative_drivers.csv` - Topics ranked by association with negative reviews
- `bertopic_topic_distribution.csv` - One-hot topic assignments for each review (BERTopic)
- `bertopic_aspect_sentiment.csv` - Average ratings per topic (BERTopic)
- `bertopic_negative_drivers.csv` - Topics ranked by association with negative reviews
- `COMPARISON_REPORT.txt` - Detailed comparison of both approaches
- `comparison_sentiment.png` - Visual comparison of topic sentiment
- `lda_negative_drivers.png` - LDA's top negative drivers
- `bertopic_negative_drivers.png` - BERTopic's top negative drivers
- `*_coherence_audit*.csv` - Per-topic displayed, retained, excluded and duplicate keywords and scores
- `bertopic_representation_comparison.csv` - Before/after keywords and overall coherence on fixed clusters
- `topic_quality.json` - Diversity, topic sizes and near-duplicate pairs
- `topic_stability.csv` - Pairwise seed stability
- `topic_count_selection.csv` - Candidate eligibility and multi-metric ranks
- `experiment_manifest.json` - Dataset identity, code hashes, versions, seeds and settings
- `comparison_summary.csv`, `topic_summary.csv`, `representative_reviews.csv` - Analysis tables
- `human_worksheet_1.csv`, `human_worksheet_2.csv` - Independent blinded assessment sheets
- `human_blinding_key.csv` - Model/topic lookup; keep hidden until both researchers finish

The experiment manifest records the commit, dirty-worktree flag and hashes of
the analysis source files, the ordered review-sample hash, model settings,
seeds and installed package versions. It records that the transformer revision
is **not pinned**: a model name alone does not guarantee identical downloaded
weights. Record and pin the resolved model revision externally for a
publication-grade replication.

### Evaluation protocol

Full-file sampling validates text and integer 1–5 ratings, removes exact
duplicates defined by stripped text **and** rating, then selects the lowest
seeded SHA-256 priorities independently within each rating. IDs are SHA-256
hashes of rating and stripped text; the manifest records them and mutually
exclusive validation counts. Sampling is independent of source row order.
The cap creates a rating-stratified sample, not the population rating
distribution. `nrows` is for exploratory unsampled loads and cannot be
combined with full-file sampling.

Both models use the same evaluation dictionary and document corpus, built
from lightly normalized text with English stopword removal and unigrams/
bigrams, plus LDA-normalized tokens for the same document. The latter include
lemmatized and negated terms; this improves LDA coverage but means the
evaluation vocabulary is not purely surface-form vocabulary. The same
top-10 displayed descriptors and Gensim U_Mass
procedure apply to both. Terms absent from this vocabulary, including LDA
lemmas that do not occur verbatim and BERTopic padding/stopwords, are recorded
in the audit; a topic with fewer than two distinct retained terms makes the
overall score unavailable. Even when all topics are eligible, compare scores
with their coverage audits: excluding terms can change coherence. The
before/after BERTopic comparison recomputes c-TF-IDF on the same clusters,
first with the previous default unigram vectorizer, then with the stopword
and bigram vectorizer; embeddings and assignments do not change. Both
representations are still subject to the same evaluation-vocabulary filter;
the comparison file labels the representation change separately and reports
per-topic eligibility, exclusions and scores. An overall NaN means at least
one topic has fewer than two distinct retained descriptors (or a non-finite
topic score); inspect the printed diagnostics and corresponding audit CSV.

LDA removes surface stopwords before lemmatization to avoid artifacts such as
`was` becoming `wa`. It retains negation and verbs such as `work` and `use`
as separate tokens; no `not_*` target is guessed after stopword removal.
Bag-of-words cannot determine negation scope, and generic words may recur.
This changes LDA topics and the shared evaluation corpus compared with the
previous `not_*` heuristic. All prior sweeps, comparisons, stability results
and qualitative assessments must be rerun on the same sampled reviews.

Primary rating statistics assign each review to exactly one topic: the
highest LDA probability (ties use the first topic column) or the BERTopic
cluster. LDA's original distributions and overlapping threshold-based
statistics are saved separately. For ratings of 1–2, the driver table ranks
`P(negative | topic) - P(negative | not topic)` and includes counts,
prevalence and a 95% Newcombe/Wilson interval for the difference. The old
prominence × prevalence impact score remains descriptive only. Estimates
flag a topic as positively associated only when its rate difference is above
zero; the interval shows the uncertainty in that estimate. Estimates
describe this stratified sample, not population risks; intervals assume
independent reviews and do not adjust for stratification, multiple testing,
model fitting or confounding. Association is not causation.

Diversity is the fraction of unique top descriptors, counting a bigram as
one descriptor; a separate word-diversity measure splits phrases into words.
The denominator and topic count affect both measures, so prefer matched-count,
equal-top-N comparisons and inspect the reported descriptor counts;
redundancy counts topic pairs with descriptor-set Jaccard similarity >= 0.5.
Stability reports optimally matched descriptor-set Jaccard and document
assignment adjusted Rand index across seed pairs 42, 43 and 44. Unmatched
topics score zero for Jaccard. BERTopic reuses embeddings but refits seeded
UMAP and KMeans; LDA uses the same passes, workers and inference settings
for every seed.

With `optimize_lda=True` and no override, candidates must have finite
coherence, the requested number of topics, and no empty dominant topic.
Within each model, candidates are ranked on coherence, descriptor diversity
and minimum topic size (higher is better), and the mean of their percentile
ranks determines the selection; ties use the smaller count. Matched mode
averages both models' scores over candidates eligible for both. Equal metric
weighting is a transparent heuristic, not a validated universal optimum.
Inspect the full sweep and use explicit `lda_num_topics` and
`bertopic_num_topics` overrides as appropriate. `num_topics` sets both, while
model-specific overrides take precedence. Matched runs require equal counts.
Sweep candidates and embeddings are reused within a run, not across runs.

### Independent human assessment

Each researcher works separately on their own worksheet, without opening the
blinding key or seeing the other's scores. For each blind topic, use its
keywords, assigned representative reviews and ratings to score coherence,
interpretability and aspect relevance from 1 (poor) to 5 (excellent), and
redundancy from 1 (distinct) to 5 (highly redundant). Enter one score per
topic and criterion; repeated rows may be left blank or repeat the same score.
Independently assign `topic_type` as `product_category`, `product_feature`,
`product_deficiency`, `generic_sentiment`, `unrelated`, or `mixed`. A product
category is not a defect; leave a label blank when evidence is insufficient.
LDA representatives are ranked by their original probabilities among
dominant assignments; KMeans representatives are tied and chosen in input
order. A topic with no assigned reviews is retained with an empty review.
Blinding is partial: keywords can suggest the originating model.

After both researchers finish, run:

```python
from evaluation import ModelEvaluator
ModelEvaluator.save_human_evaluation(
    "results/human_worksheet_1.csv", "results/human_worksheet_2.csv", "results"
)
```

This writes paired scores, disagreements and per-criterion exact agreement,
mean absolute disagreement and unpaired counts, plus paired topic types.
Resolve disagreements
separately before opening the key. Human conclusions require completed
independent assessments; the software does not fabricate them. Pipeline runs
refuse to overwrite existing worksheets or the key; use a new output directory.

## Key Classes

### TextPreprocessor
Handles all text preprocessing:
- `preprocess_lda()` - Prepare text for LDA
- `preprocess_bertopic()` - Prepare text for BERTopic
- `process_reviews_df()` - Batch processing

### LDATopicModel
Traditional topic modeling:
- `train()` - Train LDA model
- `optimize_topics()` - Find optimal number of topics
- `calculate_coherence()` - Get coherence score
- `get_document_topics()` - Get topic distribution for a review

### BERTopicModel
Neural topic modeling:
- `generate_embeddings()` - Create sentence embeddings
- `train()` - Train BERTopic model
- `get_topics()` - Get topics with keywords
- `reduce_topics()` - Reduce number of topics

### AspectSentimentAnalyzer
Sentiment analysis:
- `compute_aspect_sentiment_distribution()` - Calculate ratings per topic
- `identify_negative_drivers()` - Find topics associated with negative reviews
- `visualize_topic_sentiment()` - Create visualizations

### ModelEvaluator
Comparison tools:
- `compare_coherence_scores()` - Compare model quality metrics
- `evaluate_topic_semantic_grouping()` - Assess semantic quality
- `create_summary_report()` - Generate comparison report
- `visualize_comparison()` - Create comparison visualizations

## Research Questions Addressed

1. **How well can topic modeling identify which features/issues are most associated with negative product reviews?**
   - Both models identify topics correlated with low ratings
   - Conditional rating differences quantify descriptive association

2. **How do LDA and BERTopic differ when applied to the same dataset?**
   - LDA: Word-frequency based, faster, interpretable
   - BERTopic: Contextual embeddings and clustering

3. **Is BERTopic more effective at grouping similar features and issues than LDA?**
   - Compare blinded human assessments and quality metrics before drawing conclusions

4. **How different are the conclusions reached using each model?**
   - Comparison report shows differences in identified aspects and their ratings

## References

- Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). Latent Dirichlet Allocation. *JMLR*, 3, 993-1022.
- Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. *arXiv preprint arXiv:2203.05794*.
- Rempel, C. (2021). Amazon US Customer Reviews Dataset. Kaggle.

## License

This implementation is for research purposes.
