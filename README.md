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
1,000 valid distinct reviews per rating with seed 42. Only the sampled reviews
are preprocessed. Allow enough disk and memory space and download time.
Download errors are reported; the script never falls back to demo data.

The script first runs the full 5, 7, 9, 11, 13, 15, 17, 19 topic-count
sweep for both models, selects candidates using coherence, diversity and topic
size, and runs the final analysis in the output directory. The automatic
selection is exploratory, not proof of optimality. Review the metrics, audits,
stability and human assessments before reporting conclusions. By default an
additional matched seven-topic comparison is written to
`matched_7/` under the output directory; the independent analysis remains in the
root directory. Set `NLP_MATCHED_TOPIC_COUNT` to another swept count to change
it. For example, to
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

To repeat the complete real-review experiment, pass a positive integer:

```python
%run real_reviews.py --runs 3 --base-seed 123
```

Set `NLP_OUTPUT_DIR` to place all artifacts outside the checkout, or pass
`--output-dir` to override the environment variable. The default is
`results_electronics` relative to the process working directory. Relative paths
are resolved against that directory; `~` expands to the user's home directory.
The default is one run and retains the original output layout. With multiple runs,
each run has its own `run_001/`, `run_002/`, etc. under the output directory,
including separate matched comparisons and human worksheets. Three combined
tables are written after all runs succeed: `repeated_comparison_summary.csv`,
`repeated_topic_count_metrics.csv`, and `repeated_topic_associations.csv`.
Their `run` column identifies the source run; topic IDs are not matched or
averaged across runs. Existing repeated-run directories or tables are never
overwritten.

Repeated runs also export `repeated_statistical_summary.csv` (mean, sample
standard deviation, minimum, maximum and available count),
`repeated_paired_differences.csv` (BERTopic minus LDA),
`repeated_metric_winners.csv` (counts of favored, tied and unavailable models),
and `repeated_topic_count_frequencies.csv`. Higher is treated as favorable for
coherence, diversity and stability, and fewer redundant pairs as favorable;
topic sizes, rating means and other counts are descriptive only. These
are descriptive sample-to-sample comparisons, not significance tests: sampled
reviews can overlap. Within-run seed-pair stability is a different quantity.

Every execution also creates `experiment_results.xlsx` under the output directory.
Its filterable sheets contain run metadata, comparison metrics, model-by-topic
count sweep metrics and sizes, selection results, seed-pair stability, topic
associations (including confidence intervals), and topic descriptors. Each row
records its run and sampling seed; `comparison_scope` distinguishes the primary
analysis from the additional matched comparison. Topic IDs are local to a run
and model, not matched across runs.
The workbook contains unblinded topic identities and should not be shared with
researchers before blinded evaluation. Existing workbooks are not overwritten.
Missing numerical results appear as blank cells; inspect the original CSV
audits for excluded terms and invalid scores. The CSV files remain available.

After all runs succeed, the script creates `all_results.zip` in the output directory
and prints its full path. Download that single archive from Colab; it contains
the spreadsheet, combined tables, and each run's CSVs, figures, manifests,
matched results, and human-evaluation files. For example:

```python
from google.colab import files
files.download("/content/nlp-results/all_results.zip")
```

The archive includes the human blinding key and unblinded results. Do not share
it with researchers before their blinded assessments are complete. Existing
archives are not overwritten. The archive uses an explicit artifact list and
is published only after required files and ZIP integrity are verified; unrelated
files and other run directories are excluded. Required symbolic links are rejected.

Recommended Colab layout: clone the checkout to `/content/abtmsa` and keep
results outside it. Install or update dependencies after pulling the changes
(`%pip install -r /content/abtmsa/requirements.txt`), then run from the checkout
so relative paths resolve consistently:

```python
import os, subprocess, sys
env = os.environ.copy()
env["NLP_OUTPUT_DIR"] = "/content/nlp-results"
subprocess.run(["git", "status", "--short"], cwd="/content/abtmsa", check=True)
subprocess.run([sys.executable, "real_reviews.py", "--runs", "10"],
               cwd="/content/abtmsa", env=env, check=True)
subprocess.run(["git", "status", "--short"], cwd="/content/abtmsa", check=True)
```

Use a new empty output directory for each experiment; existing run directories,
combined tables, workbook and archive are protected from overwrites.

Each run uses a different, reproducible sampling seed: 42, 43, 44, and so on.
Use `--base-seed 123` to change the starting seed; the earlier
`--sampling-seed` option remains an alias. For example, three runs then use
sampling seeds 123, 124, and 125. This option changes sampling only; model and
stability seeds remain fixed. The source is scanned
once to select rating-stratified samples; each run then preprocesses only its
own sample, including reviews that also appear in other runs. Samples may
overlap, but identical review sets are rejected before modeling. If the
dataset cannot supply distinct samples, use fewer runs or additional data.
Each run records its seed and sampled IDs in its dataset manifest; both models
within that run use the same sample and analysis cohort. Per-run dictionaries,
evaluation corpora, models and embeddings are rebuilt for that sample. Model
seeds stay fixed, so these repetitions measure sensitivity to the sampled
reviews, not independent model-seed stability.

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
- `analysis_cohort.csv` - Sample review IDs, ratings, inclusion and exclusion reasons
- `lda_topic_distribution.csv` - Dominant one-hot assignments (LDA)
- `lda_soft_topic_distribution.csv`, `lda_soft_aspect_sentiment.csv` - Supplementary LDA soft-membership results
- `lda_aspect_sentiment.csv` - Average ratings per topic (LDA)
- `lda_rating_associations.csv`, `bertopic_rating_associations.csv` - All topic rate differences, intervals and classifications
- `*_positive_associations.csv` - Positive point estimates ranked by difference, including uncertain estimates
- `*_negative_review_prevalence.csv` - Topics ranked by share of negative reviews
- `bertopic_topic_distribution.csv` - One-hot topic assignments for each review (BERTopic)
- `bertopic_aspect_sentiment.csv` - Average ratings per topic (BERTopic)
- `*_negative_drivers.csv` - Legacy filename for the complete association table, not a list of confirmed drivers
- `COMPARISON_REPORT.txt` - Detailed comparison of both approaches
- `comparison_sentiment.png` - Visual comparison of topic sentiment
- `lda_negative_drivers.png`, `bertopic_negative_drivers.png` - Rate differences, not confirmed drivers
- `*_coherence_audit*.csv` - Per-topic displayed, retained, excluded and duplicate keywords and scores
- `bertopic_representation_comparison.csv` - Before/after keywords and overall coherence on fixed clusters
- `topic_quality.json` - Diversity, topic sizes and near-duplicate pairs
- `topic_stability.csv` - Pairwise seed stability
- `topic_count_selection.csv` - Candidate eligibility and multi-metric ranks
- `topic_count_selection_policy.json` - Criteria, thresholds, weights, tie-breaking, overrides and selected counts
- `topic_count_policy_comparison.csv` - Default versus threshold-based exploratory selections
- `topic_count_threshold_selection.csv` - Threshold eligibility reasons and per-metric ranks
- `independent_matched_summary.csv` and `matched_7/` - Side-by-side summary and full separate matched analysis
- `independent_matched_associations.csv` - Association results from both comparison modes
- `experiment_manifest.json` - Dataset identity, code hashes, versions, seeds and settings
- `comparison_summary.csv`, `topic_summary.csv`, `representative_reviews.csv` - Analysis tables
- `representative_negative_reviews.csv` - Assigned 1–2-star reviews for topic inspection
- `human_worksheet_1.csv`, `human_worksheet_2.csv` - Independent blinded assessment sheets
- `human_blinding_key.csv` - Model/topic lookup; keep hidden until both researchers finish
- `human_evaluation_status.json`, `human_missing_evaluations.csv`, `human_agreement.csv`,
  `human_type_agreement.csv` - Assessment completeness and agreement
- `human_model_scores.csv`, `human_topic_type_distribution.csv` - Unblinded, per-researcher model summaries
- `*_rating_associations_human.csv`, `representative_negative_reviews_human.csv`,
  `COMPARISON_REPORT_HUMAN.txt` - Associations linked to human labels and reviews, without changing original results

The experiment manifest records the commit, overall and source-dirty flags,
staged and unstaged tracked changes, untracked source, generated and ignored
paths, source hashes, output directory, ordered cohort hash, dataset selection,
seeds, model and preprocessing settings, and dependency versions. Git fields
are null when metadata is unavailable. `git_status.changes` records change types,
index/worktree codes and both paths for renames and copies. The dataset manifest
includes `valid_unique_population_sha256`, an order-independent fingerprint:
SHA-256 of the unique valid review count and the sum of their 256-bit review IDs
modulo 2^256. It is not a hash of raw file bytes, duplicates or unused columns.
The version-2 content-based
`experiment_configuration_sha256` includes the Git commit, dataset identity,
code hashes and scientific inputs and settings, but excludes source and output
locations. Version-2 identifiers cannot be compared directly with older hashes.

The existing `all-MiniLM-L6-v2` model is pinned to Hugging Face commit
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Set `NLP_EMBEDDING_REVISION`
to another full 40-character commit SHA if needed; unavailable revisions fail
explicitly. The revision is used for all stability runs and recorded in the
manifest. Older unpinned runs may have used different weights; verify their
actual revision before claiming exact numerical comparability. Library versions,
GPU arithmetic, rating-balanced sampling and overlapping repeated samples can
also affect reproducibility and interpretation.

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

The LDA dictionary is built on the sampled reviews before excluding any
documents. Reviews with no words left in that filtered dictionary are then
excluded from **both** models before training, coherence, stability and
rating analysis. `analysis_cohort.csv` records the affected reviews and ratings;
the experiment manifest reports sampled, excluded and analyzed counts.
The dictionary is held fixed across stability seeds. This policy changes the
analyzed sample and requires rerunning prior comparisons.

Primary rating statistics assign each retained review to exactly one topic: the
highest LDA probability (ties use the first topic column) or the BERTopic
cluster. LDA's original distributions and overlapping threshold-based
statistics are saved separately. For ratings of 1–2, the association table ranks
`P(negative | topic) - P(negative | not topic)` and includes counts,
prevalence and a 95% Newcombe/Wilson interval for the difference. The old
prominence × prevalence impact score remains descriptive only. A positive
point estimate is classified `positive_interval` only when its 95% interval
is entirely above zero; an interval crossing or touching zero is `uncertain`.
Negative intervals and unestimable comparisons are also labeled explicitly.
These are exploratory interval classifications, not confirmed drivers, and
positive estimates with uncertain intervals remain labeled as uncertain.
The separate prevalence ranking answers a different question. Estimates
describe this stratified sample, not population risks; intervals assume
independent reviews and do not adjust for stratification, multiple testing,
model fitting or confounding. Association is not causation.

The report's **unweighted mean of topic ratings** averages the nonempty
topic means equally, so it can differ between models that partition the same
reviews differently. The review-weighted mean weights each topic mean by its
assigned review count. The pipeline checks unique review IDs, matching ratings
and one dominant assignment per review, and rejects a mismatch between either
model's weighted mean and the shared-cohort mean. Both values appear in
`comparison_summary.csv`; neither represents the population average under
rating-balanced sampling.
For an existing run, the same check can be applied without retraining:

```python
import pandas as pd
from evaluation import ModelEvaluator
from sentiment_analysis import AspectSentimentAnalyzer
from pathlib import Path
run_dir = Path("/content/nlp-results/run_001")  # choose the desired run
lda = pd.read_csv(run_dir / "lda_topic_distribution.csv")
bert = pd.read_csv(run_dir / "bertopic_topic_distribution.csv")
print("Shared-cohort mean:", ModelEvaluator.validate_rating_cohorts(lda, bert))
for name, assignments in (("LDA", lda), ("BERTopic", bert)):
    stats = AspectSentimentAnalyzer.compute_aspect_sentiment_distribution(assignments)
    print(name, ModelEvaluator.rating_summary(stats))
```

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
ranks determines the selection; ties in a metric receive average ranks, and
ties in the final score use the smaller count. `topic_count_selection.csv`
exports each eligible candidate's metric values, individual percentile ranks,
score, and eligibility reasons; the policy file records weights and overrides.
It also records the selected candidate's values and ranks beside those of the
highest-coherence eligible candidate for each model.
Matched mode
averages both models' scores over candidates eligible for both. Equal metric
weighting is a transparent heuristic, not a validated universal optimum.
As a sensitivity analysis, the sweep also applies `size_threshold`: candidates
must meet a minimum assigned-review count in every topic, then coherence and
descriptor-diversity percentile ranks receive equal weight; minimum size no
longer increases the score. The threshold is inclusive, metric ties use
average ranks, and final ties favor the smaller topic count. Matched mode
uses only jointly eligible candidates and averages both model scores equally.
The default exploratory threshold is **2 reviews per topic**, not an
evidence-based recommendation; change `alternative_min_topic_size` to a
predeclared, substantively justified count and inspect sensitivity to it.
This alternative does not change final training or any overrides.
For an existing sweep, compare policies without retraining:

```python
import pandas as pd
from evaluation import ModelEvaluator
from pathlib import Path
run_dir = Path("/content/nlp-results/run_001")  # choose the desired run
ModelEvaluator.compare_topic_count_policies(
    pd.read_csv(run_dir / "coherence_comparison.csv"),
    mode="independent", min_topic_size=50  # Illustrative, not a validated cutoff
).to_csv(run_dir / "topic_count_policy_comparison.csv", index=False)
```

Continuous size rewards can favor broad low-count solutions, but a synthetic
or numerical change in selection alone does not establish improved aspect
quality. Independently assess the alternative configurations with the same
blinded human protocol before drawing that conclusion. Five and seven topics
are comparison settings, not universally optimal counts.
For example, a BERTopic count of nine can outrank five despite five having
higher coherence if its diversity and minimum-size percentile ranks compensate.
The specific historical LDA=7/BERTopic=9 choice cannot be reconstructed
without that run's selection table and overrides; do not infer its numerical
justification from this example. Rerun the sweep to record those details.
Inspect the full sweep and use explicit `lda_num_topics` and
`bertopic_num_topics` overrides as appropriate. `num_topics` sets both, while
model-specific overrides take precedence. Matched runs require equal counts.
Sweep candidates, embeddings and identical seed/configuration stability runs
are reused within a run, not across runs. For programmatic independent plus
matched analyses pass `matched_topic_count=7` to `run_full_pipeline`. The
matched directory has its own full reports, associations, size distribution,
seed pairs, worksheets and manifest; both use the same analysis cohort.
`independent_matched_summary.csv` includes the shared-cohort hash and both
rating averages, while `independent_matched_associations.csv` identifies the
mode and topic count for every topic. Each run validates the cohort explicitly.

### Independent human assessment

Each researcher works separately on their own worksheet, without opening the
blinding key or seeing the other's scores. For each blind topic, use its
keywords, assigned representative reviews and ratings to score coherence,
interpretability and aspect relevance from 1 (poor) to 5 (excellent), and
redundancy from 1 (distinct) to 5 (highly redundant). Enter one score per
topic and criterion; repeated rows may be left blank or repeat the same score.
Independently assign one or more `topic_type` labels separated by semicolons,
for example `product_category;product_feature`. The labels are
`product_category`, `product_feature`, `product_defect`, `general_sentiment`,
`other`, and the legacy `mixed`. Previously completed
worksheets using `product_deficiency`, `generic_sentiment`, or `unrelated`
are accepted as aliases for `product_defect`, `general_sentiment`, and `other`.
A product
category is not a defect; leave a label blank when evidence is insufficient.
LDA representatives are ranked by their original probabilities among
dominant assignments; KMeans representatives are tied and chosen in input
order. A topic with no assigned reviews is retained with an empty review.
Blinding is partial: keywords can suggest the originating model.

Before opening the key, check completeness and agreement without unblinding:

```python
from evaluation import ModelEvaluator
ModelEvaluator.save_human_evaluation(
    "results/human_worksheet_1.csv", "results/human_worksheet_2.csv", "results"
)
```

This writes missing evaluations, paired scores, disagreements, exact
agreement, mean absolute disagreement, and quadratic-weighted Cohen's kappa
using the fixed 1–5 scale. Topic types use exact set agreement and per-label
binary Cohen's kappa. Kappa is unavailable when there are fewer than two
pairs or only one observed category. These agreement measures are descriptive,
especially with few topics.

Only after both worksheets are complete, explicitly unblind using the key
from the **same run**:

```python
ModelEvaluator.save_human_evaluation(
    "results/human_worksheet_1.csv", "results/human_worksheet_2.csv", "results",
    key_path="results/human_blinding_key.csv"
)
```

If both researchers have finalized their work but some items cannot be
assessed, `allow_incomplete=True` permits unblinding; missing values remain
explicitly missing. Do not use it while either researcher is still scoring.
The original run outputs and statistics remain unchanged. The resulting
human-linked association tables preserve each researcher's labels and flag
disagreements rather than resolving them automatically; label counts can
overlap. The key is checked against the experiment's topic keywords and
representative reviews.
Pre-existing runs without `representative_negative_reviews.csv` can rebuild
that table from their saved dominant and LDA soft distributions. For separately
completed independent and matched runs, combine their human summaries with
`ModelEvaluator.compare_human_comparisons(independent_dir, matched_dir, output_dir)`;
it verifies cohort hashes, preprocessing, evaluation, and model settings
(except topic counts) before combining. Human conclusions require real
independent assessments, not model-generated labels. The original manifest
records the assessment status at run time; the human status JSON is the
post-assessment record and hashes both worksheets and the key. Pipeline runs refuse to overwrite existing worksheets
or the key; use a new output directory.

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
