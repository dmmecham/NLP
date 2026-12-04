
"""
Main pipeline orchestrator.
Runs complete end-to-end analysis with both LDA and BERTopic.
"""

from typing import Dict, FrozenSet, Optional, Tuple
from pathlib import Path
from copy import deepcopy
from dataclasses import dataclass
import json
import hashlib
import os
import platform
import subprocess
from importlib import metadata
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import TextPreprocessor
from lda_model import LDATopicModel
from bertopic_model import BERTopicModel
from sentiment_analysis import AspectSentimentAnalyzer
from data_loader import AmazonReviewsDataLoader
from evaluation import ModelEvaluator, SharedCoherenceCorpus
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score


@dataclass(frozen=True)
class PreparedReviews:
    """A raw review sample selected during a shared source scan."""

    dataframe: pd.DataFrame
    dataset_manifest: dict
    stop_words: FrozenSet[str]
    input_configuration: Tuple[Optional[str], bool, Optional[int], Optional[int]]


def git_provenance(root, output_dir):
    """Report Git status without concealing tracked changes or modifying the index."""
    commit = None
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=root, check=True,
            capture_output=True, text=True
        ).stdout.strip()
        raw = subprocess.run(
            ["git", "status", "--porcelain=v1", "-z", "--untracked-files=normal",
             "--ignored=matching"], cwd=root, check=True, capture_output=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"git_commit": commit, "git_worktree_dirty": None, "git_source_dirty": None,
                "git_status": {"available": False, "error": str(exc)}}
    try:
        output_relative = Path(output_dir).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        output_relative = None
    groups = {"staged": [], "tracked_unstaged": [], "untracked_source": [],
              "generated_artifacts": [], "ignored": [], "ignored_generated_artifacts": [],
              "changes": []}
    entries = iter(raw.split(b"\0"))
    for entry in entries:
        if not entry:
            continue
        code = entry[:2].decode("ascii")
        path = os.fsdecode(entry[3:])
        if code == "!!":
            groups["ignored"].append(path)
            if (path.startswith(("results/", "results_", "__pycache__/", "htmlcov/",
                                 ".pytest_cache/", ".mypy_cache/", ".ruff_cache/"))
                    or (output_relative and (path.rstrip("/") == output_relative
                                             or path.startswith(output_relative + "/")))):
                groups["ignored_generated_artifacts"].append(path)
        elif code == "??":
            generated = bool(output_relative and (path.rstrip("/") == output_relative
                                                  or path.startswith(output_relative + "/")))
            groups["changes"].append({
                "path": path, "original_path": None, "index_status": "?",
                "worktree_status": "?", "change_types": ["untracked"],
                "generated_artifact": generated,
            })
            if generated:
                groups["generated_artifacts"].append(path)
            else:
                groups["untracked_source"].append(path)
        else:
            original_path = None
            if "R" in code or "C" in code:
                original_path = os.fsdecode(next(entries))
            names = {"M": "modified", "A": "added", "D": "deleted",
                     "R": "renamed", "C": "copied", "T": "type_changed",
                     "U": "unmerged"}
            groups["changes"].append({
                "path": path, "original_path": original_path,
                "index_status": code[0], "worktree_status": code[1],
                "change_types": sorted({names[status] for status in code if status in names}),
            })
            if code[0] != " ":
                groups["staged"].append(path)
            if code[1] != " ":
                groups["tracked_unstaged"].append(path)
    source_dirty = bool(groups["staged"] or groups["tracked_unstaged"] or groups["untracked_source"])
    return {
        "git_commit": commit,
        "git_worktree_dirty": bool(source_dirty or groups["generated_artifacts"]),
        "git_source_dirty": source_dirty,
        "git_status": {"available": True, **groups},
    }


def experiment_configuration_id(manifest):
    """Hash scientific inputs and settings, excluding filesystem output locations."""
    identity = {
        "identity_schema_version": 2,
        "git_commit": manifest.get("git_commit"),
        "source_sha256": manifest["source_sha256"],
        "python": manifest["python"], "dependencies": manifest["dependencies"],
        "dataset": {key: value for key, value in manifest["dataset"].items()
                    if key != "source"},
        "analysis_cohort": manifest["analysis_cohort"],
        "ordered_sample_sha256": manifest["ordered_sample_sha256"],
        "preprocessing": manifest["preprocessing"],
        "selection": {key: value for key, value in manifest["selection"].items()
                      if key != "metric_comparison"},
        "models": manifest["models"], "evaluation": manifest["evaluation"],
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


class AspectSentimentPipeline:
    """Complete pipeline for aspect-based topic modeling and sentiment analysis."""

    def __init__(self, output_dir: str = "results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.preprocessor = TextPreprocessor()
        self.lda_model = LDATopicModel()
        self.bertopic_model = BERTopicModel()

        self.df = None
        self.lda_topics = None
        self.lda_coherence = None
        self.bertopic_topics = None
        self.bertopic_coherence = None

        self.lda_sentiment = None
        self.bertopic_sentiment = None

        self.coherence_comparison = None
        self._bertopic_candidates = {}
        self._bertopic_candidate_evaluations = {}
        self._bertopic_candidate_signature = None
        self._sweep_evaluation_corpus = None
        self._stability_cache = {}

    def load_data(
        self,
        filepath: str = None,
        use_demo: bool = False,
        nrows: int = None,
        sample_per_rating: int = None
    ) -> pd.DataFrame:
        """Load the review dataset."""
        print("\n" + "=" * 80)
        print("STEP 1: LOADING DATA")
        print("=" * 80)

        if use_demo:
            print("Creating demo dataset...")
            self.df = AmazonReviewsDataLoader.create_demo_dataset(
                num_samples=100
            )
            self.dataset_selection = {"type": "synthetic_demo", "seed": 42, "size": 100}
        elif filepath:
            print(f"Loading reviews from {filepath}...")
            if sample_per_rating:
                if nrows is not None:
                    raise ValueError("Full-file sampling cannot be combined with nrows.")
                self.df, manifest = AmazonReviewsDataLoader.sample_complete_file(
                    filepath, samples_per_rating=sample_per_rating
                )
                self.dataset_selection = {"type": "rating_stratified", **manifest}
                self.output_dir.mkdir(parents=True, exist_ok=True)
                with (self.output_dir / "dataset_manifest.json").open("w", encoding="utf-8") as file:
                    json.dump(manifest, file, indent=2)
            else:
                self.df = AmazonReviewsDataLoader.load_from_csv(filepath, nrows=nrows)
                self.dataset_selection = {
                    "type": "file", "source": str(Path(filepath).resolve()), "nrows": nrows
                }
        else:
            raise ValueError(
                "Either filepath or use_demo must be provided."
            )

        stats = AmazonReviewsDataLoader.get_review_statistics(self.df)

        print("\nDataset Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")

        return self.df

    def preprocess_data(self) -> pd.DataFrame:
        """Preprocess reviews for both LDA and BERTopic."""
        print("\n" + "=" * 80)
        print("STEP 2: PREPROCESSING DATA")
        print("=" * 80)

        if self.df is None:
            raise ValueError(
                "Data not loaded. Call load_data() first."
            )

        print("Preprocessing reviews...")

        self.df = self.preprocessor.process_reviews_df(
            self.df,
            text_column="text"
        )
        return self._prepare_analysis_cohort()

    def _prepare_analysis_cohort(self) -> pd.DataFrame:
        """Build the common evaluation cohort from already normalized reviews."""
        self.lda_model.create_dictionary_and_corpus(self.df["tokens"].tolist())
        included = np.array([bool(bow) for bow in self.lda_model.corpus])
        cohort = pd.DataFrame({
            "review_id": self.df.index,
            "rating": self.df["rating"].to_numpy(),
            "included": included,
            "exclusion_reason": np.where(included, "", "empty_filtered_lda_bow"),
        })
        sample_ids = getattr(self, "dataset_selection", {}).get("review_ids")
        if sample_ids is not None:
            cohort["sample_review_hash"] = sample_ids
        cohort.to_csv(self.output_dir / "analysis_cohort.csv", index=False)
        self.analysis_cohort = {
            "sampled_reviews": len(self.df),
            "excluded_empty_lda_bow": int((~included).sum()),
            "analyzed_reviews": int(included.sum()),
            "policy": "exclude empty filtered LDA bags from both models",
            "dictionary_built_before_exclusion": True,
        }
        print(f"Common analysis cohort: {self.analysis_cohort}")
        if not included.any():
            raise ValueError("No reviews have terms in the filtered LDA dictionary.")
        self.df = self.df.loc[included].copy()
        self.lda_model.corpus = [bow for bow in self.lda_model.corpus if bow]
        self.lda_model._prepared_reviews = self.df["tokens"].tolist()
        self.evaluation_corpus = SharedCoherenceCorpus(
            self.df["text_cleaned"].tolist(), self.df["tokens"].tolist()
        )
        self._bertopic_candidates = {}
        self._bertopic_candidate_evaluations = {}
        self._bertopic_candidate_signature = None
        self._sweep_evaluation_corpus = None
        self._stability_cache = {}
        self.lda_model.candidate_models = {}

        print("Sample preprocessed review:")
        idx = 0
        print(f"  Original: {self.df.iloc[idx]['text'][:100]}...")
        print(f"  Tokens: {self.df.iloc[idx]['tokens']}")
        print(
            f"  Cleaned: "
            f"{self.df.iloc[idx]['text_cleaned'][:100]}..."
        )

        return self.df

    def prepare_sampled_reviews(self, filepath, sample_per_rating, random_states, chunksize=50000):
        """Select distinct, seeded samples without preprocessing the source."""
        samples = AmazonReviewsDataLoader.sample_complete_file_many(
            filepath, samples_per_rating=sample_per_rating,
            random_states=random_states, chunksize=chunksize,
        )
        seen = {}
        for _, manifest in samples:
            ids = frozenset(manifest["review_ids"])
            if ids in seen:
                raise ValueError(
                    f"Sampling seeds {seen[ids]} and {manifest['seed']} produced identical review sets. "
                    "Use a different starting sampling seed, fewer runs, or more source reviews."
                )
            seen[ids] = manifest["seed"]
        configuration = (str(Path(filepath).resolve()), False, None, sample_per_rating)
        return [
            PreparedReviews(
                dataframe=frame, dataset_manifest=manifest,
                stop_words=frozenset(self.preprocessor.stop_words),
                input_configuration=configuration,
            )
            for frame, manifest in samples
        ]

    def _restore_prepared_reviews(self, prepared: PreparedReviews, input_configuration):
        if prepared.input_configuration != input_configuration:
            raise ValueError("Prepared reviews do not match the requested dataset selection.")
        if prepared.stop_words != frozenset(self.preprocessor.stop_words):
            raise ValueError("Prepared reviews do not match the LDA stopword configuration.")
        self.df = prepared.dataframe.copy(deep=True)
        manifest = deepcopy(prepared.dataset_manifest)
        self.dataset_selection = {"type": "rating_stratified", **manifest}
        self.lda_model.model = None
        self.bertopic_model.model = None
        self.bertopic_model.embeddings = None
        self.bertopic_model.embedding_texts = None
        with (self.output_dir / "dataset_manifest.json").open("w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)
        print(f"Using review sample with seed {manifest['seed']}.")

    def compare_topic_counts(
        self,
        topic_range=range(5, 21, 2)
    ) -> pd.DataFrame:
        """
        Evaluate LDA and BERTopic over the same topic-count range.

        LDA and BERTopic use the same evaluation corpus and U_Mass
        procedure. This sweep is exploratory and does not select a model.

        The BERTopic model reuses its sentence embeddings across
        topic counts because the input review texts do not change.
        """
        if self.df is None:
            raise ValueError(
                "Data not preprocessed. Call preprocess_data() first."
            )

        tokens = self.df["tokens"].tolist()
        texts = self.df["text_cleaned"].tolist()

        valid_topic_counts = list(topic_range)
        if not valid_topic_counts:
            raise ValueError(
                "The topic-count range contains no valid values "
                "for the current dataset."
            )
        if (len(set(valid_topic_counts)) != len(valid_topic_counts)
                or any(not isinstance(count, int) or count < 2 or count > len(self.df)
                       for count in valid_topic_counts)):
            raise ValueError("Topic counts must be distinct integers between 2 and the review count.")

        print("\n" + "=" * 80)
        print("TOPIC COUNT COMPARISON")
        print("=" * 80)

        # Evaluate LDA across the selected topic counts.
        print("\nEvaluating LDA topic counts...")

        lda_scores = self.lda_model.optimize_topics(
            tokens,
            topic_range=valid_topic_counts,
            evaluation_corpus=self.evaluation_corpus
        )
        self._sweep_evaluation_corpus = self.evaluation_corpus
        for count, audit in self.lda_model.coherence_audits.items():
            audit.to_csv(self.output_dir / f"lda_coherence_audit_{count}.csv", index=False)

        # Evaluate BERTopic across the same topic counts.
        print("\nEvaluating BERTopic topic counts...")

        bertopic_scores = {}
        bertopic_quality = {}

        # Generate embeddings once; train() will reuse them for
        # each subsequent topic count.
        if (self.bertopic_model.embeddings is None
                or self.bertopic_model.embedding_texts != texts):
            self.bertopic_model.generate_embeddings(texts)
        self._bertopic_candidates = {}
        self._bertopic_candidate_evaluations = {}
        self._bertopic_candidate_signature = (
            tuple(texts), self.bertopic_model.random_state,
            self.bertopic_model.embedding_model_name, self.bertopic_model.embedding_revision,
            self.bertopic_model.language
        )

        for count in valid_topic_counts:
            print(f"\nEvaluating BERTopic with {count} topics...")

            self.bertopic_model.train(
                texts,
                num_topics=count
            )

            score = self.bertopic_model.calculate_coherence(self.evaluation_corpus)
            self.bertopic_model.coherence_audit.to_csv(
                self.output_dir / f"bertopic_coherence_audit_{count}.csv", index=False
            )

            bertopic_scores[count] = score
            self._bertopic_candidates[count] = self.bertopic_model.model
            topics = self.bertopic_model.get_topics(top_n=10)
            self._bertopic_candidate_evaluations[count] = (
                score, self.bertopic_model.coherence_audit.copy(), topics
            )
            assignments = self.bertopic_model.model.topics_
            distribution = pd.DataFrame({
                f"topic_{topic_id}": [int(topic == topic_id) for topic in assignments]
                for topic_id in topics
            })
            bertopic_quality[count] = ModelEvaluator.topic_quality(topics, distribution)

        # Keep only counts for which both models returned scores.
        comparison_rows = []

        for count in valid_topic_counts:
            comparison_rows.append({
                "num_topics": count,
                "lda_coherence": lda_scores.get(count, np.nan),
                "bertopic_coherence": bertopic_scores.get(
                    count,
                    np.nan
                ),
                "lda_diversity": self.lda_model.topic_count_quality[count]["diversity"],
                "bertopic_diversity": bertopic_quality[count]["diversity"],
                "lda_actual_topics": len(self.lda_model.topic_count_quality[count]["topic_sizes"]),
                "bertopic_actual_topics": len(bertopic_quality[count]["topic_sizes"]),
                "lda_min_topic_size": min(self.lda_model.topic_count_quality[count]["topic_sizes"].values(), default=np.nan),
                "lda_max_topic_size": max(self.lda_model.topic_count_quality[count]["topic_sizes"].values(), default=np.nan),
                "bertopic_min_topic_size": min(bertopic_quality[count]["topic_sizes"].values(), default=np.nan),
                "bertopic_max_topic_size": max(bertopic_quality[count]["topic_sizes"].values(), default=np.nan),
            })

        comparison_df = pd.DataFrame(comparison_rows)

        comparison_df.to_csv(
            self.output_dir / "coherence_comparison.csv",
            index=False
        )
        size_rows = [
            {"model": name, "num_topics": count, "topic_id": topic_id,
             "review_count": size}
            for name, qualities in (("LDA", self.lda_model.topic_count_quality),
                                    ("BERTopic", bertopic_quality))
            for count, quality in qualities.items()
            for topic_id, size in quality["topic_sizes"].items()
        ]
        pd.DataFrame(size_rows).to_csv(
            self.output_dir / "topic_count_sizes.csv", index=False
        )

        self.coherence_comparison = comparison_df

        print("\nCoherence comparison:")
        print(comparison_df.to_string(index=False))

        # Select the best score independently for each model.
        valid_lda_scores = {
            count: score
            for count, score in lda_scores.items()
            if score is not None and np.isfinite(score)
        }

        valid_bertopic_scores = {
            count: score
            for count, score in bertopic_scores.items()
            if score is not None and np.isfinite(score)
        }

        for label, scores in (("LDA", valid_lda_scores), ("BERTopic", valid_bertopic_scores)):
            if scores:
                best = max(scores, key=scores.get)
                print(f"Highest {label} coherence: {best} topics ({scores[best]:.4f}); "
                      "consider diversity and topic sizes too.")
            else:
                print(f"No finite {label} coherence scores; inspect the keyword audits.")

        return comparison_df

    def train_lda(
        self,
        num_topics: int = 10
    ) -> Tuple[LDATopicModel, pd.DataFrame]:
        """Train the final LDA model."""
        print("\n" + "=" * 80)
        print("STEP 3: TRAINING LDA MODEL (Classical Stream)")
        print("=" * 80)

        if self.df is None:
            raise ValueError(
                "Data not preprocessed. Call preprocess_data() first."
            )

        if (num_topics in self.lda_model.candidate_models
                and self._sweep_evaluation_corpus is self.evaluation_corpus
                and self.lda_model._prepared_reviews == self.df["tokens"].tolist()
                and self.lda_model.candidate_config == (
                    self.lda_model.random_state, self.lda_model.workers, 10
                )):
            self.lda_model.model = self.lda_model.candidate_models[num_topics]
            self.lda_model.training_passes = self.lda_model.candidate_passes
            self.lda_coherence = self.lda_model.coherence_scores[num_topics]
            self.lda_model.coherence_audit = self.lda_model.coherence_audits[num_topics]
            print(f"Reusing LDA sweep candidate with {num_topics} topics.")
        else:
            self.lda_model.train(self.df["tokens"].tolist(), num_topics=num_topics)
            self.lda_coherence = self.lda_model.calculate_coherence(self.evaluation_corpus)
        self.lda_model.coherence_audit.to_csv(
            self.output_dir / "lda_coherence_audit.csv", index=False
        )

        self.lda_topics = self.lda_model.get_topics(num_words=10)

        print(f"\nFinal LDA coherence: {self.lda_coherence:.4f}")
        print("\nTop 3 topics from LDA:")

        for topic in self.lda_topics[:3]:
            print(f"\n  Topic {topic['topic_id']}:")

            for word, weight in topic["terms"][:5]:
                print(f"    {word}: {weight:.4f}")

        return self.lda_model, self.lda_topics

    def train_bertopic(
        self,
        num_topics: int = 10
    ) -> Tuple[BERTopicModel, Dict]:
        """Train the final BERTopic model."""
        print("\n" + "=" * 80)
        print("STEP 4: TRAINING BERTOPIC MODEL (Contextual Stream)")
        print("=" * 80)

        if self.df is None:
            raise ValueError(
                "Data not preprocessed. Call preprocess_data() first."
            )

        texts = self.df["text_cleaned"].tolist()

        signature = (tuple(texts), self.bertopic_model.random_state,
                     self.bertopic_model.embedding_model_name, self.bertopic_model.embedding_revision,
                     self.bertopic_model.language)
        reused_candidate = (num_topics in self._bertopic_candidates
                and self._sweep_evaluation_corpus is self.evaluation_corpus
                and self._bertopic_candidate_signature == signature)
        if reused_candidate:
            self.bertopic_model.model = self._bertopic_candidates[num_topics]
            self.bertopic_model.training_num_topics = num_topics
            print(f"Reusing BERTopic sweep candidate with {num_topics} topics.")
        else:
            self.bertopic_model.train(texts, num_topics=num_topics)

        # Compare representations on the same fitted clusters and corpus.
        self.bertopic_model.model.update_topics(
            texts, vectorizer_model=CountVectorizer()
        )
        before_topics = self.bertopic_model.get_topics(top_n=10)
        before_score = self.bertopic_model.calculate_coherence(
            self.evaluation_corpus, label="BERTopic before representation filtering"
        )
        before_audit = self.bertopic_model.coherence_audit.copy()
        before_audit.to_csv(
            self.output_dir / "bertopic_before_coherence_audit.csv", index=False
        )
        self.bertopic_model.model.update_topics(
            texts, vectorizer_model=CountVectorizer(
                stop_words="english", ngram_range=(1, 2)
            )
        )
        self.bertopic_topics = self.bertopic_model.get_topics(top_n=10)
        if (reused_candidate
                and self.bertopic_topics == self._bertopic_candidate_evaluations[num_topics][2]):
            self.bertopic_coherence, audit, _ = self._bertopic_candidate_evaluations[num_topics]
            self.bertopic_model.coherence_audit = audit.copy()
            self.evaluation_corpus.report_audit(
                "BERTopic after representation filtering (reused)", audit
            )
        else:
            self.bertopic_coherence = self.bertopic_model.calculate_coherence(
                self.evaluation_corpus, label="BERTopic after representation filtering"
            )
        after_audit = self.bertopic_model.coherence_audit.copy()
        after_audit.to_csv(
            self.output_dir / "bertopic_coherence_audit.csv", index=False
        )

        comparison = []
        for representation, topics, score, audit in (
            ("before_stopword_filter_unigrams", before_topics, before_score, before_audit),
            ("after_stopword_filter_unigrams_bigrams", self.bertopic_topics,
             self.bertopic_coherence, after_audit),
        ):
            by_topic = audit.set_index("topic_id")
            for topic_id, terms in topics.items():
                topic_audit = by_topic.loc[topic_id]
                comparison.append({"representation": representation, "topic_id": topic_id,
                                   "keywords": ", ".join(word for word, _ in terms),
                                   "overall_coherence": score,
                                   "topic_coherence": topic_audit["coherence"],
                                   "retained_count": topic_audit["retained_count"],
                                   "excluded_keywords": topic_audit["excluded_keywords"],
                                   "topic_included": topic_audit["included"],
                                   "exclusion_reason": topic_audit["exclusion_reason"]})
        pd.DataFrame(comparison).to_csv(
            self.output_dir / "bertopic_representation_comparison.csv", index=False
        )

        print(
            f"\nFinal BERTopic coherence: "
            f"{self.bertopic_coherence:.4f}"
        )

        print("\nTop 3 topics from BERTopic:")

        for topic_id, terms in sorted(
            self.bertopic_topics.items()
        )[:3]:
            print(f"\n  Topic {topic_id}:")

            for word, weight in terms[:5]:
                print(f"    {word}: {weight:.4f}")

        return self.bertopic_model, self.bertopic_topics

    def analyze_sentiment_lda(self) -> pd.DataFrame:
        """Analyze sentiment for LDA topics."""
        print("\n" + "=" * 80)
        print("STEP 5: SENTIMENT ANALYSIS - LDA")
        print("=" * 80)

        if self.lda_model.model is None:
            raise ValueError(
                "LDA model not trained. Call train_lda() first."
            )

        soft_dist = self.lda_model.get_review_topic_distribution(
            self.df
        )
        soft_dist.to_csv(self.output_dir / "lda_soft_topic_distribution.csv", index=False)
        soft_sentiment = AspectSentimentAnalyzer.compute_aspect_sentiment_distribution(soft_dist)
        soft_sentiment.to_csv(self.output_dir / "lda_soft_aspect_sentiment.csv", index=False)
        topic_dist = AspectSentimentAnalyzer.dominant_assignments(soft_dist)

        topic_dist.to_csv(
            self.output_dir / "lda_topic_distribution.csv",
            index=False
        )

        aspect_sentiment = (
            AspectSentimentAnalyzer.compute_aspect_sentiment_distribution(
                topic_dist
            )
        )

        aspect_sentiment.to_csv(
            self.output_dir / "lda_aspect_sentiment.csv",
            index=False
        )

        negative_drivers = (
            AspectSentimentAnalyzer.identify_negative_drivers(
                topic_dist,
                aspect_sentiment,
                topic_keywords={
                    topic["topic_id"]: topic["terms"]
                    for topic in self.lda_topics
                },
                threshold_stars=2
            )
        )

        self._save_association_tables("lda", negative_drivers)

        # Calculate the percentage of all one-star reviews
        # associated with each LDA topic.
        one_star_percentages = (
            AspectSentimentAnalyzer.calculate_one_star_aspect_percentages(
                topic_dist
            )
        )

        one_star_percentages.to_csv(
            self.output_dir / "lda_one_star_aspect_percentages.csv",
            index=False
        )

        print("\nTop 5 sample negative-rating associations (LDA; inspect intervals):")
        print(
            negative_drivers.head()[
                ["topic_id", "keywords", "negative_rate_difference", "avg_rating"]
            ]
        )

        self.lda_sentiment = {
            "aspect_sentiment": aspect_sentiment,
            "negative_drivers": negative_drivers,
            "one_star_percentages": one_star_percentages,
            "topic_distribution": topic_dist,
            "soft_topic_distribution": soft_dist
        }

        return aspect_sentiment

    def analyze_sentiment_bertopic(self) -> pd.DataFrame:
        """Analyze sentiment for BERTopic topics."""
        print("\n" + "=" * 80)
        print("STEP 6: SENTIMENT ANALYSIS - BERTOPIC")
        print("=" * 80)

        if self.bertopic_model.model is None:
            raise ValueError(
                "BERTopic model not trained. Call train_bertopic() first."
            )

        topic_dist = self.bertopic_model.get_review_topic_distribution(
            self.df
        )
        topic_dist = AspectSentimentAnalyzer.dominant_assignments(topic_dist)

        topic_dist.to_csv(
            self.output_dir / "bertopic_topic_distribution.csv",
            index=False
        )

        aspect_sentiment = (
            AspectSentimentAnalyzer.compute_aspect_sentiment_distribution(
                topic_dist
            )
        )

        aspect_sentiment.to_csv(
            self.output_dir / "bertopic_aspect_sentiment.csv",
            index=False
        )

        negative_drivers = (
            AspectSentimentAnalyzer.identify_negative_drivers(
                topic_dist,
                aspect_sentiment,
                topic_keywords=self.bertopic_topics,
                threshold_stars=2
            )
        )

        self._save_association_tables("bertopic", negative_drivers)

        # Calculate the percentage of all one-star reviews
        # associated with each BERTopic topic.
        one_star_percentages = (
            AspectSentimentAnalyzer.calculate_one_star_aspect_percentages(
                topic_dist
            )
        )

        one_star_percentages.to_csv(
            self.output_dir / "bertopic_one_star_aspect_percentages.csv",
            index=False
        )

        print("\nTop 5 sample negative-rating associations (BERTopic; inspect intervals):")
        print(
            negative_drivers.head()[
                ["topic_id", "keywords", "negative_rate_difference", "avg_rating"]
            ]
        )

        self.bertopic_sentiment = {
            "aspect_sentiment": aspect_sentiment,
            "negative_drivers": negative_drivers,
            "one_star_percentages": one_star_percentages,
            "topic_distribution": topic_dist
        }

        return aspect_sentiment

    def _save_association_tables(self, model, associations):
        """Export separate point-estimate and prevalence rankings."""
        associations.to_csv(self.output_dir / f"{model}_rating_associations.csv", index=False)
        # Preserve the historical filename, with the corrected classification.
        associations.to_csv(self.output_dir / f"{model}_negative_drivers.csv", index=False)
        associations.loc[associations["point_estimate_positive"] == True].to_csv(
            self.output_dir / f"{model}_positive_associations.csv", index=False
        )
        associations.sort_values(
            ["pct_negative_reviews", "topic_id"], ascending=[False, True], na_position="last"
        ).to_csv(self.output_dir / f"{model}_negative_review_prevalence.csv", index=False)

    def evaluate_and_compare(self) -> Dict:
        """Compare LDA and BERTopic results."""
        print("\n" + "=" * 80)
        print("STEP 7: EVALUATION AND COMPARISON")
        print("=" * 80)

        if (
            self.lda_sentiment is None
            or self.bertopic_sentiment is None
        ):
            raise ValueError(
                "Both models must be trained and analyzed. "
                "Call the analyze_sentiment methods first."
            )

        cohort_mean = ModelEvaluator.validate_rating_cohorts(
            self.lda_sentiment["topic_distribution"],
            self.bertopic_sentiment["topic_distribution"], self.df.index
        )
        rating_summaries = {}
        for name, sentiment in (("lda", self.lda_sentiment), ("bertopic", self.bertopic_sentiment)):
            rating_summaries[name] = ModelEvaluator.rating_summary(sentiment["aspect_sentiment"])
            if (rating_summaries[name]["review_count"] != len(self.df)
                    or not np.isclose(rating_summaries[name]["review_weighted_mean_rating"],
                                      cohort_mean, rtol=0, atol=1e-10)):
                raise ValueError(f"{name} weighted topic ratings do not match the analysis cohort.")

        results = {
            "lda": {
                "aspect_sentiment": self.lda_sentiment["aspect_sentiment"],
                "negative_drivers": self.lda_sentiment["negative_drivers"],
                "one_star_percentages": (
                    self.lda_sentiment["one_star_percentages"]
                ),
                "dataset_stats": (
                    AmazonReviewsDataLoader.get_review_statistics(
                        self.df
                    )
                ),
                "optimal_topics": len(self.lda_topics),
                "best_coherence": self.lda_coherence,
                "coherence_comparison": self.coherence_comparison
            },
            "bertopic": {
                "aspect_sentiment": (
                    self.bertopic_sentiment["aspect_sentiment"]
                ),
                "negative_drivers": (
                    self.bertopic_sentiment["negative_drivers"]
                ),
                "one_star_percentages": (
                    self.bertopic_sentiment["one_star_percentages"]
                ),
                "num_topics": len(self.bertopic_topics),
                "best_coherence": self.bertopic_coherence
            }
        }
        lda_topics = {topic["topic_id"]: topic["terms"] for topic in self.lda_topics}
        quality = {}
        for name, topics, sentiment in (
            ("lda", lda_topics, self.lda_sentiment),
            ("bertopic", self.bertopic_topics, self.bertopic_sentiment),
        ):
            quality[name] = ModelEvaluator.topic_quality(topics, sentiment["topic_distribution"])
            results[name]["topic_quality"] = quality[name]
        with (self.output_dir / "topic_quality.json").open("w", encoding="utf-8") as file:
            json.dump(quality, file, indent=2)

        worksheet_paths = [self.output_dir / f"human_worksheet_{i}.csv" for i in (1, 2)]
        key_path = self.output_dir / "human_blinding_key.csv"
        if any(path.exists() for path in [*worksheet_paths, key_path]):
            raise FileExistsError(
                "Human evaluation files already exist; use a new output directory "
                "to avoid overwriting annotations or their blinding key."
            )
        lda_representatives = self.lda_sentiment["soft_topic_distribution"].copy()
        topic_columns = [column for column in lda_representatives.columns
                         if column.startswith("topic_")]
        lda_representatives[topic_columns] *= self.lda_sentiment["topic_distribution"][topic_columns]
        worksheet, key = ModelEvaluator.blind_worksheets(
            self.lda_topics, self.bertopic_topics,
            lda_representatives,
            self.bertopic_sentiment["topic_distribution"],
        )
        for path in worksheet_paths:
            worksheet.to_csv(path, index=False)
        key.to_csv(key_path, index=False)

        stability = self.measure_stability()
        stability.to_csv(self.output_dir / "topic_stability.csv", index=False)
        for name in ("lda", "bertopic"):
            results[name]["stability"] = stability.loc[
                stability["model"] == name, "matched_jaccard"
            ].mean()
            results[name]["assignment_ari"] = stability.loc[
                stability["model"] == name, "assignment_ari"
            ].mean()

        topic_rows = []
        representatives = []
        negative_representatives = []
        for name, topics, sentiment, rep_dist in (
            ("lda", lda_topics, self.lda_sentiment, lda_representatives),
            ("bertopic", self.bertopic_topics, self.bertopic_sentiment,
             self.bertopic_sentiment["topic_distribution"]),
        ):
            associations = sentiment["negative_drivers"].set_index("topic_id")
            for topic_id, terms in topics.items():
                row = {"model": name, "topic_id": topic_id,
                       "keywords": ", ".join(term[0] for term in terms if term[0]),
                       "topic_type": "unreviewed",
                       "review_count": quality[name]["topic_sizes"][topic_id]}
                if topic_id in associations.index:
                    row.update(associations.loc[topic_id].to_dict())
                    row["keywords"] = ", ".join(term[0] for term in terms if term[0])
                topic_rows.append(row)
            representatives.append(ModelEvaluator.build_topic_inspection_worksheet(
                name, topics, rep_dist
            ))
            negative_representatives.append(ModelEvaluator.build_topic_inspection_worksheet(
                name, topics, rep_dist.loc[rep_dist["rating"].isin([1, 2])]
            ))
        pd.DataFrame(topic_rows).to_csv(self.output_dir / "topic_summary.csv", index=False)
        pd.concat(representatives, ignore_index=True).to_csv(
            self.output_dir / "representative_reviews.csv", index=False
        )
        pd.concat(negative_representatives, ignore_index=True).to_csv(
            self.output_dir / "representative_negative_reviews.csv", index=False
        )
        pd.DataFrame([
            {"comparison_mode": getattr(self, "selection", {}).get("mode", "unspecified"),
             "analyzed_review_count": len(self.df),
             "excluded_empty_lda_bow": getattr(self, "analysis_cohort", {}).get("excluded_empty_lda_bow"),
             "model": name, "topic_count": len(topics),
             "coherence": results[name]["best_coherence"],
             "descriptor_diversity": quality[name]["diversity"],
             "word_diversity": quality[name]["word_diversity"],
             "descriptor_count": quality[name]["descriptor_count"],
             "redundant_pairs": len(quality[name]["redundant_pairs"]),
             "min_topic_size": min(quality[name]["topic_sizes"].values()),
             "max_topic_size": max(quality[name]["topic_sizes"].values()),
             **rating_summaries[name],
             "human_evaluation_status": "awaiting_independent_assessments",
             "cohort_sha256": hashlib.sha256(self.df[["text", "rating"]].to_json(
                 orient="records", force_ascii=False
             ).encode("utf-8")).hexdigest(),
             "mean_matched_jaccard": results[name]["stability"],
             "mean_assignment_ari": results[name]["assignment_ari"]}
            for name, topics in (("lda", lda_topics), ("bertopic", self.bertopic_topics))
        ]).to_csv(self.output_dir / "comparison_summary.csv", index=False)

        # Save the one-star aspect comparison in one file.
        lda_one_star = (
            self.lda_sentiment["one_star_percentages"]
            .assign(model="LDA")
        )

        bert_one_star = (
            self.bertopic_sentiment["one_star_percentages"]
            .assign(model="BERTopic")
        )

        one_star_comparison = pd.concat(
            [lda_one_star, bert_one_star],
            ignore_index=True
        )

        one_star_comparison.to_csv(
            self.output_dir / "one_star_aspect_comparison.csv",
            index=False
        )

        report = ModelEvaluator.create_summary_report(
            results["lda"],
            results["bertopic"]
        )
        report = (
            f"Comparison configuration: {getattr(self, 'selection', {})}\n"
            f"Common analysis cohort: {getattr(self, 'analysis_cohort', 'not recorded')}\n\n"
            "Human evaluation: awaiting independent assessments.\n\n"
            + report
        )
        policy_path = self.output_dir / "topic_count_policy_comparison.csv"
        if policy_path.exists():
            report += ("\nTOPIC-COUNT POLICY SENSITIVITY (not a human aspect assessment)\n"
                       + pd.read_csv(policy_path).to_string(index=False) + "\n")

        report_path = self.output_dir / "COMPARISON_REPORT.txt"

        with open(report_path, "w", encoding="utf-8") as file:
            file.write(report)

        print(report)

        return results

    def save_experiment_manifest(self):
        """Record the input identity and the actual configuration of this run."""
        root = Path(__file__).resolve().parent
        provenance = git_provenance(root, getattr(self, "experiment_output_dir", self.output_dir))
        packages = ("numpy", "pandas", "scikit-learn", "scipy", "gensim", "nltk",
                    "bertopic", "sentence-transformers", "umap-learn", "torch",
                    "transformers", "kagglehub", "matplotlib", "seaborn", "openpyxl")
        versions = {}
        for package in packages:
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = "not installed"
        sample = self.df[["text", "rating"]].to_json(
            orient="records", force_ascii=False
        ).encode("utf-8")
        manifest = {
            **provenance,
            "output_directory": str(self.output_dir.resolve()),
            "source_sha256": {
                name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                for name in ("pipeline.py", "data_loader.py", "preprocessing.py",
                             "lda_model.py", "bertopic_model.py", "evaluation.py",
                             "sentiment_analysis.py", "real_reviews.py", "requirements.txt")
            },
            "python": platform.python_version(), "dependencies": versions,
            "dataset": self.dataset_selection,
            "analysis_cohort": getattr(self, "analysis_cohort", None),
            "ordered_sample_sha256": hashlib.sha256(sample).hexdigest(),
            "review_count": len(self.df),
            "rating_counts": self.df["rating"].value_counts().sort_index().to_dict(),
            "preprocessing": {
                "lda_stopwords": sorted(self.preprocessor.stop_words),
                "lda_negation": "standalone tokens; no inferred scope",
                "lda_lemmatization": "nouns then verbs",
                "bertopic": "light HTML/URL and whitespace normalization",
            },
            "selection": self.selection,
            "models": {
                "lda": {"num_topics": self.lda_model.model.num_topics,
                        "random_state": self.lda_model.random_state,
                        "workers": self.lda_model.workers,
                        "passes": self.lda_model.training_passes,
                        "minimum_probability": 0.0, "per_word_topics": True,
                        "dictionary": {"no_below": 2, "no_above": 0.95,
                                       "keep_n": 100000}},
                "bertopic": {"num_topics_requested": self.bertopic_model.training_num_topics,
                             "random_state": self.bertopic_model.random_state,
                             "embedding_model": self.bertopic_model.embedding_model_name,
                             "embedding_revision": self.bertopic_model.embedding_revision,
                             "embedding_device": str(self.bertopic_model._sentence_model.device),
                             "language": self.bertopic_model.language,
                             "umap": {
                                 name: getattr(self.bertopic_model.model.umap_model, name)
                                 for name in ("n_neighbors", "n_components", "min_dist", "metric")
                             },
                             "kmeans_n_init": self.bertopic_model.model.hdbscan_model.n_init,
                             "vectorizer_stop_words": self.bertopic_model.model.vectorizer_model.stop_words,
                             "vectorizer_ngram_range": self.bertopic_model.model.vectorizer_model.ngram_range},
            },
            "evaluation": {"coherence": "u_mass", "top_n": 10,
                           "corpus": "surface english-stopword unigrams/bigrams plus LDA tokens",
                           "keyword_eligibility": "at least two distinct in-vocabulary terms per topic",
                           "stability_seeds": [42, 43, 44],
                           "assignment_stability": "adjusted Rand index",
                           "negative_rating_max": 2,
                           "human_evaluation_status": "awaiting_independent_assessments"},
        }
        manifest["experiment_configuration_schema_version"] = 2
        manifest["experiment_configuration_sha256"] = experiment_configuration_id(manifest)
        with (self.output_dir / "experiment_manifest.json").open("w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)

    def measure_stability(self, seeds=(42, 43, 44)):
        """Retrain at fixed topic counts; compare all seed pairs by matched keywords."""
        if len(set(seeds)) < 2 or len(set(seeds)) != len(seeds):
            raise ValueError("At least two distinct seeds are required.")
        texts = self.df["text_cleaned"].tolist()
        tokens = self.df["tokens"].tolist()
        runs = {"lda": {}, "bertopic": {}}
        assignments = {"lda": {}, "bertopic": {}}
        cache = getattr(self, "_stability_cache", {})
        self._stability_cache = cache
        for seed in seeds:
            lda_key = ("lda", seed, len(self.lda_topics), id(self.evaluation_corpus),
                       self.lda_model.workers, self.lda_model.training_passes)
            if lda_key in cache:
                runs["lda"][seed], assignments["lda"][seed] = cache[lda_key]
            elif seed == self.lda_model.random_state:
                lda = self.lda_topics
                lda_dist = self.lda_sentiment["topic_distribution"]
            else:
                model = LDATopicModel(workers=self.lda_model.workers, random_state=seed)
                model.dictionary = self.lda_model.dictionary
                model.id2word = self.lda_model.id2word
                model.corpus = self.lda_model.corpus
                model._prepared_reviews = self.lda_model._prepared_reviews
                model.train(tokens, num_topics=len(self.lda_topics),
                            passes=self.lda_model.training_passes)
                lda = model.get_topics(num_words=10)
                lda_dist = AspectSentimentAnalyzer.dominant_assignments(
                    model.get_review_topic_distribution(self.df)
                )
            if lda_key not in cache:
                runs["lda"][seed] = {topic["topic_id"]: topic["terms"] for topic in lda}
                columns = sorted(c for c in lda_dist if c.startswith("topic_"))
                assignments["lda"][seed] = lda_dist[columns].to_numpy().argmax(axis=1)
                cache[lda_key] = (runs["lda"][seed], assignments["lda"][seed])
            bert_key = ("bertopic", seed, self.bertopic_model.training_num_topics,
                        id(self.evaluation_corpus), self.bertopic_model.embedding_model_name,
                        self.bertopic_model.embedding_revision, self.bertopic_model.language)
            if bert_key in cache:
                runs["bertopic"][seed], assignments["bertopic"][seed] = cache[bert_key]
                continue
            if seed == self.bertopic_model.random_state:
                bert = self.bertopic_topics
                bert_assignment = self.bertopic_model.model.topics_
            else:
                model = BERTopicModel(
                    embedding_model=self.bertopic_model.embedding_model_name,
                    language=self.bertopic_model.language, random_state=seed,
                    embedding_revision=self.bertopic_model.embedding_revision,
                )
                model.embeddings = self.bertopic_model.embeddings
                model.embedding_texts = self.bertopic_model.embedding_texts
                model._sentence_model = self.bertopic_model._sentence_model
                model.train(texts, num_topics=self.bertopic_model.training_num_topics)
                model.model.update_topics(
                    texts, vectorizer_model=CountVectorizer(
                        stop_words="english", ngram_range=(1, 2)
                    )
                )
                bert = model.get_topics(top_n=10)
                bert_assignment = model.model.topics_
            runs["bertopic"][seed] = bert
            assignments["bertopic"][seed] = bert_assignment
            cache[bert_key] = (bert, bert_assignment)
        return pd.DataFrame([
            {"model": name, "seed_1": first, "seed_2": second,
             "matched_jaccard": ModelEvaluator.topic_stability(
                 models[first], models[second]
             ),
             "assignment_ari": adjusted_rand_score(assignments[name][first],
                                                   assignments[name][second])}
            for name, models in runs.items()
            for first, second in combinations(seeds, 2)
        ])

    def generate_visualizations(self):
        """Generate comparison visualizations."""
        print("\n" + "=" * 80)
        print("STEP 8: GENERATING VISUALIZATIONS")
        print("=" * 80)

        if (
            self.lda_sentiment is None
            or self.bertopic_sentiment is None
        ):
            raise ValueError(
                "Both models must be analyzed first."
            )

        fig = ModelEvaluator.visualize_comparison(
            self.lda_sentiment["aspect_sentiment"],
            self.bertopic_sentiment["aspect_sentiment"]
        )

        fig.savefig(
            self.output_dir / "comparison_sentiment.png",
            dpi=150,
            bbox_inches="tight"
        )
        plt.close(fig)

        print("Saved comparison visualization")

        fig_lda = AspectSentimentAnalyzer.visualize_negative_drivers(
            self.lda_sentiment["negative_drivers"],
            title="LDA - Negative Rating Associations"
        )

        fig_lda.savefig(
            self.output_dir / "lda_negative_drivers.png",
            dpi=150,
            bbox_inches="tight"
        )
        plt.close(fig_lda)

        fig_bert = AspectSentimentAnalyzer.visualize_negative_drivers(
            self.bertopic_sentiment["negative_drivers"],
            title="BERTopic - Negative Rating Associations"
        )

        fig_bert.savefig(
            self.output_dir / "bertopic_negative_drivers.png",
            dpi=150,
            bbox_inches="tight"
        )
        plt.close(fig_bert)

        print("Saved negative-rating association visualizations")

    def run_full_pipeline(
        self,
        filepath: str = None,
        use_demo: Optional[bool] = None,
        num_topics: Optional[int] = None,
        nrows: int = None,
        sample_per_rating: int = None,
        optimize_lda: bool = False,
        lda_num_topics: Optional[int] = None,
        bertopic_num_topics: Optional[int] = None,
        selection_mode: str = "independent",
        matched_topic_count: Optional[int] = None,
        alternative_min_topic_size: int = 2,
        prepared_data: Optional[PreparedReviews] = None,
    ):
        """
        Run the complete pipeline end-to-end.

        By default, use the provided CSV, or demo data if no path is given.
        Set use_demo explicitly to override this selection.

        With optimize_lda, use multi-metric selection unless explicitly overridden.
        num_topics overrides both models; model-specific overrides take precedence.
        matched_topic_count optionally adds a separate matched-count analysis.
        prepared_data uses a raw sample selected during a shared source scan.
        """
        if use_demo is None:
            use_demo = not bool(filepath)
        input_configuration = (
            str(Path(filepath).resolve()) if filepath else None,
            use_demo, nrows, sample_per_rating,
        )

        existing_human_files = [
            self.output_dir / f"human_worksheet_{i}.csv" for i in (1, 2)
        ] + [self.output_dir / "human_blinding_key.csv"]
        if any(path.exists() for path in existing_human_files):
            raise FileExistsError(
                "Human evaluation files already exist; use a new output directory "
                "to preserve annotations and their key."
            )
        if matched_topic_count is not None:
            if not isinstance(matched_topic_count, int) or matched_topic_count < 2:
                raise ValueError("matched_topic_count must be an integer of at least 2.")
            matched_dir = self.output_dir / f"matched_{matched_topic_count}"
            if any((matched_dir / name).exists() for name in (
                "human_worksheet_1.csv", "human_worksheet_2.csv", "human_blinding_key.csv"
            )):
                raise FileExistsError("Matched human evaluation files already exist; use a new output directory.")

        try:
            if prepared_data is None:
                self.load_data(
                    filepath=filepath,
                    use_demo=use_demo,
                    nrows=nrows,
                    sample_per_rating=sample_per_rating
                )
            else:
                self._restore_prepared_reviews(prepared_data, input_configuration)
            self.preprocess_data()
            if selection_mode not in {"independent", "matched"}:
                raise ValueError("selection_mode must be 'independent' or 'matched'.")

            # Step 3: Sweep and select, unless explicit topic counts override it.
            if optimize_lda:
                comparison = self.compare_topic_counts()
                ModelEvaluator.compare_topic_count_policies(
                    comparison, mode=selection_mode, min_topic_size=alternative_min_topic_size
                ).to_csv(self.output_dir / "topic_count_policy_comparison.csv", index=False)
                _, threshold_rankings = ModelEvaluator.select_topic_counts(
                    comparison, mode=selection_mode, models=(), policy="size_threshold",
                    min_topic_size=alternative_min_topic_size
                )
                threshold_rankings.to_csv(
                    self.output_dir / "topic_count_threshold_selection.csv", index=False
                )
                explicit_lda = lda_num_topics if lda_num_topics is not None else num_topics
                explicit_bert = bertopic_num_topics if bertopic_num_topics is not None else num_topics
                if selection_mode == "matched":
                    if explicit_lda is None:
                        explicit_lda = explicit_bert
                    if explicit_bert is None:
                        explicit_bert = explicit_lda
                required_models = tuple(name for name, value in (
                    ("lda", explicit_lda), ("bertopic", explicit_bert)
                ) if value is None)
                selected, rankings = ModelEvaluator.select_topic_counts(
                    comparison, selection_mode, models=required_models
                )
                rankings.to_csv(self.output_dir / "topic_count_selection.csv", index=False)
                lda_topic_count = explicit_lda if explicit_lda is not None else selected["lda"]
                bertopic_topic_count = explicit_bert if explicit_bert is not None else selected["bertopic"]
            else:
                lda_topic_count = lda_num_topics if lda_num_topics is not None else (num_topics if num_topics is not None else 10)
                bertopic_topic_count = bertopic_num_topics if bertopic_num_topics is not None else (num_topics if num_topics is not None else 10)
                if selection_mode == "matched" and num_topics is None:
                    if lda_num_topics is None:
                        lda_topic_count = bertopic_topic_count
                    if bertopic_num_topics is None:
                        bertopic_topic_count = lda_topic_count
            if selection_mode == "matched" and lda_topic_count != bertopic_topic_count:
                raise ValueError("Matched comparison requires the same topic count for both models.")
            if any(not isinstance(count, int) or count < 2
                   for count in (lda_topic_count, bertopic_topic_count)):
                raise ValueError("Selected topic counts must be integers of at least 2.")
            self.selection = {"mode": selection_mode, "lda": lda_topic_count,
                              "bertopic": bertopic_topic_count,
                              "sweep": optimize_lda,
                              "shared_override": num_topics,
                              "lda_override": lda_num_topics,
                              "bertopic_override": bertopic_num_topics,
                              "method": "multi_metric_with_optional_overrides" if optimize_lda else "explicit_or_default",
                              "count_sources": {
                                  "lda": ("explicit" if lda_num_topics is not None or num_topics is not None
                                          or (selection_mode == "matched" and bertopic_num_topics is not None)
                                          else "sweep" if optimize_lda else "default"),
                                  "bertopic": ("explicit" if bertopic_num_topics is not None or num_topics is not None
                                               or (selection_mode == "matched" and lda_num_topics is not None)
                                               else "sweep" if optimize_lda else "default"),
                              },
                              "policy": {
                                  "eligibility": "finite coherence, diversity and minimum size; actual topic count equals requested; minimum size > 0",
                                  "metrics": {"coherence": 1 / 3, "descriptor_diversity": 1 / 3,
                                              "minimum_topic_size": 1 / 3},
                                  "ranking": "ascending percentile ranks; average ranks for metric ties",
                                  "matched": "rank jointly eligible candidates per model; average model scores equally",
                                  "tie_break": "smaller requested topic count",
                                  "overrides": "model-specific overrides shared; explicit counts bypass selection",
                              }}
            if optimize_lda:
                self.selection["alternative_policy"] = {
                    "policy": "size_threshold", "min_topic_size": alternative_min_topic_size,
                    "weights": {"coherence": 0.5, "descriptor_diversity": 0.5},
                    "tie_break": "smaller requested topic count",
                    "purpose": "sensitivity analysis only; does not change final selection",
                }
                details = {}
                for model, count in (("lda", lda_topic_count), ("bertopic", bertopic_topic_count)):
                    columns = [
                        f"{model}_coherence", f"{model}_diversity", f"{model}_min_topic_size",
                        f"{model}_coherence_percentile_rank", f"{model}_diversity_percentile_rank",
                        f"{model}_min_topic_size_percentile_rank", f"{model}_selection_score",
                    ]

                    def describe(row):
                        if row.empty:
                            return None
                        row = row.iloc[0]
                        return {
                            "num_topics": int(row["num_topics"]),
                            "eligible": bool(row[f"{model}_eligible"]),
                            "eligibility_reason": row[f"{model}_eligibility_reason"],
                            **{column: float(row[column]) if np.isfinite(row[column]) else None
                               for column in columns},
                        }

                    candidates = rankings.loc[rankings[f"{model}_eligible"]]
                    leader = candidates.sort_values(
                        [f"{model}_coherence", "num_topics"], ascending=[False, True]
                    ).head(1)
                    details[model] = {
                        "selected": describe(rankings.loc[rankings["num_topics"] == count]),
                        "highest_coherence_eligible": describe(leader),
                    }
                self.selection["metric_comparison"] = details
            with (self.output_dir / "topic_count_selection_policy.json").open("w", encoding="utf-8") as file:
                json.dump(self.selection, file, indent=2)
            print(f"Final topic counts: LDA={lda_topic_count}, BERTopic={bertopic_topic_count}")

            # Step 4: Train final models.
            self.train_lda(num_topics=lda_topic_count)

            self.train_bertopic(
                num_topics=bertopic_topic_count
            )

            # Step 5-6: Analyze sentiment.
            self.analyze_sentiment_lda()
            self.analyze_sentiment_bertopic()

            # Step 7: Evaluate and compare.
            self.evaluate_and_compare()

            # Step 8: Generate visualizations.
            self.generate_visualizations()
            self.save_experiment_manifest()
            if matched_topic_count is not None:
                self._run_matched_comparison(matched_topic_count)

            print("\n" + "=" * 80)
            print("PIPELINE COMPLETE!")
            print(f"Results saved to: {self.output_dir}")
            print("=" * 80)

        except Exception as e:
            print(f"\nError during pipeline execution: {e}")

            import traceback
            traceback.print_exc()

            raise

    def _run_matched_comparison(self, count):
        """Evaluate both models at an explicitly matched count in a separate directory."""
        if count > len(self.df):
            raise ValueError("matched_topic_count exceeds the analysis cohort size.")
        root = self.output_dir
        attributes = ("lda_topics", "lda_coherence", "bertopic_topics", "bertopic_coherence",
                      "lda_sentiment", "bertopic_sentiment", "selection")
        previous = {name: getattr(self, name) for name in attributes}
        lda_state = (self.lda_model.model, self.lda_model.training_passes, self.lda_model.coherence_audit)
        bert_state = (self.bertopic_model.model, self.bertopic_model.training_num_topics,
                      self.bertopic_model.coherence_audit)
        self.output_dir = root / f"matched_{count}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.selection = {
                "mode": "matched", "lda": count, "bertopic": count,
                "method": "explicit_matched_comparison", "matched_topic_count": count,
                "count_sources": {"lda": "explicit_matched_comparison",
                                  "bertopic": "explicit_matched_comparison"},
                "source_comparison": {
                    "mode": previous["selection"]["mode"],
                    "lda": previous["selection"]["lda"],
                    "bertopic": previous["selection"]["bertopic"],
                },
            }
            with (self.output_dir / "topic_count_selection_policy.json").open("w", encoding="utf-8") as file:
                json.dump(self.selection, file, indent=2)
            self.train_lda(num_topics=count)
            self.train_bertopic(num_topics=count)
            self.analyze_sentiment_lda()
            self.analyze_sentiment_bertopic()
            self.matched_results = self.evaluate_and_compare()
            self.generate_visualizations()
            self.save_experiment_manifest()
            comparison = pd.concat([
                pd.read_csv(root / "comparison_summary.csv"),
                pd.read_csv(self.output_dir / "comparison_summary.csv"),
            ], ignore_index=True)
            comparison.to_csv(root / "independent_matched_summary.csv", index=False)
            association_frames = []
            for directory, mode in ((root, previous["selection"]["mode"]),
                                    (self.output_dir, "matched")):
                for model in ("lda", "bertopic"):
                    frame = pd.read_csv(directory / f"{model}_rating_associations.csv")
                    frame["comparison_mode"] = mode
                    frame["model"] = model
                    frame["topic_count"] = (previous["selection"][model]
                                            if directory == root else count)
                    association_frames.append(frame)
            associations = pd.concat(association_frames, ignore_index=True)
            associations.to_csv(root / "independent_matched_associations.csv", index=False)
            with (root / "COMPARISON_REPORT.txt").open("a", encoding="utf-8") as file:
                file.write("\nPRIMARY AND MATCHED COMPARISONS\n"
                           + comparison.to_string(index=False)
                           + "\n\nTOPIC ASSOCIATIONS BY COMPARISON (not causal)\n"
                           + associations[[
                               "comparison_mode", "model", "topic_count", "topic_id", "keywords",
                               "association_class", "negative_rate_difference", "difference_ci_lower",
                               "difference_ci_upper", "review_count", "topic_prevalence"
                           ]].to_string(index=False) + "\n")
        finally:
            self.output_dir = root
            for name, value in previous.items():
                setattr(self, name, value)
            (self.lda_model.model, self.lda_model.training_passes,
             self.lda_model.coherence_audit) = lda_state
            (self.bertopic_model.model, self.bertopic_model.training_num_topics,
             self.bertopic_model.coherence_audit) = bert_state


if __name__ == "__main__":
    pipeline = AspectSentimentPipeline(output_dir="results")

    # Run with demo data.
    pipeline.run_full_pipeline(
        use_demo=True,
        num_topics=5,
        optimize_lda=False
    )

    # Or use a real dataset (adjust the path):
    #
    # pipeline.run_full_pipeline(
    #     filepath="path/to/amazon_reviews.csv",
    #     num_topics=10,
    #     sample_per_rating=500,
    #     optimize_lda=True
    # )
