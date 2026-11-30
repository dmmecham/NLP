
"""
Main pipeline orchestrator.
Runs complete end-to-end analysis with both LDA and BERTopic.
"""

from typing import Dict, Optional, Tuple
from pathlib import Path
import json
from itertools import combinations

import numpy as np
import pandas as pd

from preprocessing import TextPreprocessor
from lda_model import LDATopicModel
from bertopic_model import BERTopicModel
from sentiment_analysis import AspectSentimentAnalyzer
from data_loader import AmazonReviewsDataLoader
from evaluation import ModelEvaluator, SharedCoherenceCorpus
from sklearn.feature_extraction.text import CountVectorizer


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
        elif filepath:
            print(f"Loading reviews from {filepath}...")
            if sample_per_rating:
                if nrows is not None:
                    raise ValueError("Full-file sampling cannot be combined with nrows.")
                self.df, manifest = AmazonReviewsDataLoader.sample_complete_file(
                    filepath, samples_per_rating=sample_per_rating
                )
                self.output_dir.mkdir(parents=True, exist_ok=True)
                with (self.output_dir / "dataset_manifest.json").open("w", encoding="utf-8") as file:
                    json.dump(manifest, file, indent=2)
            else:
                self.df = AmazonReviewsDataLoader.load_from_csv(filepath, nrows=nrows)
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
        self.evaluation_corpus = SharedCoherenceCorpus(
            self.df["text_cleaned"].tolist(), self.df["tokens"].tolist()
        )

        print("Sample preprocessed review:")
        idx = 0
        print(f"  Original: {self.df.iloc[idx]['text'][:100]}...")
        print(f"  Tokens: {self.df.iloc[idx]['tokens']}")
        print(
            f"  Cleaned: "
            f"{self.df.iloc[idx]['text_cleaned'][:100]}..."
        )

        return self.df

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
        for count, audit in self.lda_model.coherence_audits.items():
            audit.to_csv(self.output_dir / f"lda_coherence_audit_{count}.csv", index=False)

        # Evaluate BERTopic across the same topic counts.
        print("\nEvaluating BERTopic topic counts...")

        bertopic_scores = {}
        bertopic_quality = {}

        # Generate embeddings once; train() will reuse them for
        # each subsequent topic count.
        self.bertopic_model.generate_embeddings(texts)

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
            topics = self.bertopic_model.get_topics(top_n=10)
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

        self.lda_model.train(
            self.df["tokens"].tolist(),
            num_topics=num_topics
        )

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

        self.bertopic_model.train(
            texts,
            num_topics=num_topics
        )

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
        self.bertopic_coherence = self.bertopic_model.calculate_coherence(
            self.evaluation_corpus, label="BERTopic after representation filtering"
        )
        after_audit = self.bertopic_model.coherence_audit.copy()
        after_audit.to_csv(
            self.output_dir / "bertopic_coherence_audit.csv", index=False
        )

        self.bertopic_topics = self.bertopic_model.get_topics(
            top_n=10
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

        negative_drivers.to_csv(
            self.output_dir / "lda_negative_drivers.csv",
            index=False
        )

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

        print("\nTop 5 negative drivers (LDA):")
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

        negative_drivers.to_csv(
            self.output_dir / "bertopic_negative_drivers.csv",
            index=False
        )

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

        print("\nTop 5 negative drivers (BERTopic):")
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

        report_path = self.output_dir / "COMPARISON_REPORT.txt"

        with open(report_path, "w", encoding="utf-8") as file:
            file.write(report)

        print(report)

        return results

    def measure_stability(self, seeds=(42, 43, 44)):
        """Retrain at fixed topic counts; compare all seed pairs by matched keywords."""
        if len(set(seeds)) < 2 or len(set(seeds)) != len(seeds):
            raise ValueError("At least two distinct seeds are required.")
        texts = self.df["text_cleaned"].tolist()
        tokens = self.df["tokens"].tolist()
        runs = {"lda": {}, "bertopic": {}}
        for seed in seeds:
            if seed == self.lda_model.random_state:
                lda = self.lda_topics
            else:
                model = LDATopicModel(workers=1, random_state=seed)
                model.train(tokens, num_topics=len(self.lda_topics))
                lda = model.get_topics(num_words=10)
            runs["lda"][seed] = {topic["topic_id"]: topic["terms"] for topic in lda}
            if seed == self.bertopic_model.random_state:
                bert = self.bertopic_topics
            else:
                model = BERTopicModel(
                    embedding_model=self.bertopic_model.embedding_model_name,
                    language=self.bertopic_model.language, random_state=seed,
                )
                model.embeddings = self.bertopic_model.embeddings
                model.embedding_texts = self.bertopic_model.embedding_texts
                model._sentence_model = self.bertopic_model._sentence_model
                model.train(texts, num_topics=len(self.bertopic_topics))
                bert = model.get_topics(top_n=10)
            runs["bertopic"][seed] = bert
        return pd.DataFrame([
            {"model": name, "seed_1": first, "seed_2": second,
             "matched_jaccard": ModelEvaluator.topic_stability(
                 models[first], models[second]
             )}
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

        fig_bert = AspectSentimentAnalyzer.visualize_negative_drivers(
            self.bertopic_sentiment["negative_drivers"],
            title="BERTopic - Negative Rating Associations"
        )

        fig_bert.savefig(
            self.output_dir / "bertopic_negative_drivers.png",
            dpi=150,
            bbox_inches="tight"
        )

        print("Saved negative drivers visualizations")

    def run_full_pipeline(
        self,
        filepath: str = None,
        use_demo: Optional[bool] = None,
        num_topics: int = 10,
        nrows: int = None,
        sample_per_rating: int = None,
        optimize_lda: bool = False
    ):
        """
        Run the complete pipeline end-to-end.

        By default, use the provided CSV, or demo data if no path is given.
        Set use_demo explicitly to override this selection.

        If optimize_lda is True, run an exploratory coherence sweep;
        the final models still use num_topics.
        """
        if use_demo is None:
            use_demo = not bool(filepath)

        existing_human_files = [
            self.output_dir / f"human_worksheet_{i}.csv" for i in (1, 2)
        ] + [self.output_dir / "human_blinding_key.csv"]
        if any(path.exists() for path in existing_human_files):
            raise FileExistsError(
                "Human evaluation files already exist; use a new output directory "
                "to preserve annotations and their key."
            )

        try:
            # Step 1: Load data.
            self.load_data(
                filepath=filepath,
                use_demo=use_demo,
                nrows=nrows,
                sample_per_rating=sample_per_rating
            )

            # Step 2: Preprocess data.
            self.preprocess_data()

            # Step 3: Optionally produce an exploratory coherence sweep.
            if optimize_lda:
                self.compare_topic_counts()
                print("Coherence sweep is exploratory; final topic count remains "
                      "fixed for quality and human assessment.")
            lda_topic_count = num_topics
            bertopic_topic_count = num_topics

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

            print("\n" + "=" * 80)
            print("PIPELINE COMPLETE!")
            print(f"Results saved to: {self.output_dir}")
            print("=" * 80)

        except Exception as e:
            print(f"\nError during pipeline execution: {e}")

            import traceback
            traceback.print_exc()

            raise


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
