import unittest
import tempfile
import shutil
import json
import hashlib
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.backend import BaseEmbedder
from sentence_transformers import SentenceTransformer, models

from bertopic_model import BERTopicModel
from lda_model import LDATopicModel
from pipeline import AspectSentimentPipeline
from evaluation import ModelEvaluator, SharedCoherenceCorpus


TEXTS = [
    "battery power charger",
    "battery charging power",
    "battery charger power",
    "screen display glass",
    "screen glass display",
    "display screen glass",
]
EMBEDDINGS = np.array([
    [0.0, 0.0],
    [0.1, 0.0],
    [0.0, 0.1],
    [5.0, 5.0],
    [5.1, 5.0],
    [5.0, 5.1],
])


class TestEmbedder(BaseEmbedder):
    def embed(self, documents, verbose=False):
        return np.array([
            EMBEDDINGS[TEXTS.index(document)] if document in TEXTS else [1.0, 1.0]
            for document in documents
        ])


class IdentityReducer:
    def fit(self, embeddings, y=None):
        return self

    def transform(self, embeddings):
        return embeddings


class BERTopicModelTest(unittest.TestCase):
    def test_seed_stability_is_label_invariant_and_reuses_configuration(self):
        pipeline = AspectSentimentPipeline.__new__(AspectSentimentPipeline)
        pipeline.df = pd.DataFrame({"tokens": [["a"], ["a"], ["b"], ["b"]],
                                   "text_cleaned": ["a", "a", "b", "b"]})
        pipeline.evaluation_corpus = object()
        pipeline.lda_model = Mock(random_state=42, workers=1, training_passes=10)
        pipeline.lda_model._prepared_reviews = pipeline.df["tokens"].tolist()
        pipeline.lda_topics = [
            {"topic_id": 0, "terms": [("battery", 1)]},
            {"topic_id": 1, "terms": [("screen", 1)]},
        ]
        base = pd.DataFrame({"topic_0": [1, 1, 0, 0], "topic_1": [0, 0, 1, 1]})
        swapped = pd.DataFrame({"topic_0": [0, 0, 1, 1], "topic_1": [1, 1, 0, 0]})
        pipeline.lda_sentiment = {"topic_distribution": base}
        pipeline.bertopic_model = Mock(random_state=42, training_num_topics=2,
                                       embedding_model_name="model", language="english",
                                       embedding_revision="a" * 40)
        pipeline.bertopic_model.model.topics_ = [0, 0, 1, 1]
        pipeline.bertopic_topics = {0: [("battery", 1)], 1: [("screen", 1)]}
        other_lda = Mock()
        other_lda.get_topics.return_value = [
            {"topic_id": 0, "terms": [("screen", 1)]},
            {"topic_id": 1, "terms": [("battery", 1)]},
        ]
        other_lda.get_review_topic_distribution.return_value = swapped
        other_bert = Mock()
        other_bert.model.topics_ = [1, 1, 0, 0]
        other_bert.get_topics.return_value = {1: [("battery", 1)], 0: [("screen", 1)]}
        with patch("pipeline.LDATopicModel", return_value=other_lda), patch(
            "pipeline.BERTopicModel", return_value=other_bert
        ) as constructor:
            result = pipeline.measure_stability(seeds=(42, 43))
            second = pipeline.measure_stability(seeds=(42, 43))
        constructor.assert_called_once_with(embedding_model="model", language="english",
                                            random_state=43, embedding_revision="a" * 40)
        self.assertTrue((result["matched_jaccard"] == 1).all())
        self.assertTrue((result["assignment_ari"] == 1).all())
        pd.testing.assert_frame_equal(result, second)
        other_lda.train.assert_called_once_with(pipeline.df["tokens"].tolist(), num_topics=2, passes=10)
        self.assertIs(other_lda.dictionary, pipeline.lda_model.dictionary)
        other_bert.train.assert_called_once()
        pipeline._stability_cache = {}
        other_lda.get_review_topic_distribution.return_value = pd.DataFrame({
            "topic_0": [0, 0, 1, 0], "topic_1": [1, 1, 0, 1]
        })
        with patch("pipeline.LDATopicModel", return_value=other_lda), patch(
            "pipeline.BERTopicModel", return_value=other_bert
        ):
            changed = pipeline.measure_stability(seeds=(42, 43)).set_index("model")
        self.assertAlmostEqual(changed.loc["lda", "assignment_ari"], 0)
        self.assertEqual(changed.loc["lda", "matched_jaccard"], 1)

    def test_topic_count_sweep_exports_quality_and_sizes(self):
        texts = TEXTS * 3
        with tempfile.TemporaryDirectory() as directory:
            pipeline = AspectSentimentPipeline.__new__(AspectSentimentPipeline)
            pipeline.output_dir = Path(directory)
            pipeline.df = pd.DataFrame({
                "text_cleaned": texts, "tokens": [text.split() for text in texts],
            })
            pipeline.evaluation_corpus = SharedCoherenceCorpus(texts)
            pipeline.lda_model = LDATopicModel()
            pipeline.bertopic_model = BERTopicModel()
            pipeline.bertopic_model._sentence_model = TestEmbedder()

            def create_bertopic(**kwargs):
                kwargs["embedding_model"] = TestEmbedder()
                kwargs["umap_model"] = IdentityReducer()
                return BERTopic(**kwargs)

            def set_embeddings(input_texts):
                pipeline.bertopic_model.embeddings = np.tile(EMBEDDINGS, (3, 1))
                pipeline.bertopic_model.embedding_texts = input_texts

            with patch("bertopic_model.BERTopic", side_effect=create_bertopic), patch.object(
                pipeline.bertopic_model, "generate_embeddings", side_effect=set_embeddings
            ):
                comparison = pipeline.compare_topic_counts(topic_range=[2, 3])
                lda_candidate = pipeline.lda_model.candidate_models[2]
                bert_candidate = pipeline._bertopic_candidates[3]
                with patch.object(pipeline.lda_model, "train", side_effect=AssertionError("retrained")), \
                        patch.object(pipeline.bertopic_model, "train", side_effect=AssertionError("retrained")):
                    pipeline.train_lda(num_topics=2)
                    pipeline.train_bertopic(num_topics=3)
                self.assertIs(pipeline.lda_model.model, lda_candidate)
                self.assertIs(pipeline.bertopic_model.model, bert_candidate)
                lda_dist = pipeline.lda_model.get_review_topic_distribution(pipeline.df)
                from sentiment_analysis import AspectSentimentAnalyzer
                lda_hard = AspectSentimentAnalyzer.dominant_assignments(lda_dist)
                self.assertEqual(
                    [int(lda_hard[f"topic_{i}"].sum()) for i in range(2)],
                    [pipeline.lda_model.topic_count_quality[2]["topic_sizes"][i] for i in range(2)],
                )
            self.assertEqual(comparison["num_topics"].tolist(), [2, 3])
            self.assertTrue({"lda_diversity", "bertopic_diversity",
                             "lda_min_topic_size", "bertopic_max_topic_size"}
                            <= set(comparison.columns))
            sizes = pd.read_csv(Path(directory) / "topic_count_sizes.csv")
            for _, group in sizes.groupby(["model", "num_topics"]):
                self.assertEqual(group["review_count"].sum(), len(texts))
            self.assertTrue((Path(directory) / "lda_coherence_audit_2.csv").exists())
            self.assertTrue((Path(directory) / "bertopic_coherence_audit_3.csv").exists())

    def test_pipeline_evaluation_with_real_models_and_local_embeddings(self):
        texts = TEXTS * 3
        with tempfile.TemporaryDirectory() as directory:
            pipeline = AspectSentimentPipeline.__new__(AspectSentimentPipeline)
            pipeline.output_dir = Path(directory)
            input_texts = texts + ["rareword"]
            pipeline.df = pd.DataFrame({
                "text": input_texts, "text_cleaned": input_texts,
                "tokens": [text.split() for text in input_texts],
                "rating": [1, 2, 1, 4, 5, 5] * 3 + [1],
            })
            pipeline.lda_model = LDATopicModel()
            pipeline.bertopic_model = BERTopicModel()
            pipeline.preprocessor = Mock()
            pipeline.preprocessor.process_reviews_df.return_value = pipeline.df.copy()
            pipeline.preprocess_data()
            self.assertEqual(pipeline.analysis_cohort["excluded_empty_lda_bow"], 1)
            self.assertEqual(len(pipeline.df), len(texts))
            pipeline.coherence_comparison = None
            pipeline._bertopic_candidates = {}
            pipeline._bertopic_candidate_signature = None
            pipeline.selection = {"mode": "independent", "lda": 3, "bertopic": 2}
            pipeline.bertopic_model.embeddings = np.tile(EMBEDDINGS, (3, 1))
            pipeline.bertopic_model.embedding_texts = texts
            pipeline.bertopic_model._sentence_model = TestEmbedder()

            def create_bertopic(**kwargs):
                kwargs["embedding_model"] = TestEmbedder()
                kwargs["umap_model"] = IdentityReducer()
                return BERTopic(**kwargs)

            with patch("bertopic_model.BERTopic", side_effect=create_bertopic):
                pipeline.compare_topic_counts(topic_range=[2, 3])
                pipeline.train_lda(num_topics=3)
                pipeline.train_bertopic(num_topics=2)
                pipeline.analyze_sentiment_lda()
                pipeline.analyze_sentiment_bertopic()
                results = pipeline.evaluate_and_compare()
                original_lda = pipeline.lda_model.model
                original_bert = pipeline.bertopic_model.model
                with patch.object(pipeline, "generate_visualizations"), patch.object(
                    pipeline, "save_experiment_manifest"
                ), patch.object(pipeline.lda_model, "train", side_effect=AssertionError("retrained")), \
                        patch.object(pipeline.bertopic_model, "train", side_effect=AssertionError("retrained")):
                    pipeline._run_matched_comparison(2)
                self.assertIs(pipeline.lda_model.model, original_lda)
                self.assertIs(pipeline.bertopic_model.model, original_bert)
                self.assertEqual(pipeline.selection["mode"], "independent")
                combined = pd.read_csv(Path(directory) / "independent_matched_summary.csv")
                self.assertEqual(combined["topic_count"].tolist(), [3, 2, 2, 2])
                self.assertEqual(combined["comparison_mode"].tolist(),
                                 ["independent", "independent", "matched", "matched"])
                self.assertTrue((Path(directory) / "matched_2" / "topic_stability.csv").is_file())
                self.assertTrue((Path(directory) / "matched_2" / "human_worksheet_1.csv").is_file())
                self.assertTrue((Path(directory) / "matched_2" / "lda_rating_associations.csv").is_file())
                self.assertIn("PRIMARY AND MATCHED COMPARISONS",
                              (Path(directory) / "COMPARISON_REPORT.txt").read_text())
                original_associations = pd.read_csv(Path(directory) / "lda_rating_associations.csv")
                worksheet_paths = [Path(directory) / f"human_worksheet_{i}.csv" for i in (1, 2)]
                sheets = [pd.read_csv(path) for path in worksheet_paths]
                for sheet in sheets:
                    for criterion in ("coherence", "interpretability", "aspect_relevance", "redundancy"):
                        sheet[f"score_{criterion}"] = 4
                    sheet["topic_type"] = "product_category;product_feature"
                first_id, missing_id = sheets[0]["blind_id"].drop_duplicates().iloc[:2]
                sheets[1].loc[sheets[1]["blind_id"] == first_id, "topic_type"] = "product_category"
                sheets[1].loc[sheets[1]["blind_id"] == missing_id, "score_aspect_relevance"] = np.nan
                for path, sheet in zip(worksheet_paths, sheets):
                    sheet.to_csv(path, index=False)
                ModelEvaluator.save_human_evaluation(*worksheet_paths, directory)
                with self.assertRaisesRegex(ValueError, "complete every assessment"):
                    ModelEvaluator.save_human_evaluation(
                        *worksheet_paths, directory, key_path=Path(directory) / "human_blinding_key.csv"
                    )
                ModelEvaluator.save_human_evaluation(
                    *worksheet_paths, directory, key_path=Path(directory) / "human_blinding_key.csv",
                    allow_incomplete=True
                )
                status = json.loads((Path(directory) / "human_evaluation_status.json").read_text())
                self.assertEqual(status["status"], "partial")
                self.assertTrue(status["unblinded"])
                self.assertEqual(status["worksheet_sha256"]["researcher_1"],
                                 hashlib.sha256(worksheet_paths[0].read_bytes()).hexdigest())
                sheets[1].loc[sheets[1]["blind_id"] == missing_id, "score_aspect_relevance"] = 4
                sheets[1].to_csv(worksheet_paths[1], index=False)
                ModelEvaluator.save_human_evaluation(
                    *worksheet_paths, directory, key_path=Path(directory) / "human_blinding_key.csv"
                )
                enriched = pd.read_csv(Path(directory) / "lda_rating_associations_human.csv")
                pd.testing.assert_frame_equal(
                    enriched[original_associations.columns], original_associations, check_dtype=False
                )
                self.assertIn("topic_type_researcher_1", enriched)
                negative = pd.read_csv(Path(directory) / "representative_negative_reviews_human.csv")
                self.assertTrue(negative["rating"].dropna().isin([1, 2]).all())
                self.assertIn("human_type_status", negative)
                types = pd.read_csv(Path(directory) / "human_topic_type_distribution.csv")
                self.assertEqual(set(types["model"]), {"lda", "bertopic"})
                self.assertTrue((types.loc[types["topic_type"] == "product_category", "topic_count"]
                                 == types.loc[types["topic_type"] == "product_category", "classified_topics"]).all())
                self.assertTrue((Path(directory) / "COMPARISON_REPORT_HUMAN.txt").is_file())
                with tempfile.TemporaryDirectory() as old_directory:
                    old = Path(old_directory)
                    for name in ("topic_summary.csv", "representative_reviews.csv", "COMPARISON_REPORT.txt",
                                 "lda_rating_associations.csv", "bertopic_rating_associations.csv",
                                 "lda_topic_distribution.csv", "bertopic_topic_distribution.csv",
                                 "lda_soft_topic_distribution.csv"):
                        shutil.copyfile(Path(directory) / name, old / name)
                    ModelEvaluator.save_human_evaluation(
                        *worksheet_paths, old, key_path=Path(directory) / "human_blinding_key.csv",
                        analysis_dir=old
                    )
                    restored = pd.read_csv(old / "representative_negative_reviews_human.csv")
                    self.assertTrue(restored["rating"].dropna().isin([1, 2]).all())
                    self.assertEqual(len(restored), len(negative))
            stability = pd.read_csv(Path(directory) / "topic_stability.csv")
            self.assertEqual(len(stability), 6)
            self.assertTrue(stability["assignment_ari"].between(-1, 1).all())
            self.assertTrue((stability.loc[stability["model"] == "bertopic",
                                           "assignment_ari"] == 1).all())
            self.assertTrue((Path(directory) / "human_worksheet_1.csv").is_file())
            comparison = pd.read_csv(Path(directory) / "bertopic_representation_comparison.csv")
            self.assertEqual(set(comparison["representation"]), {
                "before_stopword_filter_unigrams",
                "after_stopword_filter_unigrams_bigrams",
            })
            self.assertTrue({"retained_count", "excluded_keywords", "topic_included",
                             "topic_coherence"} <= set(comparison.columns))
            for name in ("lda", "bertopic"):
                distribution = results[name]["topic_quality"]["topic_sizes"]
                self.assertEqual(sum(distribution.values()), len(texts))

    def test_representation_removes_stopwords_but_keeps_phrases(self):
        texts = ["the battery life is good", "the battery life is long",
                 "the screen quality is good", "the screen quality is sharp"]
        model = BERTopicModel()
        model.embeddings = EMBEDDINGS[:4]
        model.embedding_texts = texts
        model._sentence_model = TestEmbedder()

        def create_bertopic(**kwargs):
            kwargs["embedding_model"] = TestEmbedder()
            kwargs["umap_model"] = IdentityReducer()
            return BERTopic(**kwargs)

        with patch("bertopic_model.BERTopic", side_effect=create_bertopic):
            model.train(texts, num_topics=2)
        vectorizer = model.model.vectorizer_model
        features = set(vectorizer.get_feature_names_out())
        self.assertNotIn("the", features)
        self.assertNotIn("is", features)
        self.assertIn("battery life", features)
        self.assertIn("screen quality", features)

    def test_embedding_model_device_and_reuse(self):
        for cuda_available, expected_device in ((True, "cuda"), (False, None)):
            with self.subTest(cuda_available=cuda_available):
                sentence_model = Mock()
                sentence_model.device = expected_device or "cpu"
                sentence_model.encode.return_value = EMBEDDINGS
                topic_model = Mock()
                topic_model.fit_transform.return_value = ([0] * len(TEXTS), None)

                with patch(
                    "bertopic_model.torch.cuda.is_available",
                    return_value=cuda_available
                ), patch(
                    "bertopic_model.SentenceTransformer",
                    return_value=sentence_model
                ) as constructor, patch(
                    "bertopic_model.BERTopic", return_value=topic_model
                ) as bertopic:
                    model = BERTopicModel()
                    model.generate_embeddings(TEXTS)
                    model.train(TEXTS, num_topics=2)
                    model.train(TEXTS, num_topics=2)

                constructor.assert_called_once_with(
                    "all-MiniLM-L6-v2", device=expected_device,
                    revision=model.embedding_revision
                )
                sentence_model.encode.assert_called_once_with(
                    TEXTS, show_progress_bar=True
                )
                self.assertEqual(bertopic.call_count, 2)
                for call in bertopic.call_args_list:
                    self.assertIs(call.kwargs["embedding_model"], sentence_model)

    def test_sentence_transformer_is_used_for_later_predictions(self):
        encoder = SentenceTransformer(
            modules=[models.BoW(vocab=[
                "battery", "power", "charger", "charging",
                "screen", "display", "glass"
            ])],
            device="cpu"
        )

        def create_bertopic(**kwargs):
            kwargs["umap_model"] = IdentityReducer()
            return BERTopic(**kwargs)

        with patch(
            "bertopic_model.torch.cuda.is_available", return_value=False
        ), patch(
            "bertopic_model.SentenceTransformer", return_value=encoder
        ), patch("bertopic_model.BERTopic", side_effect=create_bertopic):
            model = BERTopicModel()
            topics, _ = model.train(TEXTS, num_topics=2)
            for text, topic in zip(TEXTS, topics):
                self.assertEqual(model.get_document_topics(text), {topic: 1.0})

    def test_kmeans_training_and_topic_assignments(self):
        model = BERTopicModel()
        model.embeddings = EMBEDDINGS
        model.embedding_texts = TEXTS
        model._sentence_model = TestEmbedder()

        def create_bertopic(**kwargs):
            kwargs["embedding_model"] = TestEmbedder()
            kwargs["umap_model"] = IdentityReducer()
            return BERTopic(**kwargs)

        with patch("bertopic_model.BERTopic", side_effect=create_bertopic):
            topics, probabilities = model.train(TEXTS, num_topics=2)

        self.assertIsNone(probabilities)
        self.assertEqual(len(set(topics)), 2)
        self.assertEqual(model.get_document_topics(TEXTS[0]), {topics[0]: 1.0})

        reviews = pd.DataFrame({"text_cleaned": TEXTS, "rating": [1, 2, 3, 4, 5, 5]})
        distribution = model.get_review_topic_distribution(reviews)
        self.assertEqual(set(distribution.columns), {"topic_0", "topic_1", "review_id", "rating"})
        self.assertEqual(distribution[["topic_0", "topic_1"]].sum(axis=1).tolist(), [1.0] * len(TEXTS))
        for index, topic in enumerate(topics):
            self.assertEqual(distribution.loc[index, f"topic_{topic}"], 1.0)
        self.assertEqual(distribution["rating"].tolist(), reviews["rating"].tolist())
        with patch.object(model.model, "transform", side_effect=AssertionError("unexpected prediction")):
            training_distribution = model.get_review_topic_distribution(reviews)
        self.assertEqual(training_distribution[["topic_0", "topic_1"]].values.argmax(axis=1).tolist(), topics)

    def test_outliers_and_noncontiguous_topics(self):
        model = BERTopicModel()
        model.model = Mock()
        model.model.topics_ = [-1, 0, 2]
        model.model.transform.return_value = ([-1, 0, 2], None)
        reviews = pd.DataFrame({"text_cleaned": ["a", "b", "c"], "rating": [1, 2, 3]})

        distribution = model.get_review_topic_distribution(reviews)
        self.assertEqual(distribution["topic_0"].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(distribution["topic_2"].tolist(), [0.0, 0.0, 1.0])

        model.model.transform.return_value = ([-1], None)
        self.assertEqual(model.get_document_topics("a"), {})

    def test_existing_assignment_strengths_are_preserved(self):
        model = BERTopicModel()
        model.model = Mock()
        model.model.topics_ = [0, 1]
        model.model.transform.return_value = ([1], np.array([0.75]))

        self.assertEqual(model.get_document_topics("a"), {1: 0.75})
        reviews = pd.DataFrame({"text_cleaned": ["a"], "rating": [4]})
        distribution = model.get_review_topic_distribution(reviews)
        self.assertEqual(distribution.loc[0, "topic_0"], 0.0)
        self.assertEqual(distribution.loc[0, "topic_1"], 0.75)


if __name__ == "__main__":
    unittest.main()
