import unittest
import tempfile
import math
import json
from pathlib import Path
from unittest.mock import Mock

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evaluation import ModelEvaluator, SharedCoherenceCorpus
from lda_model import LDATopicModel
from bertopic_model import BERTopicModel
from sentiment_analysis import AspectSentimentAnalyzer


class ModelEvaluatorTest(unittest.TestCase):
    def test_rebuilding_lda_corpus_invalidates_sweep_candidates(self):
        model = LDATopicModel()
        model.candidate_models[2] = object()
        model.create_dictionary_and_corpus(
            [["battery", "screen"], ["battery", "charger"], ["screen", "charger"]]
        )
        self.assertEqual(model.candidate_models, {})

    def test_selection_uses_all_metrics_and_supports_matched_counts(self):
        table = pd.DataFrame({
            "num_topics": [5, 7, 9],
            "lda_coherence": [-.8, -1., -.5],
            "lda_diversity": [.4, .9, .2],
            "lda_min_topic_size": [10, 20, 1],
            "lda_actual_topics": [5, 7, 9],
            "bertopic_coherence": [-.5, -.8, -1.],
            "bertopic_diversity": [.9, .4, .2],
            "bertopic_min_topic_size": [20, 10, 1],
            "bertopic_actual_topics": [5, 7, 9],
        })
        selected, ranked = ModelEvaluator.select_topic_counts(table)
        self.assertEqual(selected, {"lda": 7, "bertopic": 5})
        self.assertTrue(ranked["lda_eligible"].all())
        self.assertIn("lda_coherence_percentile_rank", ranked)
        row = ranked.set_index("num_topics").loc[7]
        self.assertAlmostEqual(row["lda_selection_score"], (
            row["lda_coherence_percentile_rank"] + row["lda_diversity_percentile_rank"]
            + row["lda_min_topic_size_percentile_rank"]) / 3)
        matched, matched_ranks = ModelEvaluator.select_topic_counts(table, mode="matched")
        self.assertEqual(matched["lda"], matched["bertopic"])
        self.assertIn("joint_score", matched_ranks)
        unmatched = table.copy()
        unmatched.loc[0, "bertopic_min_topic_size"] = 0
        _, audited = ModelEvaluator.select_topic_counts(unmatched, mode="matched")
        self.assertEqual(audited.loc[0, "lda_eligibility_reason"], "ineligible_other_model")
        table["lda_min_topic_size"] = 0
        with self.assertRaisesRegex(ValueError, "No eligible"):
            ModelEvaluator.select_topic_counts(table)
        selected, _ = ModelEvaluator.select_topic_counts(table, models=("bertopic",))
        self.assertEqual(selected["bertopic"], 5)
        _, audit = ModelEvaluator.select_topic_counts(table, models=())
        self.assertTrue(audit["lda_eligibility_reason"].str.contains("empty_topic").all())

    def test_threshold_policy_changes_selection_without_changing_default(self):
        table = pd.DataFrame({
            "num_topics": [5, 7],
            "lda_coherence": [-.8, -.7], "lda_diversity": [.9, .9],
            "lda_min_topic_size": [100, 30], "lda_actual_topics": [5, 7],
            "bertopic_coherence": [-.8, -.7], "bertopic_diversity": [.9, .9],
            "bertopic_min_topic_size": [100, 30], "bertopic_actual_topics": [5, 7],
        })
        self.assertEqual(ModelEvaluator.select_topic_counts(table)[0], {"lda": 5, "bertopic": 5})
        selected, _ = ModelEvaluator.select_topic_counts(table, policy="size_threshold", min_topic_size=2)
        self.assertEqual(selected, {"lda": 7, "bertopic": 7})
        comparison = ModelEvaluator.compare_topic_count_policies(table, mode="matched", min_topic_size=50)
        alternative = comparison[comparison["policy"] == "size_threshold"]
        self.assertEqual(alternative["selected_topics"].tolist(), [5, 5])
        self.assertTrue((alternative["human_aspect_relevance"] == "not_evaluated").all())
        comparison = ModelEvaluator.compare_topic_count_policies(table, min_topic_size=200)
        self.assertTrue((comparison[comparison.policy == "size_threshold"].status == "no_eligible_candidate").all())

    def test_weighted_rating_comparison_and_exact_cohort_validation(self):
        lda = pd.DataFrame({"review_id": [1, 2, 3, 4], "rating": [1, 1, 1, 5],
                            "topic_0": [1, 1, 1, 0], "topic_1": [0, 0, 0, 1]})
        bert = lda.assign(topic_0=[1, 0, 1, 0], topic_1=[0, 1, 0, 1])
        self.assertEqual(ModelEvaluator.validate_rating_cohorts(lda, bert, [1, 2, 3, 4]), 2)
        first = ModelEvaluator.rating_summary(AspectSentimentAnalyzer.compute_aspect_sentiment_distribution(lda))
        second = ModelEvaluator.rating_summary(AspectSentimentAnalyzer.compute_aspect_sentiment_distribution(bert))
        self.assertEqual(first["unweighted_topic_mean_rating"], 3)
        self.assertEqual(second["unweighted_topic_mean_rating"], 2)
        self.assertEqual(first["review_weighted_mean_rating"], second["review_weighted_mean_rating"])
        mismatched = bert.copy()
        mismatched["rating"] = [5, 1, 1, 1]
        with self.assertRaisesRegex(ValueError, "cohorts or ratings differ"):
            ModelEvaluator.validate_rating_cohorts(lda, mismatched)

    def test_umass_known_frequencies_and_ineligible_topic_diagnostics(self):
        corpus = SharedCoherenceCorpus([
            "battery screen", "battery", "battery screen", "screen"
        ])
        score, audit = corpus.evaluate({0: ["battery", "screen"]})
        self.assertAlmostEqual(score, math.log(2 / 3), places=9)
        self.assertEqual(audit.loc[0, "retained_count"], 2)

        score, audit = corpus.evaluate({
            0: ["the", "is", "battery"],
            1: ["battery", "screen"],
        })
        self.assertTrue(pd.isna(score))
        self.assertEqual(audit.loc[0, "excluded_keywords"], ["the", "is"])
        self.assertFalse(audit.loc[0, "included"])
        self.assertIn("fewer than two", audit.loc[0, "exclusion_reason"])
        self.assertTrue(audit.loc[1, "included"])

    def test_common_corpus_includes_normalized_negation_for_both_models(self):
        corpus = SharedCoherenceCorpus(
            ["battery does not work", "battery works"],
            [["battery", "not", "work"], ["battery", "work"]],
        )
        self.assertIn("not", corpus.dictionary.token2id)
        score, audit = corpus.evaluate({0: ["battery", "not"]})
        self.assertTrue(math.isfinite(score))
        self.assertEqual(audit.loc[0, "excluded_count"], 0)

    def test_shared_coherence_and_keyword_audit(self):
        corpus = SharedCoherenceCorpus(["battery life is good", "battery life lasts", "screen is good"])
        lda = LDATopicModel()
        lda.model = Mock()
        lda.model.show_topics.return_value = [(0, [("battery", .5), ("life", .3), ("missing", .2)])]
        lda.corpus = []
        lda.dictionary = corpus.dictionary
        bert = BERTopicModel()
        bert.model = Mock()
        bert.model.topics_ = [0]
        bert.model.get_topic.return_value = [("battery", .5), ("life", .3), ("missing", .2)]
        self.assertAlmostEqual(lda.calculate_coherence(corpus), bert.calculate_coherence(corpus))
        pd.testing.assert_frame_equal(lda.coherence_audit, bert.coherence_audit)
        row = lda.coherence_audit.iloc[0]
        self.assertEqual(row["retained_count"], 2)
        self.assertEqual(row["excluded_keywords"], ["missing"])
        self.assertIn("battery life", corpus.dictionary.token2id)
        lda.model.show_topics.return_value = [(0, [("the", .5), ("battery", .3)])]
        bert.model.get_topic.return_value = [("the", .5), ("battery", .3)]
        self.assertTrue(pd.isna(lda.calculate_coherence(corpus)))
        self.assertTrue(pd.isna(bert.calculate_coherence(corpus)))
        pd.testing.assert_frame_equal(lda.coherence_audit, bert.coherence_audit)
        score, audit = corpus.evaluate({0: [("battery", 1), ("missing", 1)], 1: []})
        self.assertTrue(pd.isna(score))
        self.assertEqual(audit["included"].tolist(), [False, False])

    def test_hard_assignments_and_negative_rate_difference(self):
        frame = pd.DataFrame({"topic_0": [.9, .8, .1, .2],
                              "topic_1": [.1, .2, .9, .8],
                              "rating": [1, 2, 1, 5]})
        hard = AspectSentimentAnalyzer.dominant_assignments(frame)
        self.assertEqual(hard[["topic_0", "topic_1"]].sum(axis=1).tolist(), [1] * 4)
        stats = AspectSentimentAnalyzer.compute_aspect_sentiment_distribution(hard)
        drivers = AspectSentimentAnalyzer.identify_negative_drivers(hard, stats)
        first = drivers.set_index("topic_id").loc[0]
        self.assertEqual(first["p_negative_given_topic"], 1)
        self.assertEqual(first["p_negative_given_not_topic"], .5)
        self.assertEqual(first["negative_rate_difference"], .5)
        self.assertEqual(first["association_class"], "uncertain")
        self.assertFalse(first["is_negative_association"])
        self.assertTrue(first["point_estimate_positive"])
        self.assertLess(first["difference_ci_lower"], .5)
        self.assertGreater(first["difference_ci_upper"], .5)
        self.assertEqual(first["topic_prevalence"], .5)
        with self.assertRaisesRegex(ValueError, "assigned topic"):
            AspectSentimentAnalyzer.dominant_assignments(
                pd.DataFrame({"topic_0": [0], "topic_1": [0]})
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            AspectSentimentAnalyzer.dominant_assignments(
                pd.DataFrame({"topic_0": [float("inf")], "topic_1": [0]})
            )
        invalid = hard.copy()
        invalid.loc[0, "rating"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Ratings"):
            AspectSentimentAnalyzer.identify_negative_drivers(invalid, stats)

    def test_negative_difference_interval_and_zero_complement(self):
        frame = pd.DataFrame({"topic_0": [1, 1, 0, 0], "topic_1": [0, 0, 1, 1],
                              "rating": [1, 1, 5, 5]})
        stats = AspectSentimentAnalyzer.compute_aspect_sentiment_distribution(frame)
        row = AspectSentimentAnalyzer.identify_negative_drivers(frame, stats).set_index("topic_id").loc[0]
        self.assertAlmostEqual(row["negative_rate_difference"], 1.)
        self.assertAlmostEqual(row["difference_ci_lower"], 0.069981, places=5)
        self.assertAlmostEqual(row["difference_ci_upper"], 1.)
        self.assertEqual(row["association_class"], "positive_interval")
        all_one = frame.assign(topic_0=1, topic_1=0)
        stats = AspectSentimentAnalyzer.compute_aspect_sentiment_distribution(all_one)
        row = AspectSentimentAnalyzer.identify_negative_drivers(all_one, stats).iloc[0]
        self.assertTrue(pd.isna(row["p_negative_given_not_topic"]))
        self.assertTrue(pd.isna(row["difference_ci_lower"]))
        self.assertEqual(row["association_class"], "unestimable")

    def test_association_and_negative_prevalence_rankings_are_separate(self):
        frame = pd.DataFrame({
            "topic_0": [1] * 90 + [0] * 10,
            "topic_1": [0] * 90 + [1] * 10,
            "rating": [1] * 40 + [5] * 50 + [1] * 10,
        })
        stats = AspectSentimentAnalyzer.compute_aspect_sentiment_distribution(frame)
        associations = AspectSentimentAnalyzer.identify_negative_drivers(frame, stats)
        self.assertEqual(associations.iloc[0]["topic_id"], 1)
        self.assertEqual(associations.iloc[0]["association_class"], "positive_interval")
        self.assertEqual(associations.iloc[1]["association_class"], "negative_interval")
        from pipeline import AspectSentimentPipeline
        pipeline = AspectSentimentPipeline.__new__(AspectSentimentPipeline)
        with tempfile.TemporaryDirectory() as directory:
            pipeline.output_dir = Path(directory)
            pipeline._save_association_tables("lda", associations)
            prevalence = pd.read_csv(Path(directory) / "lda_negative_review_prevalence.csv")
            positive = pd.read_csv(Path(directory) / "lda_positive_associations.csv")
            self.assertEqual(prevalence.iloc[0]["topic_id"], 0)
            self.assertEqual(positive["topic_id"].tolist(), [1])
            self.assertEqual(positive.iloc[0]["other_review_count"], 90)

    def test_quality_stability_and_blind_human_agreement(self):
        a = {0: [("battery", 1), ("power", .5)], 1: [("screen", 1), ("glass", .5)]}
        b = {2: a[1], 3: a[0]}
        dist = pd.DataFrame({"topic_0": [1, 0], "topic_1": [0, 1],
                             "text": ["battery review", "screen review"], "rating": [1, 5]})
        quality = ModelEvaluator.topic_quality(a, dist)
        self.assertEqual(quality["diversity"], 1)
        self.assertEqual(quality["topic_sizes"], {0: 1, 1: 1})
        phrases = {0: [("battery life", 1), ("battery power", .5)]}
        phrase_quality = ModelEvaluator.topic_quality(phrases, dist)
        self.assertEqual(phrase_quality["diversity"], 1)
        self.assertEqual(phrase_quality["word_diversity"], .75)
        self.assertEqual(ModelEvaluator.topic_stability(a, b), 1)
        lda = [{"topic_id": k, "terms": v} for k, v in a.items()]
        sheet, key = ModelEvaluator.blind_worksheets(lda, a, dist, dist, top_n_reviews=1)
        self.assertNotIn("model", sheet.columns)
        self.assertNotIn("topic_id", sheet.columns)
        self.assertEqual(len(key), 4)
        first, second = sheet.copy(), sheet.copy()
        first["score_coherence"] = 4
        second["score_coherence"] = [4, 3, 4, 4]
        first["topic_type"] = "product_category"
        second["topic_type"] = ["product_feature", "product_category",
                                 "product_category", "product_category"]
        with tempfile.TemporaryDirectory() as directory:
            p1, p2 = Path(directory) / "one.csv", Path(directory) / "two.csv"
            first.to_csv(p1, index=False)
            second.to_csv(p2, index=False)
            detail, summary = ModelEvaluator.save_human_evaluation(p1, p2, directory)
            self.assertEqual(len(detail), 4)
            self.assertEqual(summary.set_index("criterion").loc["coherence", "exact_agreement"], .75)
            self.assertEqual(len(pd.read_csv(Path(directory) / "human_disagreements.csv")), 1)
            self.assertEqual(summary.set_index("criterion").loc["topic_type", "exact_agreement"], .75)
            second.loc[0, "keywords"] = "different topic"
            second.to_csv(p2, index=False)
            with self.assertRaisesRegex(ValueError, "different blinded"):
                ModelEvaluator.save_human_evaluation(p1, p2, directory)

    def test_human_type_aliases_and_disagreements(self):
        first = pd.DataFrame({"blind_id": ["T1", "T2"],
                              "topic_type": ["product_deficiency", "generic_sentiment"]})
        second = pd.DataFrame({"blind_id": ["T1", "T2"],
                               "topic_type": ["product_defect", "other"]})
        for criterion in ("coherence", "interpretability", "aspect_relevance", "redundancy"):
            first[f"score_{criterion}"] = 4
            second[f"score_{criterion}"] = 4
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{n}.csv" for n in (1, 2)]
            first.to_csv(paths[0], index=False)
            second.to_csv(paths[1], index=False)
            _, summary = ModelEvaluator.save_human_evaluation(*paths, directory)
            self.assertEqual(summary.set_index("criterion").loc["topic_type", "exact_agreement"], .5)
            disagreement = pd.read_csv(Path(directory) / "human_topic_type_disagreements.csv")
            self.assertEqual(disagreement["blind_id"].tolist(), ["T2"])

    def test_multilabel_human_agreement_and_missing_evaluations(self):
        from sklearn.metrics import cohen_kappa_score
        first = pd.DataFrame({"blind_id": ["T1", "T2", "T3", "T4"],
                              "topic_type": ["product_category; product_feature", "product_deficiency",
                                             "other", None]})
        second = pd.DataFrame({"blind_id": ["T1", "T2", "T3", "T4"],
                               "topic_type": ["product_feature,product_category", "product_defect",
                                              "general_sentiment", "other"]})
        for criterion in ("coherence", "interpretability", "aspect_relevance", "redundancy"):
            first[f"score_{criterion}"] = [1, 2, 4, 5]
            second[f"score_{criterion}"] = [1, 3, 4, 5]
        second.loc[3, "score_aspect_relevance"] = float("nan")
        with tempfile.TemporaryDirectory() as directory:
            p1, p2 = Path(directory) / "one.csv", Path(directory) / "two.csv"
            first.to_csv(p1, index=False)
            second.to_csv(p2, index=False)
            _, summary = ModelEvaluator.save_human_evaluation(p1, p2, directory)
            self.assertAlmostEqual(summary.set_index("criterion").loc["coherence", "quadratic_weighted_kappa"],
                                   cohen_kappa_score([1, 2, 4, 5], [1, 3, 4, 5],
                                                     weights="quadratic", labels=[1, 2, 3, 4, 5]))
            self.assertEqual(summary.set_index("criterion").loc["topic_type", "exact_agreement"], 2 / 3)
            missing = pd.read_csv(Path(directory) / "human_missing_evaluations.csv")
            self.assertEqual(set(zip(missing.blind_id, missing.researcher, missing.criterion)),
                             {("T4", 1, "topic_type"), ("T4", 2, "aspect_relevance")})
            type_agreement = pd.read_csv(Path(directory) / "human_type_agreement.csv")
            self.assertIn("cohen_kappa", type_agreement)

    def test_combine_human_comparisons_requires_identical_cohorts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode in ("independent", "matched"):
                target = root / mode
                target.mkdir()
                manifest = {"ordered_sample_sha256": "same", "review_count": 4,
                            "selection": {"mode": mode, "lda": 5, "bertopic": 5},
                            "preprocessing": {"setting": "same"}, "evaluation": {"top_n": 10},
                            "models": {"lda": {"num_topics": 5, "seed": 42},
                                       "bertopic": {"num_topics_requested": 5, "seed": 42}}}
                (target / "experiment_manifest.json").write_text(json.dumps(manifest))
                (target / "human_evaluation_status.json").write_text(json.dumps({"unblinded": True}))
                (target / "COMPARISON_REPORT.txt").write_text("Original report")
                for filename in ("human_model_scores.csv", "human_topic_type_distribution.csv"):
                    pd.DataFrame({"model": ["lda", "bertopic"], "researcher": [1, 1]}).to_csv(
                        target / filename, index=False
                    )
                for model in ("lda", "bertopic"):
                    pd.DataFrame({"topic_id": [0], "keywords": ["battery"],
                                  "association_class": ["uncertain"],
                                  "negative_rate_difference": [0.1],
                                  "difference_ci_lower": [-0.1], "difference_ci_upper": [0.3],
                                  "topic_type_researcher_1": ["product_category"],
                                  "topic_type_researcher_2": ["product_category"],
                                  "human_type_status": ["agreed"]}).to_csv(
                        target / f"{model}_rating_associations_human.csv", index=False
                    )
            ModelEvaluator.compare_human_comparisons(root / "independent", root / "matched", root)
            scores = pd.read_csv(root / "independent_matched_human_scores.csv")
            self.assertEqual(set(scores["comparison_mode"]), {"independent", "matched"})
            matched_manifest = root / "matched" / "experiment_manifest.json"
            manifest = json.loads(matched_manifest.read_text())
            manifest["models"]["lda"]["seed"] = 43
            matched_manifest.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "lda model configurations differ"):
                ModelEvaluator.compare_human_comparisons(root / "independent", root / "matched", root)
            manifest["models"]["lda"]["seed"] = 42
            manifest["ordered_sample_sha256"] = "different"
            matched_manifest.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "different review cohorts"):
                ModelEvaluator.compare_human_comparisons(root / "independent", root / "matched", root)

    def test_comparison_visualization_plots_both_models(self):
        lda = pd.DataFrame({"topic_id": [0, 1], "avg_rating": [2.5, 4.0]})
        bertopic = pd.DataFrame({"topic_id": [0], "avg_rating": [3.5]})

        figure = ModelEvaluator.visualize_comparison(lda, bertopic)
        try:
            self.assertEqual(len(figure.axes), 2)
            self.assertEqual([bar.get_height() for bar in figure.axes[0].patches], [2.5, 4.0])
            self.assertEqual([bar.get_height() for bar in figure.axes[1].patches], [3.5])
        finally:
            plt.close(figure)

    def test_report_handles_missing_coherence_and_empty_drivers(self):
        report = ModelEvaluator.create_summary_report(
            {"optimal_topics": 5, "dataset_stats": {}, "negative_drivers": pd.DataFrame()},
            {"num_topics": 5, "negative_drivers": pd.DataFrame()},
        )
        self.assertIn("LDA:\n  Topic Count: 5\n  Coherence: N/A", report)
        self.assertIn("BERTopic:\n  Topic Count: 5\n  Coherence: N/A", report)
        self.assertIn("LDA:\n  No negative-driver results available.", report)
        self.assertIn("BERTopic:\n  No negative-driver results available.", report)

    def test_report_includes_coherence_and_drivers(self):
        drivers = pd.DataFrame([{"topic_id": 2, "keywords": "battery", "impact_score": 0.125}])
        report = ModelEvaluator.create_summary_report(
            {"optimal_topics": 3, "best_coherence": -1.25, "negative_drivers": drivers},
            {"num_topics": 3, "negative_drivers": drivers},
        )
        self.assertIn("LDA:\n  Topic Count: 3\n  Coherence: -1.2500", report)
        self.assertIn("LDA:\n  Topic 2: battery\n    Impact score: 0.1250", report)
        self.assertIn("BERTopic:\n  Topic 2: battery\n    Impact score: 0.1250", report)


if __name__ == "__main__":
    unittest.main()
