import unittest
import tempfile
import math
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
            [["battery", "not_work"], ["battery"]],
        )
        self.assertIn("not_work", corpus.dictionary.token2id)
        score, audit = corpus.evaluate({0: ["battery", "not_work"]})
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
        self.assertLess(first["difference_ci_lower"], .5)
        self.assertGreater(first["difference_ci_upper"], .5)
        self.assertEqual(first["topic_prevalence"], .5)
        with self.assertRaisesRegex(ValueError, "assigned topic"):
            AspectSentimentAnalyzer.dominant_assignments(
                pd.DataFrame({"topic_0": [0], "topic_1": [0]})
            )

    def test_quality_stability_and_blind_human_agreement(self):
        a = {0: [("battery", 1), ("power", .5)], 1: [("screen", 1), ("glass", .5)]}
        b = {2: a[1], 3: a[0]}
        dist = pd.DataFrame({"topic_0": [1, 0], "topic_1": [0, 1],
                             "text": ["battery review", "screen review"], "rating": [1, 5]})
        quality = ModelEvaluator.topic_quality(a, dist)
        self.assertEqual(quality["diversity"], 1)
        self.assertEqual(quality["topic_sizes"], {0: 1, 1: 1})
        phrases = {0: [("battery life", 1), ("battery power", .5)]}
        self.assertEqual(ModelEvaluator.topic_quality(phrases, dist)["diversity"], .75)
        self.assertEqual(ModelEvaluator.topic_stability(a, b), 1)
        lda = [{"topic_id": k, "terms": v} for k, v in a.items()]
        sheet, key = ModelEvaluator.blind_worksheets(lda, a, dist, dist, top_n_reviews=1)
        self.assertNotIn("model", sheet.columns)
        self.assertNotIn("topic_id", sheet.columns)
        self.assertEqual(len(key), 4)
        first, second = sheet.copy(), sheet.copy()
        first["score_coherence"] = 4
        second["score_coherence"] = [4, 3, 4, 4]
        with tempfile.TemporaryDirectory() as directory:
            p1, p2 = Path(directory) / "one.csv", Path(directory) / "two.csv"
            first.to_csv(p1, index=False)
            second.to_csv(p2, index=False)
            detail, summary = ModelEvaluator.save_human_evaluation(p1, p2, directory)
            self.assertEqual(len(detail), 4)
            self.assertEqual(summary.set_index("criterion").loc["coherence", "exact_agreement"], .75)
            self.assertEqual(len(pd.read_csv(Path(directory) / "human_disagreements.csv")), 1)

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
