import contextlib
import hashlib
import io
import json
import os
import runpy
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import DEFAULT, Mock, patch
from zipfile import ZipFile

import pandas as pd

from pipeline import AspectSentimentPipeline
from data_loader import AmazonReviewsDataLoader
from lda_model import LDATopicModel


class PipelineDataSelectionTest(unittest.TestCase):
    def test_population_hash_records_all_valid_records_without_changing_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviews.csv"
            rows = [{"text": f"review {index}", "rating": 1} for index in range(20)]
            pd.DataFrame(rows).to_csv(path, index=False)
            samples = AmazonReviewsDataLoader.sample_complete_file_many(
                path, samples_per_rating=1, random_states=(42, 43), chunksize=3)
            first_hash = samples[0][1]["valid_unique_population_sha256"]
            self.assertEqual(first_hash, samples[1][1]["valid_unique_population_sha256"])
            selected = set(samples[0][1]["review_ids"] + samples[1][1]["review_ids"])
            unsampled = next(row for row in rows if hashlib.sha256(
                f"1\0{row['text']}".encode()).hexdigest() not in selected)
            unsampled["text"] = "changed unsampled review"
            pd.DataFrame(rows).to_csv(path, index=False)
            changed = AmazonReviewsDataLoader.sample_complete_file_many(
                path, samples_per_rating=1, random_states=(42, 43), chunksize=3)
            self.assertNotEqual(first_hash, changed[0][1]["valid_unique_population_sha256"])

    @staticmethod
    def run_script_without_spreadsheet():
        module = runpy.run_path(str(Path(__file__).with_name("real_reviews.py")))
        main = module["main"]
        with patch.dict(main.__globals__, {
            "export_results_spreadsheet": Mock(), "export_results_archive": Mock(),
        }):
            main()

    def test_seeded_samples_preprocess_only_each_run_sample(self):
        terms = ["battery screen", "battery charger", "screen charger", "screen display"]
        rows = [{"text": f"{terms[i % 4]} item{i}", "rating": i % 5 + 1}
                for i in range(60)]
        reviews = pd.DataFrame(rows + [rows[0], {"text": None, "rating": 1},
                                       {"text": "invalid", "rating": 9}])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "reviews.csv"
            reviews.to_csv(path, index=False)
            first = AspectSentimentPipeline(output_dir=str(root / "first"))
            second = AspectSentimentPipeline(output_dir=str(root / "second"))
            kwargs = {"filepath": str(path), "use_demo": False,
                      "sample_per_rating": 3, "num_topics": 2}
            mocked_steps = dict.fromkeys((
                "train_lda", "train_bertopic", "analyze_sentiment_lda",
                "analyze_sentiment_bertopic", "evaluate_and_compare",
                "generate_visualizations", "save_experiment_manifest",
            ), DEFAULT)
            with patch.object(
                AmazonReviewsDataLoader, "sample_complete_file_many",
                wraps=AmazonReviewsDataLoader.sample_complete_file_many,
            ) as load, patch.object(
                first.preprocessor, "process_reviews_df",
                wraps=first.preprocessor.process_reviews_df,
            ) as first_normalize, patch.object(
                second.preprocessor, "process_reviews_df",
                wraps=second.preprocessor.process_reviews_df,
            ) as second_normalize, patch.object(
                first.lda_model, "create_dictionary_and_corpus",
                wraps=first.lda_model.create_dictionary_and_corpus,
            ) as first_dictionary, patch.object(
                second.lda_model, "create_dictionary_and_corpus",
                wraps=second.lda_model.create_dictionary_and_corpus,
            ) as second_dictionary, patch.multiple(first, **mocked_steps), patch.multiple(second, **mocked_steps), \
                    contextlib.redirect_stdout(None):
                prepared = first.prepare_sampled_reviews(str(path), 3, (42, 43), chunksize=7)
                first_normalize.assert_not_called()
                second_normalize.assert_not_called()
                self.assertEqual(list(prepared[0].dataframe.columns), ["text", "rating"])
                first.run_full_pipeline(**kwargs, prepared_data=prepared[0])
                second.run_full_pipeline(**kwargs, prepared_data=prepared[1])
                self.assertEqual(load.call_count, 1)
                first_dictionary.assert_called_once()
                second_dictionary.assert_called_once()
                for normalized, sample in zip((first_normalize, second_normalize), prepared):
                    normalized.assert_called_once()
                    pd.testing.assert_frame_equal(normalized.call_args.args[0], sample.dataframe)

            manifests = [json.loads((root / name / "dataset_manifest.json").read_text())
                         for name in ("first", "second")]
            self.assertEqual([manifest["seed"] for manifest in manifests], [42, 43])
            self.assertNotEqual(set(manifests[0]["review_ids"]), set(manifests[1]["review_ids"]))
            self.assertTrue(set(manifests[0]["review_ids"]) & set(manifests[1]["review_ids"]))
            for index, manifest in enumerate(manifests):
                self.assertEqual(manifest["counts"]["valid_unique"], 60)
                self.assertEqual(manifest["counts"]["final"], 15)
                expected_ids = []
                seed = 42 + index
                for rating in range(1, 6):
                    ids = [
                        hashlib.sha256(f"{rating}\0{row['text']}".encode()).hexdigest()
                        for row in rows if row["rating"] == rating
                    ]
                    ids.sort(key=lambda review_id: hashlib.sha256(
                        f"{seed}\0{review_id}".encode("ascii")
                    ).hexdigest())
                    expected_ids.extend(ids[:3])
                expected_ids.sort(key=lambda review_id: hashlib.sha256(
                    f"{seed}\0{review_id}".encode("ascii")
                ).hexdigest())
                self.assertEqual(manifest["review_ids"], expected_ids)
                sample, expected = AmazonReviewsDataLoader.sample_complete_file(
                    path, samples_per_rating=3, random_state=42 + index, chunksize=7
                )
                self.assertEqual(manifest, expected)
                pd.testing.assert_frame_equal(prepared[index].dataframe, sample)
                self.assertEqual(prepared[index].dataframe["rating"].value_counts().to_dict(),
                                 {1: 3, 2: 3, 3: 3, 4: 3, 5: 3})
                audit = pd.read_csv(root / ("first" if index == 0 else "second") / "analysis_cohort.csv")
                self.assertEqual(audit["sample_review_hash"].tolist(), manifest["review_ids"])
            reviews.iloc[::-1].to_csv(path, index=False)
            with contextlib.redirect_stdout(None):
                repeated = first.prepare_sampled_reviews(str(path), 3, (42, 43), chunksize=11)
            for index in range(2):
                self.assertEqual(repeated[index].dataset_manifest, manifests[index])
                pd.testing.assert_frame_equal(repeated[index].dataframe, prepared[index].dataframe)
            second.df.iloc[0]["tokens"].append("changed")
            self.assertNotIn("tokens", prepared[1].dataframe)

            third = AspectSentimentPipeline(output_dir=str(root / "third"))
            with contextlib.redirect_stdout(None), contextlib.redirect_stderr(None):
                with self.assertRaisesRegex(ValueError, "dataset selection"):
                    third.run_full_pipeline(**{**kwargs, "sample_per_rating": 10},
                                            prepared_data=prepared[0])
                third.preprocessor.stop_words.add("changed")
                with self.assertRaisesRegex(ValueError, "stopword configuration"):
                    third.run_full_pipeline(**kwargs, prepared_data=prepared[0])

    def test_repeated_samples_reject_identical_review_sets(self):
        reviews = pd.DataFrame({
            "text": ["battery", "screen", "charger"], "rating": [1, 2, 5],
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviews.csv"
            reviews.to_csv(path, index=False)
            pipeline = AspectSentimentPipeline(output_dir=str(Path(directory) / "results"))
            with self.assertRaisesRegex(ValueError, "seeds 42 and 43.*identical review sets"):
                pipeline.prepare_sampled_reviews(str(path), 10, (42, 43), chunksize=2)
            script = str(Path(__file__).with_name("real_reviews.py"))
            with contextlib.chdir(directory), \
                    patch("kagglehub.dataset_download", return_value=str(path)), \
                    patch("sys.argv", ["real_reviews.py", "--runs", "2"]), \
                    contextlib.redirect_stdout(None):
                with self.assertRaisesRegex(ValueError, "identical review sets"):
                    runpy.run_path(script, run_name="__main__")
                self.assertFalse(Path("results_electronics/run_001").exists())

    def test_empty_lda_bags_excluded_from_both_models_cohort(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as directory:
            pipeline = AspectSentimentPipeline.__new__(AspectSentimentPipeline)
            pipeline.output_dir = Path(directory)
            pipeline.lda_model = LDATopicModel()
            pipeline.df = pd.DataFrame({
                "text": ["a", "b", "c", "d"], "rating": [1, 2, 4, 5],
                "text_cleaned": ["battery screen", "battery charger", "screen charger", "unique"],
                "tokens": [["battery", "screen"], ["battery", "charger"],
                           ["screen", "charger"], ["unique"]],
            })
            pipeline.preprocessor = Mock()
            pipeline.preprocessor.process_reviews_df.return_value = pipeline.df.copy()
            pipeline.dataset_selection = {"review_ids": ["a", "b", "c", "d"]}
            result = pipeline.preprocess_data()
            self.assertEqual(result.index.tolist(), [0, 1, 2])
            self.assertEqual(len(pipeline.evaluation_corpus.corpus), 3)
            self.assertEqual(pipeline.analysis_cohort["excluded_empty_lda_bow"], 1)
            audit = pd.read_csv(Path(directory) / "analysis_cohort.csv")
            self.assertEqual(audit.loc[~audit["included"], "sample_review_hash"].tolist(), ["d"])
            pipeline.lda_model.model = Mock()
            with self.assertRaisesRegex(ValueError, "no terms"):
                pipeline.lda_model.get_document_topics(["unique"])
            with self.assertRaisesRegex(ValueError, "1 documents"):
                pipeline.lda_model.get_review_topic_distribution(pd.DataFrame({"tokens": [["unique"]]}))

    def test_selected_counts_feed_final_training_and_overrides(self):
        table = pd.DataFrame({
            "num_topics": [5, 7],
            "lda_coherence": [-1, -2], "lda_diversity": [.2, .9],
            "lda_min_topic_size": [1, 10], "lda_actual_topics": [5, 7],
            "bertopic_coherence": [-1, -2], "bertopic_diversity": [.9, .2],
            "bertopic_min_topic_size": [10, 1], "bertopic_actual_topics": [5, 7],
        })
        for kwargs, expected in (
            ({}, (7, 5)),
            ({"lda_num_topics": 5, "bertopic_num_topics": 7}, (5, 7)),
            ({"selection_mode": "matched", "lda_num_topics": 7}, (7, 7)),
        ):
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as directory:
                pipeline = AspectSentimentPipeline.__new__(AspectSentimentPipeline)
                pipeline.output_dir = Path(directory)
                pipeline.df = pd.DataFrame({"text": ["a"] * 20, "rating": [5] * 20})
                with patch.multiple(
                    pipeline, load_data=DEFAULT, preprocess_data=DEFAULT,
                    compare_topic_counts=DEFAULT, train_lda=DEFAULT, train_bertopic=DEFAULT,
                    analyze_sentiment_lda=DEFAULT, analyze_sentiment_bertopic=DEFAULT,
                    evaluate_and_compare=DEFAULT, generate_visualizations=DEFAULT,
                    save_experiment_manifest=DEFAULT,
                ) as mocks:
                    mocks["compare_topic_counts"].return_value = table
                    pipeline.run_full_pipeline(use_demo=True, optimize_lda=True, **kwargs)
                    self.assertEqual(mocks["train_lda"].call_args.kwargs["num_topics"], expected[0])
                    self.assertEqual(mocks["train_bertopic"].call_args.kwargs["num_topics"], expected[1])
                    policy = json.loads((Path(directory) / "topic_count_selection_policy.json").read_text())
                    self.assertEqual(policy["metric_comparison"]["lda"]["selected"]["num_topics"], expected[0])
                    self.assertEqual(policy["metric_comparison"]["bertopic"]["highest_coherence_eligible"]["num_topics"], 5)

    def test_complete_sampling_is_order_independent_and_audited(self):
        rows = pd.DataFrame({
            "text": ["a review", "b review", "c review", "d review",
                     "a review", None, "  ", "bad rating"],
            "rating": [1, 1, 1, 5, 1, 2, 2, 7],
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviews.csv"
            rows.to_csv(path, index=False)
            sample, manifest = AmazonReviewsDataLoader.sample_complete_file(
                path, samples_per_rating=2, chunksize=2
            )
            rows.iloc[::-1].to_csv(path, index=False)
            reversed_sample, reversed_manifest = AmazonReviewsDataLoader.sample_complete_file(
                path, samples_per_rating=2, chunksize=3
            )
            pd.testing.assert_frame_equal(sample, reversed_sample)
            self.assertEqual(manifest["review_ids"], reversed_manifest["review_ids"])
            self.assertEqual(manifest["counts"], {
                "raw": 8, "missing_text": 1, "empty_text": 1,
                "invalid_rating": 1, "duplicates": 1, "valid_unique": 4,
                "final": 3,
            })
            full_samples = AmazonReviewsDataLoader.sample_complete_file_many(
                path, samples_per_rating=10, random_states=(42, 43), chunksize=2
            )
            self.assertEqual(set(full_samples[0][1]["review_ids"]),
                             set(full_samples[1][1]["review_ids"]))
            self.assertEqual([item[1]["seed"] for item in full_samples], [42, 43])

    def run_pipeline(self, **kwargs):
        pipeline = AspectSentimentPipeline.__new__(AspectSentimentPipeline)
        with tempfile.TemporaryDirectory() as directory, patch.multiple(
            pipeline,
            preprocess_data=DEFAULT,
            train_lda=DEFAULT,
            train_bertopic=DEFAULT,
            analyze_sentiment_lda=DEFAULT,
            analyze_sentiment_bertopic=DEFAULT,
            evaluate_and_compare=DEFAULT,
            generate_visualizations=DEFAULT,
            save_experiment_manifest=DEFAULT,
        ):
            pipeline.output_dir = Path(directory)
            pipeline.run_full_pipeline(**kwargs)
        return pipeline.df

    def test_filepath_selects_real_reviews_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviews.csv"
            pd.DataFrame({"review_body": ["Real review"], "star_rating": [4]}).to_csv(
                path, index=False
            )
            result = self.run_pipeline(filepath=str(path))
            self.assertEqual(result.to_dict("records"), [
                {"text": "Real review", "rating": 4}
            ])

    def test_missing_filepath_does_not_fall_back_to_demo(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(
            None
        ), contextlib.redirect_stderr(None):
            with self.assertRaises(FileNotFoundError):
                self.run_pipeline(filepath=str(Path(directory) / "missing.csv"))

    def test_tsv_reviews_are_loaded_without_csv_quote_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviews.tsv"
            path.write_text(
                'review_body\tstar_rating\nGreat "screen, sharp\t5\nOther\t2\n',
                encoding="utf-8"
            )
            result = self.run_pipeline(filepath=str(path), nrows=1)
            self.assertEqual(result.to_dict("records"), [
                {"text": 'Great "screen, sharp', "rating": 5}
            ])

    def test_default_and_explicit_demo_mode(self):
        for kwargs in ({}, {"filepath": "missing.csv", "use_demo": True}):
            with self.subTest(kwargs=kwargs):
                result = self.run_pipeline(**kwargs)
                self.assertEqual(len(result), 100)

    def test_explicit_real_mode_requires_filepath(self):
        with contextlib.redirect_stdout(None), contextlib.redirect_stderr(None):
            with self.assertRaisesRegex(ValueError, "Either filepath or use_demo"):
                self.run_pipeline(use_demo=False)

    def test_real_reviews_script_explicitly_requests_real_data(self):
        with patch("pipeline.AspectSentimentPipeline") as pipeline_class, patch(
            "kagglehub.dataset_download", return_value="/cache/reviews.tsv"
        ) as download, patch.dict(os.environ, {"NLP_FINAL_TOPIC_COUNT": ""}, clear=False), \
                patch("sys.argv", ["real_reviews.py"]), contextlib.redirect_stdout(None):
            del os.environ["NLP_FINAL_TOPIC_COUNT"]
            pipeline_class.return_value.prepare_sampled_reviews.return_value = [object()]
            self.run_script_without_spreadsheet()

        download.assert_called_once_with(
            "cynthiarempel/amazon-us-customer-reviews-dataset",
            path="amazon_reviews_us_Electronics_v1_00.tsv",
        )
        pipeline = pipeline_class.return_value
        pipeline_class.assert_called_once_with(output_dir=str(Path("results_electronics").resolve()))
        pipeline.prepare_sampled_reviews.assert_called_once_with(
            "/cache/reviews.tsv", sample_per_rating=1000, random_states=range(42, 43)
        )
        args = pipeline.run_full_pipeline.call_args.kwargs
        self.assertEqual(args["filepath"], "/cache/reviews.tsv")
        self.assertIs(args["use_demo"], False)
        self.assertEqual(args["sample_per_rating"], 1000)
        self.assertTrue(args["optimize_lda"])
        self.assertEqual(args["selection_mode"], "independent")
        self.assertEqual(args["matched_topic_count"], 7)
        self.assertIsNone(args["num_topics"])

    def test_real_reviews_selected_final_count_runs_sweep(self):
        with patch("pipeline.AspectSentimentPipeline") as pipeline_class, patch(
            "kagglehub.dataset_download", return_value="/cache/reviews.tsv"
        ), patch.dict(os.environ, {"NLP_FINAL_TOPIC_COUNT": "9"}), \
                patch("sys.argv", ["real_reviews.py", "--sampling-seed", "123"]), \
                contextlib.redirect_stdout(None):
            pipeline_class.return_value.prepare_sampled_reviews.return_value = [object()]
            self.run_script_without_spreadsheet()
        pipeline_class.return_value.prepare_sampled_reviews.assert_called_once_with(
            "/cache/reviews.tsv", sample_per_rating=1000, random_states=range(123, 124)
        )
        args = pipeline_class.return_value.run_full_pipeline.call_args.kwargs
        self.assertEqual(args["num_topics"], 9)
        self.assertTrue(args["optimize_lda"])

    def test_base_seed_sets_consecutive_sampling_seeds(self):
        with patch("pipeline.AspectSentimentPipeline") as pipeline_class, \
                patch("kagglehub.dataset_download", return_value="/cache/reviews.tsv"), \
                patch("sys.argv", ["real_reviews.py", "--base-seed", "123"]), \
                contextlib.redirect_stdout(None):
            pipeline_class.return_value.prepare_sampled_reviews.return_value = [object()]
            self.run_script_without_spreadsheet()
        pipeline_class.return_value.prepare_sampled_reviews.assert_called_once_with(
            "/cache/reviews.tsv", sample_per_rating=1000, random_states=range(123, 124)
        )

    def test_explicit_one_run_keeps_original_output_layout(self):
        with patch("pipeline.AspectSentimentPipeline") as pipeline_class, \
                patch("kagglehub.dataset_download", return_value="/cache/reviews.tsv"), \
                patch("sys.argv", ["real_reviews.py", "--runs", "1"]), \
                contextlib.redirect_stdout(None):
            pipeline_class.return_value.prepare_sampled_reviews.return_value = [object()]
            self.run_script_without_spreadsheet()
        pipeline_class.assert_called_once_with(output_dir=str(Path("results_electronics").resolve()))
        pipeline_class.return_value.run_full_pipeline.assert_called_once()

    def test_download_errors_stop_real_reviews_script(self):
        with patch(
            "kagglehub.dataset_download", side_effect=RuntimeError("download failed")
        ), patch("pipeline.AspectSentimentPipeline") as pipeline_class, \
                patch("sys.argv", ["real_reviews.py"]), contextlib.redirect_stdout(None):
            with self.assertRaisesRegex(RuntimeError, "download failed"):
                runpy.run_path(str(Path(__file__).with_name("real_reviews.py")), run_name="__main__")
        pipeline_class.assert_not_called()

    def test_real_reviews_rejects_invalid_run_counts_before_download(self):
        script = str(Path(__file__).with_name("real_reviews.py"))
        for value in ("0", "-1", "1.5", "invalid"):
            with self.subTest(value=value), patch("kagglehub.dataset_download") as download, \
                    patch("sys.argv", ["real_reviews.py", "--runs", value]), \
                    contextlib.redirect_stderr(None):
                with self.assertRaises(SystemExit) as error:
                    runpy.run_path(script, run_name="__main__")
                self.assertEqual(error.exception.code, 2)
                download.assert_not_called()

    def test_real_reviews_repeated_runs_export_separate_and_combined_tables(self):
        script = str(Path(__file__).with_name("real_reviews.py"))
        for mode in ("independent", "matched"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                checkout = Path(directory) / "checkout"
                checkout.mkdir()
                subprocess.run(["git", "init", "-q", str(checkout)], check=True)
                subprocess.run(["git", "-C", str(checkout), "config", "user.email", "test@example.invalid"], check=True)
                subprocess.run(["git", "-C", str(checkout), "config", "user.name", "Test"], check=True)
                (checkout / "source.py").write_text("source\n")
                subprocess.run(["git", "-C", str(checkout), "add", "source.py"], check=True)
                subprocess.run(["git", "-C", str(checkout), "commit", "-qm", "test"], check=True)
                output_dir = Path(directory) / "nlp-results"
                calls = []
                instances = []
                run_options = []
                prepared = [object() for _ in range(10)]

                def create_pipeline(output_dir):
                    target = Path(output_dir)
                    calls.append(target)
                    instance = Mock()
                    instances.append(instance)
                    instance.output_dir = target
                    instance.prepare_sampled_reviews.return_value = prepared

                    def run_full_pipeline(**kwargs):
                        from real_reviews import COMMON_ARTIFACTS, PRIMARY_ARTIFACTS
                        target = instance.output_dir
                        run_options.append(kwargs)
                        target.mkdir(parents=True, exist_ok=True)
                        for name in PRIMARY_ARTIFACTS:
                            (target / name).write_bytes(b"placeholder")
                        rows = pd.DataFrame([
                            {"model": model, "comparison_mode": mode, "topic_count": 5,
                             "coherence": -len(calls)}
                            for model in ("lda", "bertopic")
                        ])
                        rows.to_csv(target / "comparison_summary.csv", index=False)
                        sweep = {"num_topics": [5, 7]}
                        for model in ("lda", "bertopic"):
                            sweep.update({
                                f"{model}_coherence": [-1, -2],
                                f"{model}_diversity": [.5, .6],
                                f"{model}_actual_topics": [5, 7],
                                f"{model}_min_topic_size": [2, 1],
                                f"{model}_max_topic_size": [10, 8],
                            })
                        pd.DataFrame(sweep).to_csv(target / "coherence_comparison.csv", index=False)
                        pd.DataFrame({"model": ["LDA", "BERTopic"], "num_topics": [5, 5],
                                      "topic_id": [0, 0], "review_count": [10, 8]}).to_csv(
                            target / "topic_count_sizes.csv", index=False
                        )
                        pd.DataFrame({"num_topics": [5, 7], "lda_eligible": [True, True]}).to_csv(
                            target / "topic_count_selection.csv", index=False
                        )
                        (target / "dataset_manifest.json").write_text(json.dumps({
                            "source": "synthetic.csv", "seed": 122 + len(run_options),
                            "samples_per_rating": 1000, "counts": {"raw": 100, "final": 100},
                        }))

                        def write_details(output, summary):
                            output.mkdir(parents=True, exist_ok=True)
                            if output != target:
                                for name in COMMON_ARTIFACTS:
                                    (output / name).write_bytes(b"placeholder")
                            summary.to_csv(output / "comparison_summary.csv", index=False)
                            pd.DataFrame({
                                "model": ["lda", "bertopic"], "seed_1": [42, 42],
                                "seed_2": [43, 43], "matched_jaccard": [.5, .7],
                                "assignment_ari": [.4, .6],
                            }).to_csv(output / "topic_stability.csv", index=False)
                            pd.DataFrame({
                                "model": ["lda", "bertopic"], "topic_id": [0, 0],
                                "keywords": ["=1+1", "battery"], "review_count": [10, 8],
                            }).to_csv(output / "topic_summary.csv", index=False)
                            for model in ("lda", "bertopic"):
                                pd.DataFrame({
                                    "topic_id": [0], "negative_rate_difference": [.1],
                                    "difference_ci_lower": [.01], "difference_ci_upper": [.19],
                                }).to_csv(output / f"{model}_rating_associations.csv", index=False)

                        write_details(target, rows)
                        if kwargs["matched_topic_count"] is not None:
                            matched = rows.assign(comparison_mode="matched", topic_count=7)
                            write_details(target / "matched_7", matched)
                            pd.concat([rows, matched]).to_csv(
                                target / "independent_matched_summary.csv", index=False
                            )
                            pd.DataFrame({"topic_id": [0, 0, 0, 0],
                                          "model": ["lda", "bertopic", "lda", "bertopic"],
                                          "comparison_mode": [mode, mode, "matched", "matched"],
                                          "topic_count": [5, 5, 7, 7]}).to_csv(
                                target / "independent_matched_associations.csv", index=False
                            )

                    instance.run_full_pipeline.side_effect = run_full_pipeline
                    return instance

                output = io.StringIO()
                with contextlib.chdir(checkout), patch.dict(
                    os.environ, {"NLP_TOPIC_SELECTION_MODE": mode, "NLP_OUTPUT_DIR": str(output_dir)}, clear=True
                ), patch("pipeline.AspectSentimentPipeline", side_effect=create_pipeline), \
                        patch("kagglehub.dataset_download", return_value="/cache/reviews.tsv") as download, \
                        patch("sys.argv", ["real_reviews.py", "--runs", "10", "--base-seed", "123"]), \
                        contextlib.redirect_stdout(output):
                    runpy.run_path(script, run_name="__main__")
                    root = output_dir
                    archive = root / "all_results.zip"
                    self.assertIn(f"All results archive: {archive.resolve()}", output.getvalue())
                    expected_files = {
                        path.relative_to(root).as_posix()
                        for run_index in range(1, 11)
                        for path in (root / f"run_{run_index:03d}").rglob("*")
                        if path.is_file()
                    } | {"experiment_results.xlsx", "repeated_comparison_summary.csv",
                         "repeated_topic_count_metrics.csv", "repeated_topic_associations.csv",
                         "repeated_statistical_summary.csv", "repeated_paired_differences.csv",
                         "repeated_metric_winners.csv", "repeated_topic_count_frequencies.csv"}
                    with ZipFile(archive) as zipped:
                        self.assertEqual(set(zipped.namelist()), expected_files)
                        for name in expected_files:
                            self.assertEqual(zipped.read(name), (root / name).read_bytes())
                    summary = pd.read_csv(root / "repeated_comparison_summary.csv")
                    sweep = pd.read_csv(root / "repeated_topic_count_metrics.csv")
                    associations = pd.read_csv(root / "repeated_topic_associations.csv")
                    self.assertEqual(set(summary["run"]), set(range(1, 11)))
                    self.assertEqual(len(summary), 40 if mode == "independent" else 20)
                    self.assertEqual(sweep["run"].tolist(), [i for i in range(1, 11) for _ in range(2)])
                    self.assertEqual(set(associations["run"]), set(range(1, 11)))
                    self.assertEqual(set(associations["comparison_mode"]),
                                     {"independent", "matched"} if mode == "independent" else {"matched"})
                    self.assertEqual(calls, [root] + [root / f"run_{i:03d}" for i in range(2, 11)])
                    instances[0].prepare_sampled_reviews.assert_called_once_with(
                        "/cache/reviews.tsv", sample_per_rating=1000, random_states=range(123, 133)
                    )
                    for index, options in enumerate(run_options):
                        self.assertIs(options["prepared_data"], prepared[index])
                    download.assert_called_once()
                    workbook = root / "experiment_results.xlsx"
                    with pd.ExcelFile(workbook, engine="openpyxl") as file:
                        self.assertEqual(set(file.sheet_names), {
                            "runs", "comparison", "sweep", "sweep_sizes", "selection",
                            "stability", "associations", "topics",
                            "statistics", "paired_differences", "metric_winners", "count_frequencies",
                        })
                        comparisons = pd.read_excel(file, sheet_name="comparison")
                        self.assertEqual(set(comparisons["comparison_scope"]),
                                         {"primary", "matched"} if mode == "independent" else {"primary"})
                        self.assertEqual(comparisons["sampling_seed"].tolist(), [
                            seed for seed in range(123, 133)
                            for _ in range(4 if mode == "independent" else 2)
                        ])
                        tidy = pd.read_excel(file, sheet_name="sweep")
                        self.assertEqual(set(tidy["model"]), {"lda", "bertopic"})
                        self.assertEqual(len(tidy), 40)
                        association = pd.read_excel(file, sheet_name="associations")
                        self.assertEqual(set(association["run"]), set(range(1, 11)))
                        self.assertTrue((association["difference_ci_lower"] == .01).all())
                        stability = pd.read_excel(file, sheet_name="stability")
                        self.assertEqual(set(stability["comparison_mode"]),
                                         {"independent", "matched"} if mode == "independent" else {"matched"})
                    from openpyxl import load_workbook
                    book = load_workbook(workbook, data_only=False)
                    self.assertEqual(book["runs"]["B2"].value, "123")
                    self.assertEqual(book["runs"]["B2"].data_type, "s")
                    topics = book["topics"]
                    keyword_column = next(cell.column for cell in topics[1] if cell.value == "keywords")
                    self.assertEqual(topics.cell(2, keyword_column).value, "=1+1")
                    self.assertEqual(topics.cell(2, keyword_column).data_type, "s")
                    book.close()
                    from real_reviews import export_results_spreadsheet
                    single = root / "single_export"
                    single.mkdir()
                    export_results_spreadsheet(
                        single, [root / "run_001"], 7 if mode == "independent" else None
                    )
                    single_comparisons = pd.read_excel(
                        single / "experiment_results.xlsx", sheet_name="comparison"
                    )
                    self.assertEqual(set(single_comparisons["run"]), {1})
                    self.assertEqual(set(single_comparisons["sampling_seed"]), {123})
                    self.assertFalse((checkout / "results_electronics").exists())
                    self.assertEqual(subprocess.check_output(
                        ["git", "-C", str(checkout), "status", "--porcelain"], text=True
                    ), "")

    def test_repeated_runs_do_not_overwrite_existing_outputs(self):
        script = str(Path(__file__).with_name("real_reviews.py"))
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            existing = Path("results_electronics/run_002")
            existing.mkdir(parents=True)
            (existing / "human_worksheet_1.csv").write_text("keep")
            with patch("kagglehub.dataset_download") as download, \
                    patch("sys.argv", ["real_reviews.py", "--runs", "2"]):
                with self.assertRaisesRegex(FileExistsError, "run_002"):
                    runpy.run_path(script, run_name="__main__")
                download.assert_not_called()
            self.assertEqual((existing / "human_worksheet_1.csv").read_text(), "keep")

    def test_existing_spreadsheet_is_not_overwritten(self):
        script = str(Path(__file__).with_name("real_reviews.py"))
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            output = Path("results_electronics")
            output.mkdir()
            workbook = output / "experiment_results.xlsx"
            workbook.write_bytes(b"keep")
            with patch("kagglehub.dataset_download") as download, \
                    patch("sys.argv", ["real_reviews.py"]):
                with self.assertRaisesRegex(FileExistsError, "experiment_results.xlsx"):
                    runpy.run_path(script, run_name="__main__")
                download.assert_not_called()
            self.assertEqual(workbook.read_bytes(), b"keep")

    def test_single_run_archive_includes_only_its_results(self):
        from real_reviews import COMMON_ARTIFACTS, PRIMARY_ARTIFACTS, export_results_archive
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "results_electronics"
            matched = root / "matched_7"
            matched.mkdir(parents=True)
            for name in PRIMARY_ARTIFACTS | {
                    "independent_matched_summary.csv", "independent_matched_associations.csv"}:
                (root / name).write_bytes(b"primary")
            for name in COMMON_ARTIFACTS:
                (matched / name).write_bytes(b"matched")
            (root / "experiment_results.xlsx").write_bytes(b"workbook")
            (root / "repeated_comparison_summary.csv").write_bytes(b"stale")
            (root / "unrelated.txt").write_bytes(b"unrelated")
            (matched / "unrelated.txt").write_bytes(b"unrelated")
            (root / "matched_9").mkdir()
            (root / "matched_9" / "report.txt").write_bytes(b"stale")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                archive = export_results_archive(root, [root], 7)
            self.assertIn(str(archive.resolve()), stdout.getvalue())
            with ZipFile(archive) as zipped:
                expected = PRIMARY_ARTIFACTS | {
                    "experiment_results.xlsx", "independent_matched_summary.csv",
                    "independent_matched_associations.csv",
                } | {f"matched_7/{name}" for name in COMMON_ARTIFACTS}
                self.assertEqual(set(zipped.namelist()), expected)
                self.assertIsNone(zipped.testzip())
                self.assertEqual(zipped.read("matched_7/COMPARISON_REPORT.txt"), b"matched")
            with self.assertRaises(FileExistsError):
                export_results_archive(root, [root], 7)
            self.assertEqual(sorted(root.glob("*.zip")), [archive])

    def test_existing_results_archive_is_not_overwritten(self):
        script = str(Path(__file__).with_name("real_reviews.py"))
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            output = Path("results_electronics")
            output.mkdir()
            archive = output / "all_results.zip"
            archive.write_bytes(b"keep")
            with patch("kagglehub.dataset_download") as download, \
                    patch("sys.argv", ["real_reviews.py"]):
                with self.assertRaisesRegex(FileExistsError, "all_results.zip"):
                    runpy.run_path(script, run_name="__main__")
                download.assert_not_called()
            self.assertEqual(archive.read_bytes(), b"keep")

    def test_partial_single_run_results_are_not_overwritten(self):
        script = str(Path(__file__).with_name("real_reviews.py"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing = root / "comparison_summary.csv"
            existing.write_bytes(b"keep")
            with patch.dict(os.environ, {"NLP_OUTPUT_DIR": str(root)}, clear=True), \
                    patch("kagglehub.dataset_download") as download, \
                    patch("sys.argv", ["real_reviews.py"]):
                with self.assertRaisesRegex(FileExistsError, "comparison_summary.csv"):
                    runpy.run_path(script, run_name="__main__")
                download.assert_not_called()
            self.assertEqual(existing.read_bytes(), b"keep")

    def test_archive_failure_does_not_leave_partial_file(self):
        from real_reviews import PRIMARY_ARTIFACTS, export_results_archive
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "experiment_results.xlsx").write_bytes(b"workbook")
            for name in PRIMARY_ARTIFACTS:
                (root / name).write_bytes(b"result")
            with patch("real_reviews.shutil.copyfileobj", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    export_results_archive(root, [root], None)
            self.assertEqual(list(root.glob("*.zip")), [])
            with patch("real_reviews.ZipFile.testzip", return_value="analysis_cohort.csv"):
                with self.assertRaisesRegex(ValueError, "corrupt artifact"):
                    export_results_archive(root, [root], None)
            self.assertEqual(list(root.glob("*.zip")), [])

    def test_archive_rejects_missing_files_and_symlinks(self):
        from real_reviews import COMMON_ARTIFACTS, PRIMARY_ARTIFACTS, export_results_archive
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "output"
            root.mkdir()
            (root / "experiment_results.xlsx").write_bytes(b"workbook")
            for name in PRIMARY_ARTIFACTS:
                (root / name).write_bytes(b"result")
            artifact = root / "analysis_cohort.csv"
            artifact.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "analysis_cohort.csv"):
                export_results_archive(root, [root], None)
            outside = Path(directory) / "outside"
            outside.write_bytes(b"private")
            artifact.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                export_results_archive(root, [root], None)
            artifact.unlink()
            artifact.write_bytes(b"result")
            (root / "matched_7").symlink_to(Path(directory), target_is_directory=True)
            for name in ("independent_matched_summary.csv", "independent_matched_associations.csv"):
                (root / name).write_bytes(b"result")
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                export_results_archive(root, [root], 7)
            (root / "matched_7").unlink()
            (root / "matched_7").mkdir()
            for name in COMMON_ARTIFACTS - {"experiment_manifest.json"}:
                (root / "matched_7" / name).write_bytes(b"result")
            with self.assertRaisesRegex(FileNotFoundError, "matched_7/experiment_manifest.json"):
                export_results_archive(root, [root], 7)
            self.assertFalse((root / "all_results.zip").exists())

    def test_failed_repeat_does_not_export_complete_looking_tables(self):
        script = str(Path(__file__).with_name("real_reviews.py"))
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory), \
                patch.dict(os.environ, {}, clear=True), \
                patch("kagglehub.dataset_download", return_value="/cache/reviews.tsv"), \
                patch("pipeline.AspectSentimentPipeline") as pipeline_class, \
                patch("sys.argv", ["real_reviews.py", "--runs", "2"]), \
                contextlib.redirect_stdout(None):
            pipeline_class.return_value.prepare_sampled_reviews.return_value = [object(), object()]
            pipeline_class.return_value.run_full_pipeline.side_effect = [None, RuntimeError("run failed")]
            with self.assertRaisesRegex(RuntimeError, "run failed"):
                runpy.run_path(script, run_name="__main__")
            self.assertFalse(Path("results_electronics/repeated_comparison_summary.csv").exists())
            self.assertFalse(Path("results_electronics/all_results.zip").exists())


if __name__ == "__main__":
    unittest.main()
