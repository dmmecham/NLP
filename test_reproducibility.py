import contextlib
import copy
import hashlib
import io
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import json
import pandas as pd

from bertopic_model import BERTopicModel, DEFAULT_EMBEDDING_REVISION
from pipeline import AspectSentimentPipeline, experiment_configuration_id, git_provenance
import real_reviews


class ReproducibilityTest(unittest.TestCase):
    def test_output_path_precedence_and_validation(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            root = Path(directory)
            cases = [
                ({}, [], root / "results_electronics"),
                ({"NLP_OUTPUT_DIR": "relative/../out"}, [], root / "out"),
                ({"NLP_OUTPUT_DIR": str(root / "absolute")}, [], root / "absolute"),
                ({"NLP_OUTPUT_DIR": "environment", "HOME": str(root)}, ["--output-dir", "~/cli"], root / "cli"),
            ]
            for environment, args, expected in cases:
                with self.subTest(environment=environment), patch.dict(os.environ, environment, clear=True), \
                        patch("real_reviews.AspectSentimentPipeline") as pipeline, \
                        patch("real_reviews.kagglehub.dataset_download", return_value="/review.tsv"), \
                        patch("real_reviews.export_results_spreadsheet"), \
                        patch("real_reviews.export_results_archive"), contextlib.redirect_stdout(io.StringIO()):
                    pipeline.return_value.prepare_sampled_reviews.return_value = [object()]
                    real_reviews.main(args)
                    pipeline.assert_called_once_with(output_dir=str(expected))
            blocked = root / "file"
            blocked.write_text("not a directory")
            for value, error in (("", ValueError), (str(blocked), NotADirectoryError),
                                 (str(blocked / "child"), NotADirectoryError)):
                with self.subTest(value=value), patch.dict(os.environ, {"NLP_OUTPUT_DIR": value}, clear=True), \
                        patch("real_reviews.kagglehub.dataset_download") as download:
                    with self.assertRaises(error):
                        real_reviews.main([])
                    download.assert_not_called()
            self.assertFalse((root / "results_electronics").exists())

    def test_git_status_distinguishes_ignored_and_source_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            for key, value in (("user.name", "Test"), ("user.email", "test@example.invalid")):
                subprocess.run(["git", "-C", str(root), "config", key, value], check=True)
            (root / ".gitignore").write_text("results_*/\n__pycache__/\n")
            (root / "source.py").write_text("old\n")
            (root / "results_demo").mkdir()
            (root / "results_demo" / "tracked.txt").write_text("tracked\n")
            subprocess.run(["git", "-C", str(root), "add", ".gitignore", "source.py"], check=True)
            subprocess.run(["git", "-C", str(root), "add", "-f", "results_demo/tracked.txt"], check=True)
            subprocess.run(["git", "-C", str(root), "commit", "-qm", "test"], check=True)
            (root / "results_demo" / "plot.png").write_bytes(b"plot")
            clean = git_provenance(root, root / "results_demo")
            self.assertFalse(clean["git_worktree_dirty"])
            self.assertFalse(clean["git_source_dirty"])
            self.assertTrue(any(path.startswith("results_demo/")
                                for path in clean["git_status"]["ignored_generated_artifacts"]))
            self.assertEqual(clean["git_commit"], subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
            ).strip())
            (root / "source.py").write_text("staged\n")
            subprocess.run(["git", "-C", str(root), "add", "source.py"], check=True)
            (root / "source.py").write_text("unstaged\n")
            (root / "results_demo" / "tracked.txt").write_text("changed\n")
            (root / "new.py").write_text("new\n")
            (root / "custom").mkdir()
            (root / "custom" / "result.csv").write_text("result\n")
            dirty = git_provenance(root, root / "custom")
            self.assertTrue(dirty["git_worktree_dirty"])
            self.assertTrue(dirty["git_source_dirty"])
            self.assertIn("source.py", dirty["git_status"]["staged"])
            self.assertIn("source.py", dirty["git_status"]["tracked_unstaged"])
            self.assertIn("results_demo/tracked.txt", dirty["git_status"]["tracked_unstaged"])
            self.assertIn("new.py", dirty["git_status"]["untracked_source"])
            self.assertIn("custom/", dirty["git_status"]["generated_artifacts"])
        with tempfile.TemporaryDirectory() as outside:
            unknown = git_provenance(Path(outside), Path(outside) / "results")
            self.assertIsNone(unknown["git_commit"])
            self.assertIsNone(unknown["git_source_dirty"])
            self.assertIsNone(unknown["git_worktree_dirty"])
            self.assertFalse(unknown["git_status"]["available"])
        completed = SimpleNamespace(stdout="a" * 40 + "\n")
        with patch("pipeline.subprocess.run", side_effect=[completed, OSError("status failed")]):
            unknown = git_provenance(Path("."), Path("results"))
        self.assertEqual(unknown["git_commit"], "a" * 40)
        self.assertIsNone(unknown["git_source_dirty"])

    def test_configuration_id_tracks_inputs_but_not_paths(self):
        manifest = {
            "git_commit": "a" * 40,
            "source_sha256": {"pipeline.py": "source"}, "python": "3",
            "dependencies": {"gensim": "1"}, "dataset": {"source": "/a", "seed": 42},
            "analysis_cohort": {"analyzed_reviews": 2}, "ordered_sample_sha256": "sample",
            "preprocessing": {"lda": "tokens"}, "selection": {"mode": "matched"},
            "models": {"bertopic": {"embedding_revision": DEFAULT_EMBEDDING_REVISION}},
            "evaluation": {"coherence": "u_mass"}, "output_directory": "/first",
        }
        original = experiment_configuration_id(manifest)
        relocated = copy.deepcopy(manifest)
        relocated["dataset"]["source"] = "/b"
        relocated["output_directory"] = "/second"
        relocated["selection"]["metric_comparison"] = {"derived_score": 123}
        self.assertEqual(original, experiment_configuration_id(relocated))
        for key in ("git_commit", "source_sha256", "dataset", "analysis_cohort",
                    "ordered_sample_sha256", "preprocessing", "models", "selection",
                    "evaluation", "dependencies"):
            changed = copy.deepcopy(manifest)
            if isinstance(changed[key], dict):
                changed[key]["changed"] = True
            else:
                changed[key] = "different"
            self.assertNotEqual(original, experiment_configuration_id(changed))
        for section, key, value in (
                ("dataset", "seed", 43), ("models", "bertopic", {"embedding_revision": "b" * 40}),
                ("evaluation", "coherence", "different")):
            changed = copy.deepcopy(manifest)
            changed[section][key] = value
            self.assertNotEqual(original, experiment_configuration_id(changed))

    def test_git_status_preserves_rename_and_change_types(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            for key, value in (("user.name", "Test"), ("user.email", "test@example.invalid")):
                subprocess.run(["git", "-C", str(root), "config", key, value], check=True)
            for name in ("old name.py", "deleted.py", "modified.py"):
                (root / name).write_text(name)
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            subprocess.run(["git", "-C", str(root), "commit", "-qm", "test"], check=True)
            subprocess.run(["git", "-C", str(root), "mv", "old name.py", "new name.py"], check=True)
            (root / "deleted.py").unlink()
            (root / "modified.py").write_text("changed")
            (root / "untracked.py").write_text("new")
            provenance = git_provenance(root, root / "results")
            self.assertTrue(provenance["git_source_dirty"])
            changes = {item["path"]: item for item in provenance["git_status"]["changes"]}
            self.assertEqual(changes["new name.py"]["original_path"], "old name.py")
            self.assertEqual(changes["new name.py"]["index_status"], "R")
            self.assertIn("renamed", changes["new name.py"]["change_types"])
            self.assertIn("deleted", changes["deleted.py"]["change_types"])
            self.assertIn("modified", changes["modified.py"]["change_types"])
            self.assertIn("untracked", changes["untracked.py"]["change_types"])

        commit = SimpleNamespace(stdout="a" * 40 + "\n")
        status = SimpleNamespace(stdout=b"C  destination.py\0original.py\0")
        with patch("pipeline.subprocess.run", side_effect=[commit, status]):
            provenance = git_provenance(Path("."), Path("results"))
        change = provenance["git_status"]["changes"][0]
        self.assertEqual((change["path"], change["original_path"]), ("destination.py", "original.py"))
        self.assertEqual(change["change_types"], ["copied"])
        self.assertTrue(provenance["git_source_dirty"])

    def test_manifest_records_executed_revision_and_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline = AspectSentimentPipeline.__new__(AspectSentimentPipeline)
            pipeline.output_dir = Path(directory)
            pipeline.df = pd.DataFrame({"text": ["battery", "screen"], "rating": [1, 5]})
            pipeline.dataset_selection = {"type": "rating_stratified", "source": "/dataset", "seed": 91}
            pipeline.analysis_cohort = {"sampled_reviews": 2, "analyzed_reviews": 2}
            pipeline.preprocessor = SimpleNamespace(stop_words={"the"})
            pipeline.selection = {"mode": "matched", "lda": 2, "bertopic": 2}
            pipeline.lda_model = SimpleNamespace(model=SimpleNamespace(num_topics=2), random_state=42,
                                                 workers=1, training_passes=10)
            umap = SimpleNamespace(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine")
            model = SimpleNamespace(umap_model=umap, hdbscan_model=SimpleNamespace(n_init=10),
                                    vectorizer_model=SimpleNamespace(stop_words="english", ngram_range=(1, 2)))
            pipeline.bertopic_model = SimpleNamespace(
                model=model, training_num_topics=2, random_state=42, embedding_model_name="all-MiniLM-L6-v2",
                embedding_revision="a" * 40, language="english", _sentence_model=SimpleNamespace(device="cpu")
            )
            pipeline.save_experiment_manifest()
            manifest = json.loads((pipeline.output_dir / "experiment_manifest.json").read_text())
            self.assertEqual(manifest["models"]["bertopic"]["embedding_revision"], "a" * 40)
            self.assertEqual(manifest["dataset"]["seed"], 91)
            self.assertEqual(manifest["output_directory"], directory)
            self.assertEqual(manifest["experiment_configuration_sha256"], experiment_configuration_id(manifest))
            self.assertEqual(manifest["experiment_configuration_schema_version"], 2)
            self.assertEqual(len(manifest["ordered_sample_sha256"]), 64)
            self.assertIn("pipeline.py", manifest["source_sha256"])
            self.assertIn("git_source_dirty", manifest)

    def test_paired_statistics_preserve_run_pairing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = []
            for i, (lda, bert) in enumerate(((1., 2.), (3., 1.), (2., 2.)), 1):
                run = root / f"run_{i}"
                run.mkdir()
                pd.DataFrame([
                    {"model": "lda", "topic_count": 5, "coherence": lda, "cohort_sha256": str(i),
                     "comparison_mode": "independent", "redundant_pairs": 2},
                    {"model": "bertopic", "topic_count": 7, "coherence": bert, "cohort_sha256": str(i),
                     "comparison_mode": "independent", "redundant_pairs": 1},
                ]).to_csv(run / "comparison_summary.csv", index=False)
                runs.append(run)
            real_reviews.export_statistical_summary(root, runs, None)
            summary = pd.read_csv(root / "repeated_statistical_summary.csv")
            summary = summary.loc[summary["metric"] == "coherence"].set_index("model")
            self.assertEqual(summary.loc["lda", "mean"], 2.)
            self.assertEqual(summary.loc["lda", "sample_std"], 1.)
            self.assertEqual(summary.loc["lda", "min"], 1.)
            self.assertEqual(summary.loc["lda", "max"], 3.)
            paired = pd.read_csv(root / "repeated_paired_differences.csv")
            paired = paired.loc[paired["metric"] == "coherence"]
            self.assertEqual(paired["bertopic_minus_lda"].tolist(), [1., -2., 0.])
            winners = pd.read_csv(root / "repeated_metric_winners.csv")
            winners = winners.loc[winners["metric"] == "coherence"].set_index("favored_model")
            self.assertEqual(winners.loc["lda", "runs"], 1)
            self.assertEqual(winners.loc["bertopic", "runs"], 1)
            self.assertEqual(winners.loc["tie", "runs"], 1)
            redundancy = pd.read_csv(root / "repeated_metric_winners.csv")
            redundancy = redundancy.loc[redundancy["metric"] == "redundant_pairs"].set_index("favored_model")
            self.assertEqual(redundancy.loc["bertopic", "runs"], 3)
            counts = pd.read_csv(root / "repeated_topic_count_frequencies.csv").set_index("model")
            self.assertEqual(counts.loc["lda", "runs"], 3)
            self.assertEqual(counts.loc["bertopic", "topic_count"], 7)
            frame = pd.read_csv(runs[0] / "comparison_summary.csv")
            frame.loc[1, "cohort_sha256"] = 999
            frame.to_csv(runs[0] / "comparison_summary.csv", index=False)
            with self.assertRaisesRegex(ValueError, "do not share"):
                real_reviews.export_statistical_summary(root, runs, None)

    def test_embedding_revision_is_pinned_and_configurable(self):
        revision = "a" * 40
        encoder = Mock(device="cpu")
        with patch.dict(os.environ, {"NLP_EMBEDDING_REVISION": revision}), \
                patch("bertopic_model.SentenceTransformer", return_value=encoder) as constructor, \
                patch("bertopic_model.torch.cuda.is_available", return_value=False):
            model = BERTopicModel()
            model._get_sentence_model()
            constructor.assert_called_once_with("all-MiniLM-L6-v2", device=None, revision=revision)
            self.assertEqual(model.embedding_revision, revision)
        with patch.dict(os.environ, {"NLP_EMBEDDING_REVISION": "main"}):
            with self.assertRaisesRegex(ValueError, "commit SHA"):
                BERTopicModel()
        with patch("bertopic_model.SentenceTransformer", side_effect=OSError("model not found")) as constructor:
            model = BERTopicModel(embedding_revision=revision)
            with self.assertRaisesRegex(RuntimeError, f"all-MiniLM-L6-v2.*{revision}") as error:
                model._get_sentence_model()
            self.assertIsInstance(error.exception.__cause__, OSError)
            self.assertEqual(constructor.call_count, 1)
            self.assertIsNone(model._sentence_model)

    def test_colab_subprocess_creates_external_ten_run_archive(self):
        source = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkout, hooks, output = root / "abtmsa", root / "hooks", root / "nlp-results"
            checkout.mkdir()
            hooks.mkdir()
            for path in [*source.glob("*.py"), source / ".gitignore", source / "requirements.txt"]:
                shutil.copy2(path, checkout / path.name)
            subprocess.run(["git", "init", "-q", str(checkout)], check=True)
            for key, value in (("user.name", "Test"), ("user.email", "test@example.invalid")):
                subprocess.run(["git", "-C", str(checkout), "config", key, value], check=True)
            subprocess.run(["git", "-C", str(checkout), "add", "."], check=True)
            subprocess.run(["git", "-C", str(checkout), "commit", "-qm", "test"], check=True)
            (hooks / "sitecustomize.py").write_text("""
import json
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import kagglehub
import pipeline
kagglehub.dataset_download = lambda *a, **k: '/synthetic.tsv'
ManifestPipeline = pipeline.AspectSentimentPipeline
class FakePipeline:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    def prepare_sampled_reviews(self, filepath, sample_per_rating, random_states):
        return list(random_states)
    def run_full_pipeline(self, **kwargs):
        from real_reviews import COMMON_ARTIFACTS, PRIMARY_ARTIFACTS
        root = self.output_dir
        seed = kwargs['prepared_data']
        for name in PRIMARY_ARTIFACTS:
            (root / name).write_bytes(b'placeholder')
        (root / 'dataset_manifest.json').write_text(json.dumps({
            'source': 'synthetic', 'seed': seed, 'samples_per_rating': 1000,
            'counts': {'raw': 100, 'final': 100}}))
        sweep = {'num_topics': [5]}
        for model in ('lda', 'bertopic'):
            for key, value in {'coherence': -1, 'diversity': .5, 'actual_topics': 5,
                               'min_topic_size': 2, 'max_topic_size': 20}.items():
                sweep[model + '_' + key] = [value]
        pd.DataFrame(sweep).to_csv(root / 'coherence_comparison.csv', index=False)
        pd.DataFrame({'model': ['LDA'], 'num_topics': [5], 'topic_id': [0],
                      'review_count': [20]}).to_csv(root / 'topic_count_sizes.csv', index=False)
        pd.DataFrame({'num_topics': [5]}).to_csv(root / 'topic_count_selection.csv', index=False)
        summaries = []
        associations = []
        for folder, mode, count in ((root, 'independent', 5), (root / 'matched_7', 'matched', 7)):
            folder.mkdir(parents=True, exist_ok=True)
            for name in COMMON_ARTIFACTS:
                (folder / name).write_bytes(b'placeholder')
            rows = pd.DataFrame([{'model': m, 'comparison_mode': mode, 'topic_count': count,
                                  'coherence': -1, 'cohort_sha256': 'shared'}
                                 for m in ('lda', 'bertopic')])
            rows.to_csv(folder / 'comparison_summary.csv', index=False)
            summaries.append(rows)
            pd.DataFrame({'model': ['lda', 'bertopic'], 'seed_1': [42, 42], 'seed_2': [43, 43],
                          'matched_jaccard': [.5, .5], 'assignment_ari': [.5, .5]}).to_csv(
                              folder / 'topic_stability.csv', index=False)
            pd.DataFrame({'model': ['lda', 'bertopic'], 'topic_id': [0, 0],
                          'keywords': ['battery', 'screen']}).to_csv(folder / 'topic_summary.csv', index=False)
            for model in ('lda', 'bertopic'):
                frame = pd.DataFrame({'topic_id': [0], 'negative_rate_difference': [.1]})
                frame.to_csv(folder / (model + '_rating_associations.csv'), index=False)
                associations.append(frame.assign(model=model, comparison_mode=mode, topic_count=count))
            manifest = ManifestPipeline.__new__(ManifestPipeline)
            manifest.output_dir = folder
            manifest.experiment_output_dir = root.parent
            manifest.df = pd.DataFrame({'text': ['battery', 'screen'], 'rating': [1, 5]})
            manifest.dataset_selection = {'source': '/synthetic.tsv', 'seed': seed}
            manifest.analysis_cohort = {'sampled_reviews': 2, 'analyzed_reviews': 2}
            manifest.preprocessor = SimpleNamespace(stop_words={'the'})
            manifest.selection = {'mode': mode, 'lda': count, 'bertopic': count}
            manifest.lda_model = SimpleNamespace(model=SimpleNamespace(num_topics=count),
                                                  random_state=42, workers=1, training_passes=10)
            umap = SimpleNamespace(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine')
            model = SimpleNamespace(umap_model=umap, hdbscan_model=SimpleNamespace(n_init=10),
                                    vectorizer_model=SimpleNamespace(stop_words='english', ngram_range=(1, 2)))
            manifest.bertopic_model = SimpleNamespace(
                model=model, training_num_topics=count, random_state=42,
                embedding_model_name='all-MiniLM-L6-v2',
                embedding_revision=pipeline.BERTopicModel().embedding_revision,
                language='english', _sentence_model=SimpleNamespace(device='cpu'))
            manifest.save_experiment_manifest()
        pd.concat(summaries).to_csv(root / 'independent_matched_summary.csv', index=False)
        pd.concat(associations).to_csv(root / 'independent_matched_associations.csv', index=False)
pipeline.AspectSentimentPipeline = FakePipeline
""")
            env = os.environ.copy()
            env["NLP_OUTPUT_DIR"] = str(output)
            env["NLP_EMBEDDING_REVISION"] = DEFAULT_EMBEDDING_REVISION
            env["PYTHONPATH"] = os.pathsep.join((str(checkout), str(hooks)))
            env["MPLBACKEND"] = "Agg"
            import sys
            result = subprocess.run(
                [sys.executable, "real_reviews.py", "--runs", "10"], cwd=checkout,
                env=env, check=True, capture_output=True, text=True,
            )
            self.assertIn(str((output / "all_results.zip").resolve()), result.stdout)
            self.assertFalse((checkout / "results_electronics").exists())
            self.assertEqual(subprocess.check_output(
                ["git", "-C", str(checkout), "status", "--porcelain"], text=True
            ), "")
            commit = subprocess.check_output(
                ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
            ).strip()
            from zipfile import ZipFile
            with ZipFile(output / "all_results.zip") as archive:
                names = set(archive.namelist())
                self.assertIsNone(archive.testzip())
                for i in range(1, 11):
                    self.assertIn(f"run_{i:03d}/matched_7/comparison_summary.csv", names)
                    for folder in (f"run_{i:03d}", f"run_{i:03d}/matched_7"):
                        manifest = json.loads(archive.read(f"{folder}/experiment_manifest.json"))
                        self.assertEqual(manifest["git_commit"], commit)
                        self.assertFalse(manifest["git_source_dirty"])
                        self.assertEqual(manifest["dataset"]["seed"], 41 + i)
                        self.assertEqual(manifest["models"]["bertopic"]["embedding_revision"],
                                         DEFAULT_EMBEDDING_REVISION)
                        self.assertEqual(manifest["experiment_configuration_sha256"],
                                         experiment_configuration_id(manifest))
                        for name, digest in manifest["source_sha256"].items():
                            self.assertEqual(digest, hashlib.sha256((checkout / name).read_bytes()).hexdigest())
                self.assertIn("experiment_results.xlsx", names)
                self.assertIn("repeated_paired_differences.csv", names)
            self.assertEqual(len([p for p in output.glob("run_*") if p.is_dir()]), 10)
            collision = subprocess.run(
                [sys.executable, "real_reviews.py", "--runs", "10"], cwd=checkout,
                env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(collision.returncode, 0)
            self.assertIn("already exists", collision.stderr)


if __name__ == "__main__":
    unittest.main()
