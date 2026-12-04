"""Electronics sweep followed by multi-metric or explicitly selected models."""

import argparse
from contextlib import contextmanager
import json
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import kagglehub
import numpy as np
import pandas as pd

from pipeline import AspectSentimentPipeline


counts = tuple(range(5, 20, 2))

COMMON_ARTIFACTS = {
    "bertopic_aspect_sentiment.csv", "bertopic_before_coherence_audit.csv",
    "bertopic_coherence_audit.csv", "bertopic_negative_drivers.csv",
    "bertopic_negative_drivers.png", "bertopic_negative_review_prevalence.csv",
    "bertopic_one_star_aspect_percentages.csv", "bertopic_positive_associations.csv",
    "bertopic_rating_associations.csv", "bertopic_representation_comparison.csv",
    "bertopic_topic_distribution.csv", "COMPARISON_REPORT.txt", "comparison_sentiment.png",
    "comparison_summary.csv", "experiment_manifest.json", "human_blinding_key.csv",
    "human_worksheet_1.csv", "human_worksheet_2.csv", "lda_aspect_sentiment.csv",
    "lda_coherence_audit.csv", "lda_negative_drivers.csv", "lda_negative_drivers.png",
    "lda_negative_review_prevalence.csv", "lda_one_star_aspect_percentages.csv",
    "lda_positive_associations.csv", "lda_rating_associations.csv",
    "lda_soft_aspect_sentiment.csv", "lda_soft_topic_distribution.csv",
    "lda_topic_distribution.csv", "one_star_aspect_comparison.csv",
    "representative_negative_reviews.csv", "representative_reviews.csv",
    "topic_count_selection_policy.json", "topic_quality.json", "topic_stability.csv",
    "topic_summary.csv",
}
PRIMARY_ARTIFACTS = COMMON_ARTIFACTS | {
    "analysis_cohort.csv", "dataset_manifest.json", "coherence_comparison.csv",
    "topic_count_sizes.csv", "topic_count_selection.csv", "topic_count_policy_comparison.csv",
    "topic_count_threshold_selection.csv",
} | {f"{model}_coherence_audit_{count}.csv" for model in ("lda", "bertopic") for count in counts}
COMBINED_ARTIFACTS = {
    "experiment_results.xlsx", "repeated_comparison_summary.csv",
    "repeated_topic_count_metrics.csv", "repeated_topic_associations.csv",
    "repeated_statistical_summary.csv", "repeated_paired_differences.csv",
    "repeated_metric_winners.csv", "repeated_topic_count_frequencies.csv",
}


@contextmanager
def open_archive_artifact(root, relative):
    """Open archive inputs without following links in their relative path."""
    if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
        descriptors = []
        try:
            current = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            descriptors.append(current)
            for part in relative.parts[:-1]:
                current = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                  dir_fd=current)
                descriptors.append(current)
            descriptor = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=current)
            with os.fdopen(descriptor, "rb") as source:
                yield source
        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)
    else:
        path = root / relative
        for parent in (path, *path.parents):
            if parent == root:
                break
            if parent.is_symlink():
                raise ValueError(f"Cannot archive symbolic link: {parent}")
        if not path.resolve(strict=True).is_relative_to(root.resolve()):
            raise ValueError(f"Artifact is outside output directory: {path}")
        with path.open("rb") as source:
            yield source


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


def positive_integer(value):
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if count < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return count


def export_repeated_results(output_dir, run_dirs, matched_count):
    """Combine completed runs without averaging unrelated topic identifiers."""
    summaries, sweeps, associations = [], [], []
    for run_number, directory in enumerate(run_dirs, start=1):
        summary_name = "independent_matched_summary.csv" if matched_count is not None else "comparison_summary.csv"
        summary = pd.read_csv(directory / summary_name)
        summary.insert(0, "run", run_number)
        summaries.append(summary)

        sweep = pd.read_csv(directory / "coherence_comparison.csv")
        sweep.insert(0, "run", run_number)
        sweeps.append(sweep)

        if matched_count is not None:
            association = pd.read_csv(directory / "independent_matched_associations.csv")
        else:
            frames = []
            for model in ("lda", "bertopic"):
                model_summary = summary.loc[summary["model"] == model]
                if len(model_summary) != 1:
                    raise ValueError(f"Run {run_number} must have one primary {model} summary.")
                frame = pd.read_csv(directory / f"{model}_rating_associations.csv")
                frame["model"] = model
                frame["comparison_mode"] = model_summary.iloc[0]["comparison_mode"]
                frame["topic_count"] = model_summary.iloc[0]["topic_count"]
                frames.append(frame)
            association = pd.concat(frames, ignore_index=True)
        association.insert(0, "run", run_number)
        associations.append(association)

    for filename, frames in (
        ("repeated_comparison_summary.csv", summaries),
        ("repeated_topic_count_metrics.csv", sweeps),
        ("repeated_topic_associations.csv", associations),
    ):
        pd.concat(frames, ignore_index=True).to_csv(output_dir / filename, index=False)
        print(f"Saved {output_dir / filename}")
    export_statistical_summary(output_dir, run_dirs, matched_count)


def export_statistical_summary(output_dir, run_dirs, matched_count):
    """Summarize paired run metrics, not individual topic identifiers."""
    frames = []
    for run_number, directory in enumerate(run_dirs, 1):
        comparisons = [(directory, "primary")]
        if matched_count is not None:
            comparisons.append((directory / f"matched_{matched_count}", "matched"))
        for path, scope in comparisons:
            frame = pd.read_csv(path / "comparison_summary.csv")
            frame.insert(0, "comparison_scope", scope)
            frame.insert(0, "run", run_number)
            frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    metrics = [name for name in (
        "coherence", "descriptor_diversity", "word_diversity",
        "mean_matched_jaccard", "mean_assignment_ari", "min_topic_size", "max_topic_size",
        "topic_count", "descriptor_count", "redundant_pairs", "analyzed_review_count",
        "excluded_empty_lda_bow", "unweighted_topic_mean_rating",
        "review_weighted_mean_rating", "review_count",
    ) if name in data]
    directions = {name: 1 for name in ("coherence", "descriptor_diversity", "word_diversity",
                                        "mean_matched_jaccard", "mean_assignment_ari")}
    directions["redundant_pairs"] = -1
    summary, pairs, frequencies = [], [], []
    for scope, group in data.groupby("comparison_scope", sort=False):
        modes = group["comparison_mode"].dropna().unique()
        if len(modes) != 1 or group["comparison_mode"].isna().any():
            raise ValueError(f"Inconsistent comparison mode for {scope}.")
        mode = modes[0]
        if "cohort_sha256" in group:
            for run, rows in group.groupby("run"):
                if rows["cohort_sha256"].isna().any() or rows["cohort_sha256"].nunique() != 1:
                    raise ValueError(f"Models in {scope} run {run} do not share an identified cohort.")
        for model, subset in group.groupby("model", sort=False):
            for metric in metrics:
                values = pd.to_numeric(subset[metric], errors="raise").replace([np.inf, -np.inf], np.nan).dropna()
                summary.append({"comparison_scope": scope, "comparison_mode": mode,
                                "model": model, "metric": metric,
                                "n": len(values), "mean": values.mean(), "sample_std": values.std(ddof=1),
                                "min": values.min(), "max": values.max()})
            for count, frequency in subset["topic_count"].value_counts().sort_index().items():
                frequencies.append({"comparison_scope": scope, "comparison_mode": mode, "model": model,
                                    "topic_count": count, "runs": int(frequency)})
        if group.duplicated(["run", "model"]).any():
            raise ValueError(f"Duplicate model comparison for {scope}.")
        for metric in metrics:
            pivot = group.pivot(index="run", columns="model", values=metric)
            if not {"lda", "bertopic"}.issubset(pivot.columns):
                raise ValueError(f"Both models are required for {scope}.")
            for run, row in pivot.iterrows():
                lda, bert = row["lda"], row["bertopic"]
                difference = bert - lda if pd.notna(bert) and pd.notna(lda) else np.nan
                if not np.isfinite(difference):
                    difference = np.nan
                direction = directions.get(metric)
                winner = ("unavailable" if pd.isna(difference) else "not_ranked" if direction is None else
                          "bertopic" if difference * direction > 0 else
                          "lda" if difference * direction < 0 else "tie")
                pairs.append({"comparison_scope": scope, "comparison_mode": mode, "run": run, "metric": metric,
                              "lda": lda, "bertopic": bert, "bertopic_minus_lda": difference,
                              "favored_model": winner})
    paired = pd.DataFrame(pairs, columns=["comparison_scope", "comparison_mode", "run", "metric", "lda",
                                          "bertopic", "bertopic_minus_lda", "favored_model"])
    winners = pd.DataFrame([
        {"comparison_scope": scope, "comparison_mode": mode, "metric": metric, "favored_model": winner,
         "runs": int((group["favored_model"] == winner).sum())}
        for (scope, mode, metric), group in paired.groupby(
            ["comparison_scope", "comparison_mode", "metric"], sort=False)
        for winner in ("lda", "bertopic", "tie", "unavailable", "not_ranked")
    ], columns=["comparison_scope", "comparison_mode", "metric", "favored_model", "runs"])
    for name, frame in (
        ("repeated_statistical_summary.csv", pd.DataFrame(summary)),
        ("repeated_paired_differences.csv", paired),
        ("repeated_metric_winners.csv", winners),
        ("repeated_topic_count_frequencies.csv", pd.DataFrame(frequencies)),
    ):
        frame.to_csv(output_dir / name, index=False)


def export_results_spreadsheet(output_dir, run_dirs, matched_count):
    """Export run-level tables without aggregating unrelated topics."""
    tables = {name: [] for name in (
        "runs", "comparison", "sweep", "sweep_sizes", "selection",
        "stability", "associations", "topics",
    )}

    def add(name, frame, run_number, seed):
        frame = frame.copy()
        frame.insert(0, "sampling_seed", str(seed))
        frame.insert(0, "run", run_number)
        tables[name].append(frame)

    for run_number, directory in enumerate(run_dirs, start=1):
        with (directory / "dataset_manifest.json").open(encoding="utf-8") as file:
            manifest = json.load(file)
        seed = manifest["seed"]
        add("runs", pd.DataFrame([{
            "source": manifest["source"], "samples_per_rating": manifest["samples_per_rating"],
            **manifest["counts"],
        }]), run_number, seed)
        sweep = pd.read_csv(directory / "coherence_comparison.csv")
        metrics = ("coherence", "diversity", "actual_topics", "min_topic_size", "max_topic_size")
        for model in ("lda", "bertopic"):
            columns = {f"{model}_{metric}": metric for metric in metrics}
            frame = sweep[["num_topics", *columns]].rename(columns=columns)
            frame.insert(0, "model", model)
            add("sweep", frame, run_number, seed)
        sizes = pd.read_csv(directory / "topic_count_sizes.csv")
        sizes["model"] = sizes["model"].str.lower()
        add("sweep_sizes", sizes, run_number, seed)
        add("selection", pd.read_csv(directory / "topic_count_selection.csv"), run_number, seed)

        comparisons = [(directory, "primary")]
        if matched_count is not None:
            comparisons.append((directory / f"matched_{matched_count}", "matched"))
        for comparison_dir, scope in comparisons:
            comparison = pd.read_csv(comparison_dir / "comparison_summary.csv")
            comparison.insert(0, "comparison_scope", scope)
            add("comparison", comparison, run_number, seed)
            reference = comparison[["model", "comparison_mode", "topic_count"]]
            for name, filename in (("stability", "topic_stability.csv"),
                                   ("topics", "topic_summary.csv")):
                frame = pd.read_csv(comparison_dir / filename).merge(
                    reference, on="model", how="left", validate="many_to_one"
                )
                if frame["comparison_mode"].isna().any() or frame["topic_count"].isna().any():
                    raise ValueError(f"{filename} contains a model missing from its comparison summary.")
                frame.insert(0, "comparison_scope", scope)
                add(name, frame, run_number, seed)
            for model in ("lda", "bertopic"):
                metadata = reference.loc[reference["model"] == model]
                if len(metadata) != 1:
                    raise ValueError(f"Expected exactly one {model} comparison in {comparison_dir}.")
                frame = pd.read_csv(comparison_dir / f"{model}_rating_associations.csv")
                frame.insert(0, "topic_count", int(metadata.iloc[0]["topic_count"]))
                frame.insert(0, "model", model)
                frame.insert(0, "comparison_mode", metadata.iloc[0]["comparison_mode"])
                frame.insert(0, "comparison_scope", scope)
                add("associations", frame, run_number, seed)

    if len(run_dirs) > 1:
        for sheet, filename in (
            ("statistics", "repeated_statistical_summary.csv"),
            ("paired_differences", "repeated_paired_differences.csv"),
            ("metric_winners", "repeated_metric_winners.csv"),
            ("count_frequencies", "repeated_topic_count_frequencies.csv"),
        ):
            tables[sheet] = [pd.read_csv(output_dir / filename)]

    output = output_dir / "experiment_results.xlsx"
    with NamedTemporaryFile(dir=output_dir, suffix=".xlsx", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with pd.ExcelWriter(temporary_path, engine="openpyxl") as writer:
            for name, frames in tables.items():
                frame = pd.concat(frames, ignore_index=True)
                frame.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 0))
                sheet = writer.sheets[name]
                sheet.auto_filter.ref = sheet.dimensions
                for row in sheet.iter_rows():
                    for cell in row:
                        if cell.data_type == "f":
                            cell.data_type = "s"
        os.replace(temporary_path, output)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved {output}")


def export_results_archive(output_dir, run_dirs, matched_count):
    """Package the current run outputs and consolidated tables in one archive."""
    output_dir = Path(output_dir).absolute()
    run_dirs = [Path(directory).absolute() for directory in run_dirs]
    output = output_dir / "all_results.zip"
    if output.exists():
        raise FileExistsError(f"Results archive already exists: {output}")
    if not run_dirs or len(set(run_dirs)) != len(run_dirs):
        raise ValueError("Archive requires distinct run directories.")
    if matched_count is not None and (not isinstance(matched_count, int) or matched_count < 2):
        raise ValueError("Matched topic count must be an integer of at least 2.")
    if output_dir.is_symlink() or not output_dir.is_dir():
        raise ValueError(f"Output directory is missing or is a symbolic link: {output_dir}")
    single = len(run_dirs) == 1 and run_dirs[0] == output_dir
    expected = {output_dir / name for name in (
        {"experiment_results.xlsx"} if single else COMBINED_ARTIFACTS
    )}
    for directory in run_dirs:
        if not single and directory.parent != output_dir:
            raise ValueError(f"Run directory must be directly under {output_dir}: {directory}")
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"Run directory is missing or is a symbolic link: {directory}")
        expected.update(directory / name for name in PRIMARY_ARTIFACTS)
        if matched_count is not None:
            expected.update(directory / name for name in (
                "independent_matched_summary.csv", "independent_matched_associations.csv"
            ))
            matched_dir = directory / f"matched_{matched_count}"
            if matched_dir.is_symlink() or not matched_dir.is_dir():
                raise ValueError(f"Matched results directory is missing or is a symbolic link: {matched_dir}")
            expected.update(matched_dir / name for name in COMMON_ARTIFACTS)
    for path in sorted(expected):
        if path.is_symlink():
            raise ValueError(f"Cannot archive symbolic link: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Required experiment artifact is missing or is not a file: {path}")

    with NamedTemporaryFile(dir=output_dir, suffix=".zip", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with ZipFile(temporary_path, "w", compression=ZIP_DEFLATED) as archive:
            for path in sorted(expected):
                relative = path.relative_to(output_dir)
                with open_archive_artifact(output_dir, relative) as source, \
                        archive.open(relative.as_posix(), "w") as target:
                    shutil.copyfileobj(source, target)
        with ZipFile(temporary_path, "r") as archive:
            if set(archive.namelist()) != {path.relative_to(output_dir).as_posix() for path in expected}:
                raise ValueError("Incomplete results archive: artifact list does not match expected files.")
            corrupt = archive.testzip()
            if corrupt:
                raise ValueError(f"Incomplete results archive: corrupt artifact {corrupt}.")
        os.link(temporary_path, output)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"\nAll results archive: {output.resolve()}")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=positive_integer, default=1,
                        help="number of complete real-review experiments (default: 1)")
    parser.add_argument("--base-seed", "--sampling-seed", dest="sampling_seed", type=int, default=42,
                        help="starting sampling seed (default: 42); model seeds remain fixed")
    parser.add_argument("--output-dir", help="results directory (overrides NLP_OUTPUT_DIR)")
    args = parser.parse_args(argv)

    shared = selected_count("NLP_FINAL_TOPIC_COUNT")
    lda_count = selected_count("NLP_LDA_TOPIC_COUNT")
    bertopic_count = selected_count("NLP_BERTOPIC_TOPIC_COUNT")
    mode = os.environ.get("NLP_TOPIC_SELECTION_MODE", "independent")
    if mode not in {"independent", "matched"}:
        raise ValueError("NLP_TOPIC_SELECTION_MODE must be 'independent' or 'matched'.")
    matched_count = selected_count("NLP_MATCHED_TOPIC_COUNT")
    if matched_count is None and mode == "independent":
        matched_count = 7

    output_value = args.output_dir if args.output_dir is not None else os.environ.get(
        "NLP_OUTPUT_DIR", "results_electronics"
    )
    if not output_value or not output_value.strip():
        raise ValueError("Output directory must not be empty.")
    output_dir = Path(output_value).expanduser().resolve()
    existing_parent = output_dir
    while not existing_parent.exists() and existing_parent != existing_parent.parent:
        existing_parent = existing_parent.parent
    if not existing_parent.is_dir():
        raise NotADirectoryError(f"Output directory parent is not a directory: {existing_parent}")
    run_dirs = ([output_dir] if args.runs == 1 else [
        output_dir / f"run_{run_number:03d}" for run_number in range(1, args.runs + 1)
    ])
    if args.runs > 1:
        output_files = [
            output_dir / "repeated_comparison_summary.csv",
            output_dir / "repeated_topic_count_metrics.csv",
            output_dir / "repeated_topic_associations.csv",
            output_dir / "repeated_statistical_summary.csv",
            output_dir / "repeated_paired_differences.csv",
            output_dir / "repeated_metric_winners.csv",
            output_dir / "repeated_topic_count_frequencies.csv",
        ]
        existing = [path for path in [*run_dirs, *output_files]
                    if path.exists() or path.is_symlink()]
        if existing:
            raise FileExistsError(f"Repeated-run output already exists: {existing[0]}")
    workbook = output_dir / "experiment_results.xlsx"
    if workbook.exists() or workbook.is_symlink():
        raise FileExistsError(f"Experiment workbook already exists: {workbook}")
    archive = output_dir / "all_results.zip"
    if archive.exists() or archive.is_symlink():
        raise FileExistsError(f"Results archive already exists: {archive}")
    if args.runs == 1:
        reserved = [output_dir / name for name in sorted(PRIMARY_ARTIFACTS)]
        if matched_count is not None:
            reserved.extend(output_dir / name for name in (
                f"matched_{matched_count}", "independent_matched_summary.csv",
                "independent_matched_associations.csv",
            ))
        existing = next((path for path in reserved if path.exists() or path.is_symlink()), None)
        if existing is not None:
            raise FileExistsError(
                f"Experiment output already exists: {existing}. Use a fresh output directory."
            )

    print("Fetching Amazon Electronics reviews from Kaggle...")
    reviews_path = kagglehub.dataset_download(
        "cynthiarempel/amazon-us-customer-reviews-dataset",
        path="amazon_reviews_us_Electronics_v1_00.tsv",
    )
    print(f"Review data: {reviews_path}")

    pipeline = AspectSentimentPipeline(output_dir=str(output_dir))
    pipeline.experiment_output_dir = output_dir
    print("Scanning reviews and preparing seeded samples...")
    samples = pipeline.prepare_sampled_reviews(
        reviews_path, sample_per_rating=1000,
        random_states=range(args.sampling_seed, args.sampling_seed + args.runs),
    )
    if args.runs > 1:
        pipeline.output_dir = run_dirs[0]
        pipeline.output_dir.mkdir(parents=True, exist_ok=True)
    for run_number, directory in enumerate(run_dirs, start=1):
        if args.runs > 1:
            print(f"\nRunning experiment {run_number} of {args.runs}...")
        if run_number > 1:
            pipeline = AspectSentimentPipeline(output_dir=str(directory))
            pipeline.experiment_output_dir = output_dir
        options = dict(
            filepath=reviews_path, use_demo=False, num_topics=shared,
            lda_num_topics=lda_count, bertopic_num_topics=bertopic_count,
            selection_mode=mode, sample_per_rating=1000, optimize_lda=True,
            matched_topic_count=matched_count, prepared_data=samples[run_number - 1],
        )
        pipeline.run_full_pipeline(**options)
    if args.runs > 1:
        export_repeated_results(output_dir, run_dirs, matched_count)
    export_results_spreadsheet(output_dir, run_dirs, matched_count)
    export_results_archive(output_dir, run_dirs, matched_count)


if __name__ == "__main__":
    main()
