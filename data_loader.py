
"""
Data loading and utilities for Amazon customer reviews.

Expected standardized output:
    text:   Review text
    rating: Numeric star rating from 1 to 5

The loader accepts several common Amazon/Kaggle column-name variants.
It does not perform text preprocessing; that is handled separately by
TextPreprocessor.
"""

import csv
import hashlib
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


class AmazonReviewsDataLoader:
    """Loads, validates, samples, and summarizes Amazon review data."""

    TEXT_COLUMN_ALIASES = (
        "text",
        "review_text",
        "review_body",
        "review_body_text",
        "review text",
        "review body",
    )

    RATING_COLUMN_ALIASES = (
        "rating",
        "star_rating",
        "stars",
        "star rating",
    )

    @classmethod
    def sample_complete_file(cls, filepath, samples_per_rating=1000,
                             random_state=42, chunksize=50000):
        """Validate and hash-sample the complete file independently of row order."""
        return cls.sample_complete_file_many(
            filepath, samples_per_rating=samples_per_rating,
            random_states=(random_state,), chunksize=chunksize,
        )[0]

    @classmethod
    def sample_complete_file_many(cls, filepath, samples_per_rating=1000,
                                  random_states=(42,), chunksize=50000,
                                  preprocessor=None):
        """Validate once and produce order-independent samples for multiple seeds.

        If supplied, the preprocessor processes each valid unique review once
        before sampling. Samples retain both resulting text representations.
        """
        if samples_per_rating < 1:
            raise ValueError("samples_per_rating must be at least 1.")
        random_states = tuple(random_states)
        if not random_states or len(set(random_states)) != len(random_states):
            raise ValueError("random_states must contain distinct seeds.")
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Review data file not found: {path}")
        options = {}
        if path.suffix.lower() == ".tsv":
            options.update(sep="\t", quoting=csv.QUOTE_NONE)
        aliases = set(cls.TEXT_COLUMN_ALIASES + cls.RATING_COLUMN_ALIASES)
        counts = dict(raw=0, missing_text=0, empty_text=0,
                      invalid_rating=0, duplicates=0, valid_unique=0)
        seen = set()
        candidates = [[] for _ in random_states]
        for chunk in pd.read_csv(path, usecols=lambda name: name.strip().lower() in aliases,
                                 chunksize=chunksize, **options):
            text_col = cls._find_column(chunk, cls.TEXT_COLUMN_ALIASES, "review text")
            rating_col = cls._find_column(chunk, cls.RATING_COLUMN_ALIASES, "star rating")
            counts["raw"] += len(chunk)
            valid = []
            for text, rating in zip(chunk[text_col], chunk[rating_col]):
                if pd.isna(text):
                    counts["missing_text"] += 1
                    continue
                text = str(text).strip()
                if not text:
                    counts["empty_text"] += 1
                    continue
                numeric = pd.to_numeric(rating, errors="coerce")
                if pd.isna(numeric) or numeric not in (1, 2, 3, 4, 5):
                    counts["invalid_rating"] += 1
                    continue
                rating = int(numeric)
                review_id = hashlib.sha256(
                    f"{rating}\0{text}".encode("utf-8")
                ).hexdigest()
                if review_id in seen:
                    counts["duplicates"] += 1
                    continue
                seen.add(review_id)
                counts["valid_unique"] += 1
                valid.append((review_id, text, rating))
            if not valid:
                continue
            frame = pd.DataFrame(valid, columns=["review_id", "text", "rating"])
            if preprocessor is not None:
                frame = preprocessor.process_reviews_df(frame, text_column="text")
                print(f"Preprocessed {counts['valid_unique']} valid unique reviews.", flush=True)
            records = frame.to_dict("records")
            for index, random_state in enumerate(random_states):
                for record in records:
                    priority = hashlib.sha256(
                        f"{random_state}\0{record['review_id']}".encode("ascii")
                    ).hexdigest()
                    candidates[index].append((priority, record["review_id"], record))
                candidates[index].sort(key=lambda item: (item[0], item[1]))
                per_rating = {rating: 0 for rating in range(1, 6)}
                kept = []
                for item in candidates[index]:
                    rating = item[2]["rating"]
                    if per_rating[rating] < samples_per_rating:
                        kept.append(item)
                        per_rating[rating] += 1
                candidates[index] = kept
        if not seen:
            raise ValueError("No valid reviews remain after cleaning.")
        samples = []
        for random_state, selected in zip(random_states, candidates):
            result = pd.DataFrame([item[2] for item in selected]).drop(columns="review_id")
            manifest = {
                "source": str(path.resolve()), "seed": random_state,
                "samples_per_rating": samples_per_rating,
                "id_definition": "sha256 of integer rating, NUL, stripped text (UTF-8)",
                "selection": "lowest sha256(seed, NUL, review_id) per rating",
                "counts": {**counts, "final": len(result)},
                "review_ids": [item[1] for item in selected],
            }
            if preprocessor is not None:
                manifest["preprocessing_scope"] = "all_valid_unique_reviews_before_sampling"
            samples.append((result, manifest))
        return samples

    @staticmethod
    def _normalized_column_lookup(df: pd.DataFrame) -> dict:
        """Map normalized column names to their original names."""
        return {
            str(column).strip().lower(): column
            for column in df.columns
        }

    @classmethod
    def _find_column(
        cls,
        df: pd.DataFrame,
        aliases: tuple,
        description: str,
    ):
        """Find the first matching column using case-insensitive aliases."""
        lookup = cls._normalized_column_lookup(df)

        for alias in aliases:
            column = lookup.get(alias.lower())
            if column is not None:
                return column

        raise ValueError(
            f"Could not identify the {description} column. "
            f"Accepted names: {', '.join(aliases)}. "
            f"Available columns: {list(df.columns)}"
        )

    @classmethod
    def load_from_csv(
        cls,
        filepath: str,
        nrows: Optional[int] = None,
        encoding: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Load reviews from a CSV or TSV file and standardize the required columns.

        Args:
            filepath: Path to the source CSV or TSV.
            nrows: Optional maximum number of rows to read.
            encoding: Optional file encoding. If omitted, pandas uses its
                default encoding.

        Returns:
            DataFrame containing standardized 'text' and 'rating' columns.

        Notes:
            The loader accepts common Amazon review fields such as
            review_body and star_rating. If the source contains multiple
            product categories, filter it to the desired category before
            running the analysis.
        """
        if nrows is not None and nrows < 1:
            raise ValueError("nrows must be a positive integer or None.")

        filepath = Path(filepath)

        if not filepath.is_file():
            raise FileNotFoundError(
                f"Review data file not found: {filepath}"
            )

        read_options = {"nrows": nrows}
        if filepath.suffix.lower() == ".tsv":
            read_options.update(sep="\t", quoting=csv.QUOTE_NONE)
        if encoding is not None:
            read_options["encoding"] = encoding

        df = pd.read_csv(filepath, **read_options)

        if df.empty:
            raise ValueError(f"The review file contains no rows: {filepath}")

        text_column = cls._find_column(
            df,
            cls.TEXT_COLUMN_ALIASES,
            "review text",
        )
        rating_column = cls._find_column(
            df,
            cls.RATING_COLUMN_ALIASES,
            "star rating",
        )

        standardized = pd.DataFrame({
            "text": df[text_column],
            "rating": df[rating_column],
        })

        original_count = len(standardized)

        # Remove missing and blank review text.
        standardized["text"] = standardized["text"].fillna("").astype(str)
        standardized["text"] = standardized["text"].str.strip()
        standardized = standardized[
            standardized["text"].str.len() > 0
        ].copy()

        # Convert ratings to numeric and retain valid integer star ratings.
        standardized["rating"] = pd.to_numeric(
            standardized["rating"],
            errors="coerce",
        )

        standardized = standardized.dropna(subset=["rating"]).copy()

        valid_rating_mask = (
            standardized["rating"].between(1, 5)
            & np.isclose(
                standardized["rating"] % 1,
                0,
            )
        )
        standardized = standardized[valid_rating_mask].copy()
        standardized["rating"] = standardized["rating"].astype(int)

        standardized = standardized.reset_index(drop=True)

        if standardized.empty:
            raise ValueError(
                "No valid reviews remain after cleaning. "
                "Check the source text and rating columns."
            )

        removed_count = original_count - len(standardized)

        print(f"Loaded {len(standardized):,} valid reviews.")
        print(f"Removed {removed_count:,} invalid or empty rows.")
        print(
            "Rating distribution:\n"
            f"{standardized['rating'].value_counts().sort_index()}"
        )

        return standardized

    @staticmethod
    def sample_by_rating(
        df: pd.DataFrame,
        samples_per_rating: int = 1000,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """
        Sample up to a fixed number of reviews from each star rating.

        This creates a balanced sample when every rating has enough
        observations. If a rating has fewer observations than requested,
        all available observations for that rating are retained.

        Args:
            df: DataFrame containing 'text' and 'rating'.
            samples_per_rating: Maximum number of reviews per rating.
            random_state: Seed for reproducible sampling.

        Returns:
            Sampled and shuffled DataFrame.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame.")

        required_columns = {"text", "rating"}
        missing = required_columns.difference(df.columns)

        if missing:
            raise ValueError(
                f"DataFrame is missing required columns: {sorted(missing)}"
            )

        if samples_per_rating < 1:
            raise ValueError("samples_per_rating must be at least 1.")

        if df.empty:
            raise ValueError("Cannot sample an empty dataframe.")

        sampled_groups = []

        for rating, group in df.groupby("rating", sort=True):
            sample_count = min(len(group), samples_per_rating)

            sampled_groups.append(
                group.sample(
                    n=sample_count,
                    random_state=random_state,
                )
            )

        if not sampled_groups:
            raise ValueError("No rating groups were available for sampling.")

        sampled = pd.concat(sampled_groups, ignore_index=True)

        # Shuffle the combined sample while preserving reproducibility.
        sampled = sampled.sample(
            frac=1,
            random_state=random_state,
        ).reset_index(drop=True)

        print(f"Sampled dataset: {len(sampled):,} reviews.")
        print(
            "Rating distribution:\n"
            f"{sampled['rating'].value_counts().sort_index()}"
        )

        return sampled

    @staticmethod
    def create_demo_dataset(
        num_samples: int = 100,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """
        Create a reproducible synthetic electronics-review dataset.

        This dataset is intended only for testing the software pipeline.
        It is not real Amazon data and must not be used to support
        research conclusions.

        Args:
            num_samples: Number of synthetic reviews to generate.
            random_state: Seed for reproducible generation.

        Returns:
            DataFrame containing 'text' and 'rating'.
        """
        if num_samples < 1:
            raise ValueError("num_samples must be at least 1.")

        demo_reviews = [
            # Positive reviews
            (
                "This phone is amazing! Fast processor, beautiful display, "
                "and excellent battery life.",
                5,
            ),
            (
                "Great quality and fast shipping. Highly recommend!",
                5,
            ),
            (
                "The screen quality is incredible. Worth every penny.",
                5,
            ),
            (
                "Fast charging and reliable performance. Love it!",
                5,
            ),
            (
                "The camera takes excellent pictures and the battery "
                "lasts all day.",
                5,
            ),
            (
                "Comfortable design, responsive touchscreen, and "
                "great overall performance.",
                5,
            ),

            # Four-star reviews
            (
                "Pretty good phone. Minor issues with the camera.",
                4,
            ),
            (
                "Excellent build quality and decent performance.",
                4,
            ),
            (
                "The display looks great, although charging is a little slow.",
                4,
            ),
            (
                "Works well overall. The battery could last longer.",
                4,
            ),

            # Three-star reviews
            (
                "Good phone but battery life could be better. Overall okay.",
                3,
            ),
            (
                "Works fine but expensive. Average performance.",
                3,
            ),
            (
                "The screen is acceptable, but the speakers are disappointing.",
                3,
            ),
            (
                "Mixed experience. Good camera, but the device gets warm.",
                3,
            ),

            # Two-star reviews
            (
                "Overheats constantly during use. Not worth the price.",
                2,
            ),
            (
                "The display is too dim and has dead pixels.",
                2,
            ),
            (
                "Battery drains quickly and charging takes too long.",
                2,
            ),
            (
                "The buttons feel cheap and the device freezes frequently.",
                2,
            ),

            # One-star reviews
            (
                "Battery drains too quickly. Very disappointed.",
                1,
            ),
            (
                "Screen cracked after one week. Terrible build quality.",
                1,
            ),
            (
                "Slow processor, keeps lagging. Waste of money.",
                1,
            ),
            (
                "The device stopped working after a few days.",
                1,
            ),
            (
                "The charger broke immediately and customer support was unhelpful.",
                1,
            ),
        ]

        rng = np.random.default_rng(random_state)

        selected_indices = rng.integers(
            low=0,
            high=len(demo_reviews),
            size=num_samples,
        )

        selected_reviews = [
            demo_reviews[index] for index in selected_indices
        ]

        df = pd.DataFrame(
            selected_reviews,
            columns=["text", "rating"],
        )

        # Shuffle reproducibly.
        df = df.sample(
            frac=1,
            random_state=random_state,
        ).reset_index(drop=True)

        return df

    @staticmethod
    def save_processed_data(
        df: pd.DataFrame,
        output_path: str,
    ) -> None:
        """Save a dataframe to CSV, creating parent directories as needed."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(output_path, index=False, encoding="utf-8")
        print(f"Saved {len(df):,} rows to {output_path}")

    @staticmethod
    def get_review_statistics(df: pd.DataFrame) -> dict:
        """
        Calculate basic descriptive statistics for a review dataset.

        Returns:
            Dictionary containing dataset size, rating statistics,
            text length statistics, and rating distribution.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame.")

        required_columns = {"text", "rating"}
        missing = required_columns.difference(df.columns)

        if missing:
            raise ValueError(
                f"DataFrame is missing required columns: {sorted(missing)}"
            )

        if df.empty:
            raise ValueError("Cannot calculate statistics for an empty dataset.")

        text_lengths = df["text"].fillna("").astype(str).str.len()
        word_counts = (
            df["text"]
            .fillna("")
            .astype(str)
            .str.split()
            .str.len()
        )

        rating_distribution = (
            df["rating"]
            .value_counts()
            .sort_index()
            .to_dict()
        )

        return {
            "total_reviews": int(len(df)),
            "avg_rating": float(df["rating"].mean()),
            "median_rating": float(df["rating"].median()),
            "avg_text_length": float(text_lengths.mean()),
            "avg_word_count": float(word_counts.mean()),
            "rating_distribution": rating_distribution,
        }
