
"""
Sentiment and aspect synthesis module.
Maps review ratings to extracted topics and computes aspect-level sentiment.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns


class AspectSentimentAnalyzer:
    """Analyzes sentiment at aspect/topic level."""

    @staticmethod
    def dominant_assignments(frame):
        """Convert each nonempty distribution to one deterministic assignment."""
        columns = [c for c in frame.columns if c.startswith("topic_")]
        if not columns:
            raise ValueError("No topic columns supplied.")
        values = frame[columns].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(values.to_numpy()).all() or (values < 0).any().any():
            raise ValueError("Topic weights must be finite and nonnegative.")
        if (values.sum(axis=1) <= 0).any():
            raise ValueError("Every review must have an assigned topic.")
        result = frame.copy()
        winners = values.to_numpy().argmax(axis=1)
        result[columns] = np.eye(len(columns), dtype=int)[winners]
        return result

    @staticmethod
    def compute_aspect_sentiment_distribution(
        topic_dist_df: pd.DataFrame,
        topic_columns: List[str] = None
    ) -> pd.DataFrame:
        """
        Compute sentiment distribution for each aspect/topic.

        Args:
            topic_dist_df: DataFrame with topic probabilities and ratings
            topic_columns: List of topic column names (e.g., ['topic_0', 'topic_1', ...])

        Returns:
            DataFrame with sentiment statistics per topic
        """
        if topic_columns is None:
            topic_columns = [
                col for col in topic_dist_df.columns
                if col.startswith('topic_')
            ]

        results = []

        for topic_col in topic_columns:
            topic_id = int(topic_col.split('_')[1])

            # Get average rating for documents where this topic dominates.
            # A topic is considered present if its probability is > 0.1.
            threshold = 0.1
            topic_documents = topic_dist_df[
                topic_dist_df[topic_col] > threshold
            ]

            if len(topic_documents) > 0:
                avg_rating = topic_documents['rating'].mean()
                median_rating = topic_documents['rating'].median()
                std_rating = topic_documents['rating'].std()
                count_1star = (topic_documents['rating'] == 1).sum()
                count_5star = (topic_documents['rating'] == 5).sum()

                results.append({
                    'topic_id': topic_id,
                    'avg_rating': avg_rating,
                    'median_rating': median_rating,
                    'std_rating': std_rating,
                    'count_docs': len(topic_documents),
                    'count_1star': count_1star,
                    'count_5star': count_5star,
                    'pct_1star': (
                        count_1star / len(topic_documents)
                    ) * 100,
                    'pct_5star': (
                        count_5star / len(topic_documents)
                    ) * 100,
                    'negative_sentiment_score': 1 - (avg_rating / 5.0)
                })

        if not results:
            return pd.DataFrame()

        return pd.DataFrame(results).sort_values(
            'negative_sentiment_score',
            ascending=False
        )

    @staticmethod
    def calculate_one_star_aspect_percentages(
        topic_dist_df: pd.DataFrame,
        topic_columns: List[str] = None,
        threshold: float = 0.05
    ) -> pd.DataFrame:
        """
        Calculate the percentage of all one-star reviews associated
        with each topic/aspect.

        Args:
            topic_dist_df: DataFrame containing topic assignments
                           and review ratings.
            topic_columns: Optional list of topic columns.
            threshold: Minimum topic probability required to consider
                       a review associated with a topic.

        Returns:
            DataFrame containing the number and percentage of
            one-star reviews associated with each topic.
        """

        if topic_columns is None:
            topic_columns = [
                col for col in topic_dist_df.columns
                if col.startswith('topic_')
            ]

        if 'rating' not in topic_dist_df.columns:
            raise ValueError(
                "topic_dist_df must contain a 'rating' column."
            )

        if not topic_columns:
            return pd.DataFrame(columns=[
                'topic_id',
                'count_1star_reviews',
                'total_1star_reviews',
                'pct_of_one_star_reviews'
            ])

        # Isolate one-star reviews.
        one_star_reviews = topic_dist_df[
            topic_dist_df['rating'] == 1
        ]

        # Handle datasets without one-star reviews.
        if one_star_reviews.empty:
            return pd.DataFrame(columns=[
                'topic_id',
                'count_1star_reviews',
                'total_1star_reviews',
                'pct_of_one_star_reviews'
            ])

        results = []

        for topic_col in topic_columns:
            if topic_col not in topic_dist_df.columns:
                raise ValueError(
                    f"Topic column '{topic_col}' was not found."
                )

            topic_id = int(topic_col.split('_')[1])

            # Find one-star reviews associated with this topic.
            matching_reviews = one_star_reviews[
                one_star_reviews[topic_col] > threshold
            ]

            count = len(matching_reviews)

            results.append({
                'topic_id': topic_id,
                'count_1star_reviews': count,
                'total_1star_reviews': len(one_star_reviews),
                'pct_of_one_star_reviews': (
                    count / len(one_star_reviews)
                ) * 100
            })

        results_df = pd.DataFrame(results)

        return results_df.sort_values(
            'pct_of_one_star_reviews',
            ascending=False
        ).reset_index(drop=True)

    @staticmethod
    def identify_negative_drivers(
        topic_dist_df: pd.DataFrame,
        aspect_sentiment_df: pd.DataFrame,
        topic_keywords: Dict[int, List[Tuple[str, float]]] = None,
        threshold_stars: int = 2
    ) -> pd.DataFrame:
        """
        Describe topic-level associations with negative ratings in the sample.

        Args:
            topic_dist_df: DataFrame with topic probabilities and ratings
            aspect_sentiment_df: DataFrame from compute_aspect_sentiment_distribution
            topic_keywords: Dict mapping topic_id to list of (keyword, weight) tuples
            threshold_stars: Ratings <= this value are considered negative

        Returns:
            DataFrame ranking topics by their association with negative reviews
        """
        if threshold_stars not in (1, 2, 3, 4, 5):
            raise ValueError("threshold_stars must be an integer from 1 to 5.")
        ratings = pd.to_numeric(topic_dist_df["rating"], errors="raise")
        if not np.isfinite(ratings).all() or not ratings.isin([1, 2, 3, 4, 5]).all():
            raise ValueError("Ratings must be integer values from 1 to 5.")
        negative_mask = ratings <= threshold_stars
        negative_reviews = topic_dist_df[negative_mask]

        def wilson(count, total):
            if not total:
                return (np.nan, np.nan)
            p = count / total
            z = 1.959963984540054
            denom = 1 + z*z/total
            center = (p + z*z/(2*total))/denom
            half = z*np.sqrt(p*(1-p)/total + z*z/(4*total*total))/denom
            return center-half, center+half

        results = []

        sentiment_by_topic = aspect_sentiment_df.set_index("topic_id") if not aspect_sentiment_df.empty else None
        topic_columns = [column for column in topic_dist_df if column.startswith("topic_")]
        for topic_col in topic_columns:
            topic_id = int(topic_col.split("_")[1])

            # Average topic prominence in negative reviews.
            avg_topic_prominence = negative_reviews[topic_col].mean()

            # Percentage of negative reviews where this topic is mentioned.
            topic_present = (
                negative_reviews[topic_col] > 0.05
            ).sum()

            pct_negative_with_topic = (
                topic_present / len(negative_reviews) * 100
                if len(negative_reviews) else np.nan
            )
            inside = topic_dist_df[topic_col] > 0.05
            n_in, n_out = int(inside.sum()), int((~inside).sum())
            neg = negative_mask
            in_count, out_count = int((neg & inside).sum()), int((neg & ~inside).sum())
            p_in = in_count / n_in if n_in else np.nan
            p_out = out_count / n_out if n_out else np.nan
            in_low, in_high = wilson(in_count, n_in)
            out_low, out_high = wilson(out_count, n_out)
            difference = p_in - p_out
            # Newcombe interval using Wilson score intervals for independent groups.
            diff_low = difference - np.sqrt((p_in-in_low)**2 + (out_high-p_out)**2)
            diff_high = difference + np.sqrt((in_high-p_in)**2 + (p_out-out_low)**2)
            if not np.isfinite(difference):
                classification = "unestimable"
            elif diff_low > 0:
                classification = "positive_interval"
            elif diff_high < 0:
                classification = "negative_interval"
            else:
                classification = "uncertain"
            keywords = ""
            if topic_keywords and topic_id in topic_keywords:
                top_keywords = [
                    kw[0] for kw in topic_keywords[topic_id][:5]
                ]
                keywords = ", ".join(top_keywords)

            results.append({
                'topic_id': topic_id,
                'keywords': keywords,
                'avg_prominence_in_negative': avg_topic_prominence,
                'pct_negative_reviews': pct_negative_with_topic,
                'avg_rating': (sentiment_by_topic.loc[topic_id, "avg_rating"]
                               if sentiment_by_topic is not None and topic_id in sentiment_by_topic.index
                               else np.nan),
                'count_negative_mentions': topic_present,
                'review_count': n_in,
                'other_review_count': n_out,
                'negative_review_count': len(negative_reviews),
                'negative_other_count': out_count,
                'topic_prevalence': n_in / len(topic_dist_df),
                'p_negative_given_topic': p_in,
                'p_negative_given_not_topic': p_out,
                'negative_rate_difference': difference,
                'point_estimate_positive': bool(difference > 0) if np.isfinite(difference) else np.nan,
                'is_negative_association': classification == "positive_interval",
                'association_class': classification,
                'difference_ci_lower': diff_low,
                'difference_ci_upper': diff_high,
                'inference_scope': (
                    "sample only; interval assumes independent observations and "
                    "does not adjust for rating-stratified sampling, model fitting, "
                    "multiple comparisons or confounding; not causal"
                ),
                'impact_score': (
                    avg_topic_prominence * pct_negative_with_topic
                )
            })

        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values(
            ['negative_rate_difference', 'topic_id'],
            ascending=[False, True],
            na_position="last"
        )

        return results_df

    @staticmethod
    def compare_topic_ratings(
        topic_dist_df: pd.DataFrame,
        topic_keywords: Dict[int, List[Tuple[str, float]]] = None
    ) -> pd.DataFrame:
        """Create comparison table of topics and their associated ratings."""
        topic_columns = [
            col for col in topic_dist_df.columns
            if col.startswith('topic_')
        ]

        comparisons = []

        for topic_col in topic_columns:
            topic_id = int(topic_col.split('_')[1])

            # Get ratings for documents with this topic.
            topic_docs = topic_dist_df[
                topic_dist_df[topic_col] > 0.1
            ]

            if len(topic_docs) > 0:
                keywords = ""
                if topic_keywords and topic_id in topic_keywords:
                    top_keywords = [
                        kw[0] for kw in topic_keywords[topic_id][:5]
                    ]
                    keywords = ", ".join(top_keywords)

                comparisons.append({
                    'topic_id': topic_id,
                    'keywords': keywords,
                    'mean_rating': topic_docs['rating'].mean(),
                    'std_rating': topic_docs['rating'].std(),
                    'min_rating': topic_docs['rating'].min(),
                    'max_rating': topic_docs['rating'].max(),
                    'doc_count': len(topic_docs)
                })

        if not comparisons:
            return pd.DataFrame()

        return pd.DataFrame(comparisons).sort_values('mean_rating')

    @staticmethod
    def visualize_topic_sentiment(
        aspect_sentiment_df: pd.DataFrame,
        title: str = "Topic Sentiment Distribution"
    ):
        """Visualize average ratings by topic."""
        fig, ax = plt.subplots(figsize=(12, 6))

        topics = aspect_sentiment_df['topic_id'].astype(str)
        ratings = aspect_sentiment_df['avg_rating']

        colors = plt.cm.RdYlGn(ratings / 5.0)
        ax.bar(topics, ratings, color=colors)
        ax.axhline(
            y=3,
            color='gray',
            linestyle='--',
            alpha=0.5,
            label='Neutral (3.0)'
        )
        ax.set_ylabel('Average Rating')
        ax.set_xlabel('Topic ID')
        ax.set_ylim([0, 5])
        ax.set_title(title)
        ax.legend()

        plt.tight_layout()
        return fig

    @staticmethod
    def visualize_negative_drivers(
        negative_drivers_df: pd.DataFrame,
        title: str = "Negative Rating Associations"
    ):
        """Visualize topics most associated with negative ratings."""
        fig, ax = plt.subplots(
            figsize=(12, max(6, len(negative_drivers_df) * 0.3))
        )

        if len(negative_drivers_df) == 0:
            print("No data to visualize")
            return fig

        # Show top 15 drivers.
        top_n = min(15, len(negative_drivers_df))
        top_drivers = negative_drivers_df.head(top_n).copy()

        y_pos = np.arange(len(top_drivers))
        ax.barh(y_pos, top_drivers['negative_rate_difference'])
        ax.set_yticks(y_pos)
        ax.set_yticklabels([
            f"T{int(t)} - {k[:30]}"
            for t, k in zip(
                top_drivers['topic_id'],
                top_drivers['keywords']
            )
        ])
        ax.set_xlabel(
            'Negative rating rate difference (topic − other reviews)'
        )
        ax.set_title(title)
        ax.invert_yaxis()

        plt.tight_layout()
        return fig
