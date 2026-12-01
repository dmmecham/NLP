
"""
Model evaluation and comparison utilities.

Compares LDA and BERTopic using:
- Topic coherence scores across topic counts
- Automated semantic-keyword grouping (supplementary heuristic)
- Sentiment consistency and negative-rating drivers
- One-star review aspect percentages
- Human topic-inspection worksheets with representative reviews

Important:
The semantic grouping score is an automated keyword heuristic. It is
not a substitute for manual inspection. The worksheet generator prepares
topics and representative reviews for a human evaluator to inspect.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import json
import re
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel
from sklearn.feature_extraction.text import CountVectorizer
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import cohen_kappa_score

HUMAN_CRITERIA = ("coherence", "interpretability", "aspect_relevance", "redundancy")
TOPIC_TYPES = ("product_category", "product_feature", "product_defect",
               "general_sentiment", "other", "mixed")
LEGACY_TOPIC_TYPES = {"product_deficiency": "product_defect",
                      "generic_sentiment": "general_sentiment", "unrelated": "other"}


class SharedCoherenceCorpus:
    """Unfiltered, phrase-aware evaluation vocabulary shared by both models."""

    def __init__(self, texts, normalized_tokens=None):
        analyzer = CountVectorizer(
            stop_words="english", ngram_range=(1, 2)
        ).build_analyzer()
        documents = [analyzer(text) for text in texts]
        if normalized_tokens is not None:
            if len(normalized_tokens) != len(documents):
                raise ValueError("Evaluation texts and normalized tokens must align.")
            documents = [document + list(tokens)
                         for document, tokens in zip(documents, normalized_tokens)]
        self.dictionary = Dictionary(documents)
        if not self.dictionary:
            raise ValueError("The evaluation corpus has no terms.")
        self.corpus = [self.dictionary.doc2bow(doc) for doc in documents]

    def evaluate(self, topics):
        """Return macro U_Mass and an audit row for every supplied topic."""
        rows, retained_topics, retained_ids = [], [], []
        for topic_id, terms in sorted(topics.items()):
            words = [str(term[0] if isinstance(term, (tuple, list)) else term)
                     for term in terms]
            retained = list(dict.fromkeys(
                word for word in words if word in self.dictionary.token2id
            ))
            excluded = [word for word in words if word not in self.dictionary.token2id]
            duplicates = [word for index, word in enumerate(words)
                          if word in words[:index] and word in self.dictionary.token2id]
            eligible = len(retained) >= 2
            rows.append({
                "topic_id": topic_id, "keywords": words,
                "retained_keywords": retained, "excluded_keywords": excluded,
                "duplicate_keywords": duplicates,
                "retained_count": len(retained), "excluded_count": len(excluded),
                "included": eligible,
                "exclusion_reason": "" if eligible else "fewer than two distinct retained keywords",
                "coherence": np.nan,
            })
            if eligible:
                retained_topics.append(retained)
                retained_ids.append(len(rows) - 1)
        if retained_topics:
            model = CoherenceModel(
                topics=retained_topics, corpus=self.corpus,
                dictionary=self.dictionary, coherence="u_mass",
            )
            scores = model.get_coherence_per_topic()
            if len(scores) != len(retained_ids):
                raise RuntimeError("U_Mass returned an unexpected number of topic scores.")
            for index, score in zip(retained_ids, scores):
                rows[index]["coherence"] = float(score)
                if not np.isfinite(score):
                    rows[index]["exclusion_reason"] = "non-finite U_Mass score"
                    rows[index]["included"] = False
        audit = pd.DataFrame(rows, columns=[
            "topic_id", "keywords", "retained_keywords", "excluded_keywords",
            "duplicate_keywords", "retained_count", "excluded_count", "included",
            "exclusion_reason", "coherence",
        ])
        # A partial average must never masquerade as an all-topic score.
        score = (float(audit["coherence"].mean())
                 if len(audit) and audit["included"].all() else np.nan)
        return score, audit

    @staticmethod
    def report_audit(label, audit):
        """Print coverage and reasons for every excluded keyword and topic."""
        print(f"{label} U_Mass audit:")
        if audit.empty:
            print("  No topics supplied; overall coherence is unavailable.")
            return
        for _, row in audit.iterrows():
            print(
                f"  Topic {row['topic_id']}: retained {row['retained_count']}, "
                f"excluded {row['excluded_count']} {row['excluded_keywords']}, "
                f"duplicates {row['duplicate_keywords']}; "
                f"{'included' if row['included'] else row['exclusion_reason']}"
            )


class ModelEvaluator:
    """Evaluates and compares LDA and BERTopic models."""

    @staticmethod
    def rating_summary(sentiment):
        """Return unweighted topic and review-weighted means for hard assignments."""
        if sentiment.empty:
            raise ValueError("No topic rating statistics are available.")
        values = sentiment[["avg_rating", "count_docs"]].apply(pd.to_numeric, errors="raise")
        if (not np.isfinite(values.to_numpy()).all()
                or (values["count_docs"] <= 0).any()):
            raise ValueError("Topic ratings and positive review counts must be finite.")
        return {
            "unweighted_topic_mean_rating": float(values["avg_rating"].mean()),
            "review_weighted_mean_rating": float(np.average(
                values["avg_rating"], weights=values["count_docs"])),
            "review_count": int(values["count_docs"].sum()),
        }

    @staticmethod
    def validate_rating_cohorts(lda_dist, bert_dist, expected_ids=None):
        """Verify identical review identities and ratings, not merely matching averages."""
        indexed = []
        for frame in (lda_dist, bert_dist):
            if frame["review_id"].duplicated().any():
                raise ValueError("Review IDs must be unique in each model's assignments.")
            if expected_ids is not None and set(frame["review_id"]) != set(expected_ids):
                raise ValueError("Model assignments do not match the analysis cohort.")
            topic_cols = [c for c in frame if c.startswith("topic_")]
            if not topic_cols or not frame[topic_cols].isin([0, 1]).all().all() or not (
                frame[topic_cols].sum(axis=1) == 1
            ).all():
                raise ValueError("Every review must have exactly one dominant topic.")
            ratings = pd.to_numeric(frame["rating"], errors="raise")
            if not np.isfinite(ratings).all() or not ratings.isin([1, 2, 3, 4, 5]).all():
                raise ValueError("Ratings must be integer values from 1 to 5.")
            indexed.append(pd.Series(ratings.to_numpy(dtype=float), index=frame["review_id"]).sort_index())
        if not indexed[0].equals(indexed[1]):
            raise ValueError("Model review cohorts or ratings differ.")
        return float(indexed[0].mean())

    @staticmethod
    def select_topic_counts(comparison, mode="independent", models=("lda", "bertopic"),
                            policy="weighted_size", min_topic_size=2):
        """Rank eligible candidates on coherence, descriptor diversity and minimum size."""
        if mode not in {"independent", "matched"}:
            raise ValueError("selection mode must be 'independent' or 'matched'.")
        if not set(models).issubset({"lda", "bertopic"}):
            raise ValueError("models may contain only 'lda' and/or 'bertopic'.")
        if mode == "matched" and models and set(models) != {"lda", "bertopic"}:
            raise ValueError("Matched selection requires both models.")
        if policy not in {"weighted_size", "size_threshold"}:
            raise ValueError("Unknown topic-count selection policy.")
        if isinstance(min_topic_size, bool) or not isinstance(min_topic_size, int) or min_topic_size < 1:
            raise ValueError("min_topic_size must be a positive integer.")
        threshold = 1 if policy == "weighted_size" else min_topic_size
        ranked = comparison.copy()
        for model in ("lda", "bertopic"):
            metrics = [f"{model}_coherence", f"{model}_diversity",
                       f"{model}_min_topic_size"]
            values = ranked[metrics].apply(pd.to_numeric, errors="raise")
            ranked[metrics] = values
            eligible = (np.isfinite(values).all(axis=1)
                        & (ranked[f"{model}_actual_topics"] == ranked["num_topics"])
                        & (values[f"{model}_min_topic_size"] >= threshold))
            ranked[f"{model}_eligible"] = eligible
            ranked[f"{model}_eligibility_reason"] = [
                "; ".join(reason for condition, reason in (
                    (not finite, "nonfinite_metric"),
                    (actual != requested, "topic_count_mismatch"),
                    (not np.isfinite(size) or size < threshold,
                     "empty_topic" if threshold == 1 else "below_min_topic_size"),
                ) if condition) or "eligible"
                for finite, actual, requested, size in zip(
                    np.isfinite(values).all(axis=1), ranked[f"{model}_actual_topics"],
                    ranked["num_topics"], values[f"{model}_min_topic_size"])
            ]
        if mode == "matched":
            eligible = ranked["lda_eligible"] & ranked["bertopic_eligible"]
            ranked["jointly_eligible"] = eligible
            for model in ("lda", "bertopic"):
                affected = ranked[f"{model}_eligible"] & ~eligible
                ranked.loc[affected, f"{model}_eligibility_reason"] = "ineligible_other_model"
            ranked["lda_eligible"] = eligible
            ranked["bertopic_eligible"] = eligible
        selections = {}
        for model in ("lda", "bertopic"):
            eligible = ranked[f"{model}_eligible"]
            metrics = [f"{model}_coherence", f"{model}_diversity",
                       f"{model}_min_topic_size"]
            ranked[f"{model}_selection_score"] = np.nan
            for metric in metrics:
                ranked[f"{metric}_percentile_rank"] = np.nan
            if not eligible.any():
                if model in models:
                    raise ValueError(f"No eligible {model} topic-count candidates; inspect the sweep.")
                continue
            ranks = ranked.loc[eligible, metrics].rank(pct=True, method="average")
            for metric in metrics:
                ranked.loc[eligible, f"{metric}_percentile_rank"] = ranks[metric]
            ranked.loc[eligible, f"{model}_selection_score"] = (
                ranks.mean(axis=1) if policy == "weighted_size" else ranks.iloc[:, :2].mean(axis=1)
            )
            best = ranked.loc[eligible].sort_values(
                [f"{model}_selection_score", "num_topics"], ascending=[False, True]
            ).iloc[0]
            selections[model] = int(best["num_topics"])
        if mode == "matched":
            ranked["joint_score"] = (
                ranked["lda_selection_score"] + ranked["bertopic_selection_score"]
            ) / 2
            candidates = ranked[ranked["jointly_eligible"]]
            if not candidates.empty:
                best = candidates.sort_values(
                    ["joint_score", "num_topics"], ascending=[False, True]
                ).iloc[0]
                selections = {"lda": int(best["num_topics"]), "bertopic": int(best["num_topics"])}
        return selections, ranked

    @staticmethod
    def compare_topic_count_policies(comparison, mode="independent", min_topic_size=2):
        """Compare automatic selections without changing the configured final models."""
        rows = []
        for policy in ("weighted_size", "size_threshold"):
            selected, ranked = ModelEvaluator.select_topic_counts(
                comparison, mode=mode, models=(), policy=policy, min_topic_size=min_topic_size
            )
            for model in ("lda", "bertopic"):
                count = selected.get(model)
                row = ranked.loc[ranked["num_topics"] == count] if count is not None else ranked.iloc[0:0]
                rows.append({
                    "mode": mode, "model": model, "policy": policy,
                    "minimum_topic_size_threshold": 1 if policy == "weighted_size" else min_topic_size,
                    "score_metrics": "coherence;diversity;minimum_topic_size" if policy == "weighted_size"
                                     else "coherence;diversity",
                    "metric_weights": "equal", "tie_break": "smaller_topic_count",
                    "selected_topics": count, "eligible_candidates": int(ranked[f"{model}_eligible"].sum()),
                    "selection_score": (float(row.iloc[0][f"{model}_selection_score"])
                                        if not row.empty else np.nan),
                    **{
                        metric: float(row.iloc[0][f"{model}_{metric}"]) if not row.empty else np.nan
                        for metric in ("coherence", "diversity", "min_topic_size",
                                       "coherence_percentile_rank", "diversity_percentile_rank",
                                       "min_topic_size_percentile_rank")
                    },
                    "joint_score": (float(row.iloc[0]["joint_score"])
                                    if mode == "matched" and not row.empty else np.nan),
                    "status": "selected" if count is not None else "no_eligible_candidate",
                    "human_aspect_relevance": "not_evaluated",
                })
        return pd.DataFrame(rows)

    @staticmethod
    def topic_quality(topics, distribution, redundancy_threshold=0.5):
        """Top-descriptor diversity, pairwise Jaccard redundancy and sizes."""
        words = [set(str(term[0]).lower() for term in terms if term[0])
                 for terms in topics.values()]
        descriptors = [str(term[0]).lower().strip()
                       for terms in topics.values() for term in terms if term[0]]
        descriptor_words = [descriptor.split() for descriptor in descriptors]
        total_words = sum(len(parts) for parts in descriptor_words)
        unique_words = len({word for parts in descriptor_words for word in parts})
        pairs = []
        ids = list(topics)
        for i in range(len(words)):
            for j in range(i + 1, len(words)):
                union = words[i] | words[j]
                similarity = len(words[i] & words[j]) / len(union) if union else 0
                if similarity >= redundancy_threshold:
                    pairs.append((ids[i], ids[j], similarity))
        sizes = {topic_id: int((distribution[f"topic_{topic_id}"] > 0).sum())
                 for topic_id in ids}
        return {"diversity": len(set(descriptors)) / len(descriptors) if descriptors else np.nan,
                "descriptor_count": len(descriptors),
                "word_diversity": unique_words / total_words if total_words else np.nan,
                "redundant_pairs": pairs, "topic_sizes": sizes,
                "redundancy_jaccard_threshold": redundancy_threshold}

    @staticmethod
    def topic_stability(first, second):
        """Mean optimally matched Jaccard similarity, penalizing unmatched topics."""
        left = [set(term[0] for term in terms if term[0]) for terms in first.values()]
        right = [set(term[0] for term in terms if term[0]) for terms in second.values()]
        if not left or not right:
            raise ValueError("Both runs must contain topics.")
        similarities = np.array([
            [len(a & b) / len(a | b) if a | b else 0 for b in right]
            for a in left
        ])
        rows, cols = linear_sum_assignment(-similarities)
        return float(similarities[rows, cols].sum() / max(len(left), len(right)))

    @staticmethod
    def blind_worksheets(lda_topics, bertopic_topics, lda_dist, bertopic_dist,
                         seed=42, top_n_reviews=5):
        """Prepare two identical independent worksheets and a separate key."""
        frames = [
            ModelEvaluator.build_topic_inspection_worksheet(
                name, topics, dist, top_n_reviews=top_n_reviews
            )
            for name, topics, dist in (
                ("LDA", lda_topics, lda_dist),
                ("BERTopic", bertopic_topics, bertopic_dist),
            )
        ]
        combined = pd.concat(frames, ignore_index=True)
        key = combined[["model", "topic_id"]].drop_duplicates().sample(
            frac=1, random_state=seed
        ).reset_index(drop=True)
        key["blind_id"] = [f"T{i + 1:03d}" for i in range(len(key))]
        worksheet = combined.merge(key, on=["model", "topic_id"], validate="many_to_one")
        worksheet["keywords"] = worksheet["keywords"].str.replace(
            r" \([-+0-9.eE]+\)", "", regex=True
        )
        worksheet = worksheet.drop(columns=["model", "topic_id", "topic_probability_or_weight"]).sort_values(
            ["blind_id", "representative_review_rank"]
        ).reset_index(drop=True)
        for criterion in HUMAN_CRITERIA:
            worksheet[f"score_{criterion}"] = np.nan
        worksheet["topic_type"] = ""
        return worksheet, key

    @staticmethod
    def summarize_human_scores(first, second):
        """Compare independent topic-level 1–5 scores; blanks remain unscored."""
        criteria = HUMAN_CRITERIA
        reports = []
        for criterion in criteria:
            column = f"score_{criterion}"
            tables = []
            for frame in (first, second):
                scores = frame[["blind_id", column]].dropna()
                scores[column] = pd.to_numeric(scores[column], errors="raise")
                if not scores[column].between(1, 5).all() or (scores[column] % 1 != 0).any():
                    raise ValueError(f"{column} scores must be integers from 1 to 5.")
                if (scores.groupby("blind_id")[column].nunique() > 1).any():
                    raise ValueError(f"Conflicting {column} scores for a topic.")
                tables.append(scores.drop_duplicates("blind_id"))
            joined = tables[0].merge(tables[1], on="blind_id", suffixes=("_1", "_2"))
            for _, row in joined.iterrows():
                reports.append({"blind_id": row["blind_id"], "criterion": criterion,
                                "researcher_1": row[f"{column}_1"],
                                "researcher_2": row[f"{column}_2"],
                                "agreement": row[f"{column}_1"] == row[f"{column}_2"],
                                "absolute_difference": abs(row[f"{column}_1"] - row[f"{column}_2"])})
        return pd.DataFrame(reports, columns=["blind_id", "criterion", "researcher_1",
                                             "researcher_2", "agreement", "absolute_difference"])

    @staticmethod
    def save_human_evaluation(first_path, second_path, output_dir, key_path=None,
                              analysis_dir=None, allow_incomplete=False):
        """Summarize independent assessments; unblind only with an explicit key."""
        first, second = pd.read_csv(first_path), pd.read_csv(second_path)
        if first["blind_id"].isna().any() or second["blind_id"].isna().any():
            raise ValueError("Blinded topic IDs cannot be missing.")
        if set(first["blind_id"]) != set(second["blind_id"]):
            raise ValueError("The worksheets must contain the same blinded topics.")
        identity = ["keywords", "representative_review_rank", "rating", "representative_review"]
        if any(column in first or column in second for column in identity):
            if not all(column in first and column in second for column in identity):
                raise ValueError("Both worksheets must contain the same topic and review details.")
            columns = ["blind_id", *identity]
            left = first[columns].sort_values(columns[:3]).reset_index(drop=True)
            right = second[columns].sort_values(columns[:3]).reset_index(drop=True)
            if not left.equals(right):
                raise ValueError("The worksheets contain different blinded topic or review details.")
        criteria = HUMAN_CRITERIA
        for frame in (first, second):
            for column in [*(f"score_{criterion}" for criterion in criteria), "topic_type"]:
                frame[column] = frame[column].replace(r"^\s*$", np.nan, regex=True)
        detail = ModelEvaluator.summarize_human_scores(first, second)
        total_topics = first["blind_id"].nunique()
        categories = TOPIC_TYPES
        classified = []
        missing_rows = []
        for researcher, frame in enumerate((first, second), 1):
            labels = {}
            for blind_id, value in frame[["blind_id", "topic_type"]].dropna().itertuples(index=False):
                types = {LEGACY_TOPIC_TYPES.get(part, part) for part in
                         (item.strip() for item in re.split(r"[;,]", str(value))) if part}
                if not types or not types.issubset(categories):
                    raise ValueError(f"topic_type must contain labels from {list(categories)}.")
                canonical = ";".join(sorted(types))
                if blind_id in labels and labels[blind_id] != canonical:
                    raise ValueError("Conflicting topic_type labels for a topic.")
                labels[blind_id] = canonical
            classified.append(pd.DataFrame(
                [{"blind_id": blind_id, "topic_type": value} for blind_id, value in labels.items()],
                columns=["blind_id", "topic_type"]
            ))
            for criterion in (*criteria, "topic_type"):
                column = f"score_{criterion}" if criterion != "topic_type" else "topic_type"
                answered = set(frame.loc[frame[column].notna(), "blind_id"])
                for blind_id in sorted(set(frame["blind_id"]) - answered):
                    missing_rows.append({"blind_id": blind_id, "researcher": researcher,
                                         "criterion": criterion})

        def kappa(left, right, weights=None):
            if len(left) < 2 or len(set(left) | set(right)) < 2:
                return np.nan
            return float(cohen_kappa_score(
                left, right, weights=weights, labels=[1, 2, 3, 4, 5] if weights else None
            ))

        summary = []
        for criterion in criteria:
            rows = detail[detail["criterion"] == criterion]
            summary.append({
                "criterion": criterion, "total_topics": total_topics,
                "paired_topics": len(rows),
                "unpaired_topics": total_topics - len(rows),
                "exact_agreement": rows["agreement"].mean() if len(rows) else np.nan,
                "mean_absolute_difference": rows["absolute_difference"].mean() if len(rows) else np.nan,
                "quadratic_weighted_kappa": kappa(
                    rows["researcher_1"].tolist(), rows["researcher_2"].tolist(), "quadratic"
                ),
            })
        types = classified[0].merge(classified[1], on="blind_id", suffixes=("_1", "_2"))
        types["agreement"] = types["topic_type_1"] == types["topic_type_2"]
        summary.append({"criterion": "topic_type", "total_topics": total_topics,
                        "paired_topics": len(types), "unpaired_topics": total_topics - len(types),
                        "exact_agreement": types["agreement"].mean() if len(types) else np.nan,
                        "mean_absolute_difference": np.nan, "quadratic_weighted_kappa": np.nan})
        label_agreement = []
        for label in categories:
            left = [label in value.split(";") for value in types["topic_type_1"]]
            right = [label in value.split(";") for value in types["topic_type_2"]]
            label_agreement.append({"topic_type": label, "paired_topics": len(types),
                                    "exact_agreement": np.mean(np.equal(left, right)) if left else np.nan,
                                    "cohen_kappa": kappa(left, right)})
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        detail.to_csv(destination / "human_score_details.csv", index=False)
        detail.loc[detail["agreement"] == False].to_csv(
            destination / "human_disagreements.csv", index=False
        )
        types.to_csv(destination / "human_topic_types.csv", index=False)
        types.loc[types["agreement"] == False].to_csv(
            destination / "human_topic_type_disagreements.csv", index=False
        )
        pd.DataFrame(summary).to_csv(destination / "human_agreement.csv", index=False)
        pd.DataFrame(label_agreement).to_csv(destination / "human_type_agreement.csv", index=False)
        pd.DataFrame(missing_rows, columns=["blind_id", "researcher", "criterion"]).to_csv(
            destination / "human_missing_evaluations.csv", index=False
        )
        if key_path is not None and missing_rows and not allow_incomplete:
            raise ValueError("Both researchers must complete every assessment before unblinding.")
        status = {"status": "complete" if not missing_rows else "partial",
                  "total_topics": total_topics, "missing_evaluations": len(missing_rows),
                  "unblinded": key_path is not None,
                  "worksheet_sha256": {
                      "researcher_1": hashlib.sha256(Path(first_path).read_bytes()).hexdigest(),
                      "researcher_2": hashlib.sha256(Path(second_path).read_bytes()).hexdigest(),
                  },
                  "blinding_key_sha256": (hashlib.sha256(Path(key_path).read_bytes()).hexdigest()
                                          if key_path is not None else None)}
        if key_path is not None:
            ModelEvaluator._export_unblinded_human_results(
                first, second, classified, pd.read_csv(key_path),
                Path(analysis_dir) if analysis_dir is not None else destination, destination,
                status,
            )
        with (destination / "human_evaluation_status.json").open("w", encoding="utf-8") as file:
            json.dump(status, file, indent=2)
        return detail, pd.DataFrame(summary)

    @staticmethod
    def _export_unblinded_human_results(first, second, classified, key, analysis_dir, destination,
                                        status):
        """Join real assessments to the original experiment without changing its statistics."""
        key = key[["blind_id", "model", "topic_id"]].copy()
        key["model"] = key["model"].str.lower()
        if (key["blind_id"].duplicated().any() or key.duplicated(["model", "topic_id"]).any()
                or set(key["blind_id"]) != set(first["blind_id"])
                or not key["model"].isin(["lda", "bertopic"]).all()):
            raise ValueError("The blinding key does not uniquely match the worksheets.")
        topics = pd.read_csv(analysis_dir / "topic_summary.csv")
        if topics.duplicated(["model", "topic_id"]).any():
            raise ValueError("The experiment topic summary contains duplicate topics.")
        worksheet_topics = first[["blind_id", "keywords"]].drop_duplicates()
        if worksheet_topics["blind_id"].duplicated().any():
            raise ValueError("A blinded topic has conflicting keywords.")
        verified = key.merge(worksheet_topics, on="blind_id", validate="one_to_one").merge(
            topics[["model", "topic_id", "keywords"]], on=["model", "topic_id"],
            how="left", suffixes=("_worksheet", "_experiment"), validate="one_to_one",
            indicator=True
        )
        def words(value):
            return [part.strip() for part in str(value).split(",") if part.strip()] if pd.notna(value) else []
        if (not (verified["_merge"] == "both").all()
                or any(words(a) != words(b) for a, b in zip(
                    verified["keywords_worksheet"], verified["keywords_experiment"]))):
            raise ValueError("The blinding key does not match the experiment topic keywords.")
        representatives = pd.read_csv(analysis_dir / "representative_reviews.csv")
        review_columns = ["model", "topic_id", "representative_review_rank", "rating", "representative_review"]
        sheet_reviews = first[["blind_id", "representative_review_rank", "rating", "representative_review"]].merge(
            key, on="blind_id", validate="many_to_one"
        )
        reviews = sheet_reviews.merge(
            representatives[review_columns], on=["model", "topic_id", "representative_review_rank"],
            how="left", suffixes=("_worksheet", "_experiment"), validate="one_to_one", indicator=True
        )
        if (len(reviews) != len(representatives) or not (reviews["_merge"] == "both").all()
                or not reviews["representative_review_worksheet"].fillna("").equals(
                    reviews["representative_review_experiment"].fillna(""))
                or not reviews["rating_worksheet"].fillna(-1).equals(
                    reviews["rating_experiment"].fillna(-1))):
            raise ValueError("The blinding key does not match the experiment representative reviews.")

        criteria = HUMAN_CRITERIA
        categories = TOPIC_TYPES
        score_rows, type_rows = [], []
        for researcher, (frame, labels) in enumerate(zip((first, second), classified), 1):
            labels = key.merge(labels, on="blind_id", how="left", validate="one_to_one")
            for model in ("lda", "bertopic"):
                model_ids = set(key.loc[key["model"] == model, "blind_id"])
                for criterion in criteria:
                    column = f"score_{criterion}"
                    scores = frame.loc[frame["blind_id"].isin(model_ids), ["blind_id", column]].dropna()
                    scores = scores.drop_duplicates("blind_id")[column].astype(float)
                    score_rows.append({"model": model, "researcher": researcher,
                                       "criterion": criterion, "total_topics": len(model_ids),
                                       "scored_topics": len(scores),
                                       "mean_score": scores.mean() if len(scores) else np.nan,
                                       "median_score": scores.median() if len(scores) else np.nan})
                model_labels = labels.loc[(labels["model"] == model) & labels["topic_type"].notna()]
                for category in categories:
                    count = sum(category in value.split(";") for value in model_labels["topic_type"])
                    type_rows.append({"model": model, "researcher": researcher, "topic_type": category,
                                      "total_topics": len(model_ids), "classified_topics": len(model_labels),
                                      "topic_count": count,
                                      "fraction_of_classified": count / len(model_labels) if len(model_labels) else np.nan})
        scores = pd.DataFrame(score_rows)
        distribution = pd.DataFrame(type_rows)
        scores.to_csv(destination / "human_model_scores.csv", index=False)
        distribution.to_csv(destination / "human_topic_type_distribution.csv", index=False)

        labels = key.copy()
        for researcher, frame in enumerate(classified, 1):
            labels = labels.merge(frame.rename(columns={"topic_type": f"topic_type_researcher_{researcher}"}),
                                  on="blind_id", how="left", validate="one_to_one")
        first_type, second_type = labels["topic_type_researcher_1"], labels["topic_type_researcher_2"]
        both = first_type.notna() & second_type.notna()
        labels["human_type_status"] = np.where(~both, "incomplete",
                                               np.where(first_type == second_type, "agreed", "disagreement"))
        labels["agreed_topic_types"] = first_type.where(labels["human_type_status"] == "agreed")
        for researcher in (1, 2):
            column = f"topic_type_researcher_{researcher}"
            labels[f"r{researcher}_category_label"] = labels[column].map(
                lambda value: "product_category" in value.split(";") if pd.notna(value) else np.nan
            )
            labels[f"r{researcher}_feature_or_defect_label"] = labels[column].map(
                lambda value: bool({"product_feature", "product_defect"} & set(value.split(";")))
                if pd.notna(value) else np.nan
            )
        association_tables = []
        for model in ("lda", "bertopic"):
            associations = pd.read_csv(analysis_dir / f"{model}_rating_associations.csv")
            enriched = associations.merge(
                labels.loc[labels["model"] == model].drop(columns="model"),
                on="topic_id", how="left", validate="one_to_one", indicator=True
            )
            if not (enriched["_merge"] == "both").all() or len(enriched) != len(labels[labels["model"] == model]):
                raise ValueError(f"{model} associations do not match the blinding key.")
            enriched.drop(columns="_merge").to_csv(
                destination / f"{model}_rating_associations_human.csv", index=False
            )
            enriched["model"] = model
            association_tables.append(enriched)

        negative_path = analysis_dir / "representative_negative_reviews.csv"
        if negative_path.exists():
            negative = pd.read_csv(negative_path)
        else:
            negative_frames = []
            for model in ("lda", "bertopic"):
                hard = pd.read_csv(analysis_dir / f"{model}_topic_distribution.csv").set_index("review_id")
                if model == "lda":
                    soft = pd.read_csv(analysis_dir / "lda_soft_topic_distribution.csv").set_index("review_id")
                    if not hard.index.is_unique or not soft.index.is_unique or set(hard.index) != set(soft.index):
                        raise ValueError("LDA soft and dominant assignments use different reviews.")
                    hard = hard.loc[soft.index]
                    columns = [column for column in soft if column.startswith("topic_")]
                    soft[columns] = soft[columns] * hard[columns]
                    rep_dist = soft
                else:
                    rep_dist = hard
                terms = {
                    int(row.topic_id): [(word, 1.0) for word in words(row.keywords)]
                    for row in topics.loc[topics["model"] == model].itertuples()
                }
                negative_frames.append(ModelEvaluator.build_topic_inspection_worksheet(
                    model, terms, rep_dist.loc[rep_dist["rating"].isin([1, 2])]
                ))
            negative = pd.concat(negative_frames, ignore_index=True)
        if not pd.to_numeric(negative["rating"].dropna(), errors="raise").isin([1, 2]).all():
            raise ValueError("Representative negative reviews must have ratings of 1 or 2.")
        negative = negative.merge(
            labels, on=["model", "topic_id"], how="left", validate="many_to_one", indicator=True
        )
        if not (negative["_merge"] == "both").all():
            raise ValueError("Negative representative reviews do not match the blinding key.")
        negative.drop(columns="_merge").to_csv(
            destination / "representative_negative_reviews_human.csv", index=False
        )
        report = (analysis_dir / "COMPARISON_REPORT.txt").read_text(encoding="utf-8")
        report = report.replace(
            "Human evaluation: awaiting independent assessments.",
            f"Human evaluation: {status['status']}; {status['missing_evaluations']} missing assessments.",
        )
        report += ("\nHUMAN ASSESSMENTS (independent, descriptive; not automated metrics)\n"
                   + scores.to_string(index=False)
                   + "\n\nMULTI-LABEL TOPIC TYPES (per researcher; counts may overlap)\n"
                   + distribution.to_string(index=False)
                   + "\n\nTOPIC ASSOCIATIONS AND INDEPENDENT HUMAN LABELS\n"
                   + pd.concat(association_tables)[[
                       "model", "topic_id", "keywords", "association_class",
                       "negative_rate_difference", "difference_ci_lower", "difference_ci_upper",
                       "topic_type_researcher_1", "topic_type_researcher_2", "human_type_status"
                   ]].to_string(index=False)
                   + "\n\nSee the human-linked association and negative-review tables. "
                     "Topic types do not establish defects or causation.\n")
        (destination / "COMPARISON_REPORT_HUMAN.txt").write_text(report, encoding="utf-8")

    @staticmethod
    def compare_human_comparisons(independent_dir, matched_dir, output_dir):
        """Combine separately unblinded comparisons only when their cohorts match."""
        directories = [Path(independent_dir), Path(matched_dir)]
        manifests = [json.loads((directory / "experiment_manifest.json").read_text(encoding="utf-8"))
                     for directory in directories]
        statuses = [json.loads((directory / "human_evaluation_status.json").read_text(encoding="utf-8"))
                    for directory in directories]
        if not all(status["unblinded"] for status in statuses):
            raise ValueError("Both human evaluations must be explicitly unblinded before comparison.")
        if (manifests[0]["ordered_sample_sha256"] != manifests[1]["ordered_sample_sha256"]
                or manifests[0]["review_count"] != manifests[1]["review_count"]):
            raise ValueError("Independent and matched analyses have different review cohorts.")
        if manifests[0]["preprocessing"] != manifests[1]["preprocessing"]:
            raise ValueError("Independent and matched preprocessing configurations differ.")
        evaluations = [{key: value for key, value in manifest["evaluation"].items()
                        if key != "human_evaluation_status"} for manifest in manifests]
        if evaluations[0] != evaluations[1]:
            raise ValueError("Independent and matched evaluation configurations differ.")
        for model in ("lda", "bertopic"):
            configurations = [{key: value for key, value in manifest["models"][model].items()
                               if key not in {"num_topics", "num_topics_requested"}}
                              for manifest in manifests]
            if configurations[0] != configurations[1]:
                raise ValueError(f"Independent and matched {model} model configurations differ.")
        if (manifests[0]["selection"]["mode"] != "independent"
                or manifests[1]["selection"]["mode"] != "matched"):
            raise ValueError("Expected independent and matched analyses in that order.")
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        human_tables = []
        for filename, output in (
            ("human_model_scores.csv", "independent_matched_human_scores.csv"),
            ("human_topic_type_distribution.csv", "independent_matched_human_types.csv"),
        ):
            frames = []
            for directory, manifest in zip(directories, manifests):
                frame = pd.read_csv(directory / filename)
                frame["comparison_mode"] = manifest["selection"]["mode"]
                frame["topic_count"] = frame["model"].map({
                    "lda": manifest["selection"]["lda"], "bertopic": manifest["selection"]["bertopic"]
                })
                frames.append(frame)
            combined = pd.concat(frames, ignore_index=True)
            combined.to_csv(destination / output, index=False)
            human_tables.append(combined)
        association_frames = []
        for directory, manifest in zip(directories, manifests):
            for model in ("lda", "bertopic"):
                frame = pd.read_csv(directory / f"{model}_rating_associations_human.csv")
                frame["comparison_mode"] = manifest["selection"]["mode"]
                frame["model"] = model
                frame["topic_count"] = manifest["selection"][model]
                association_frames.append(frame)
        associations = pd.concat(association_frames, ignore_index=True)
        associations.to_csv(destination / "independent_matched_human_associations.csv", index=False)
        report = (directories[0] / "COMPARISON_REPORT.txt").read_text(encoding="utf-8")
        report = report.replace(
            "Human evaluation: awaiting independent assessments.",
            "Human evaluation: results for both modes follow; see per-run status files.",
        )
        report += ("\nHUMAN COMPARISONS BY MODE (independent raters; descriptive)\n"
                   + human_tables[0].to_string(index=False)
                   + "\n\nMULTI-LABEL TOPIC TYPES BY MODE\n"
                   + human_tables[1].to_string(index=False)
                   + "\n\nHUMAN-LINKED ASSOCIATIONS BY MODE (not causal)\n"
                   + associations[[
                       "comparison_mode", "model", "topic_count", "topic_id", "keywords",
                       "association_class", "negative_rate_difference", "difference_ci_lower",
                       "difference_ci_upper", "topic_type_researcher_1", "topic_type_researcher_2",
                       "human_type_status"
                   ]].to_string(index=False) + "\n")
        (destination / "COMPARISON_REPORT_HUMAN_COMBINED.txt").write_text(report, encoding="utf-8")

    @staticmethod
    def _fmt_num(value: Any, decimals: int = 4) -> str:
        """Safely format numeric values, returning N/A for missing values."""
        if value is None or isinstance(value, bool):
            return "N/A"

        try:
            number = float(value)
            if not np.isfinite(number):
                return "N/A"
            return f"{number:.{decimals}f}"
        except (ValueError, TypeError):
            return "N/A"

    @staticmethod
    def _topic_terms_to_text(terms: Any) -> str:
        """Convert a topic's keyword representation into readable text."""
        if terms is None:
            return ""

        formatted = []
        for item in terms:
            if isinstance(item, (tuple, list)) and len(item) >= 1:
                word = str(item[0])
                weight = item[1] if len(item) > 1 else None
                if weight is not None:
                    formatted.append(f"{word} ({float(weight):.4f})")
                else:
                    formatted.append(word)
            else:
                formatted.append(str(item))

        return ", ".join(formatted)

    @staticmethod
    def compare_coherence_scores(
        lda_scores: Dict[int, float],
        bertopic_scores: Optional[Dict[int, float]] = None
    ) -> pd.DataFrame:
        """
        Compare LDA and BERTopic coherence scores at matching topic counts.

        Args:
            lda_scores: Mapping of topic count to LDA coherence.
            bertopic_scores: Mapping of topic count to BERTopic coherence.

        Returns:
            DataFrame with one row per topic count appearing in either model.

        Note:
            The scores are only directly comparable if both models use the
            same coherence metric and compatible tokenization/corpus inputs.
        """
        lda_scores = lda_scores or {}
        bertopic_scores = bertopic_scores or {}

        topic_counts = sorted(set(lda_scores) | set(bertopic_scores))

        rows = []
        for count in topic_counts:
            lda_score = lda_scores.get(count)
            bertopic_score = bertopic_scores.get(count)

            rows.append({
                "num_topics": count,
                "lda_coherence": lda_score,
                "bertopic_coherence": bertopic_score,
                "difference_bertopic_minus_lda": (
                    bertopic_score - lda_score
                    if pd.notna(bertopic_score) and pd.notna(lda_score)
                    else np.nan
                )
            })

        return pd.DataFrame(rows)

    @staticmethod
    def evaluate_topic_semantic_grouping(
        lda_topics: List[Dict],
        bertopic_topics: Dict[int, List[Tuple[str, float]]]
    ) -> Dict:
        """
        Calculate a supplementary keyword-based semantic grouping score.

        This checks whether predefined related words occur together in topics.
        It is not a human qualitative evaluation and should not be described
        as one in the project report.
        """
        semantic_groups = {
            "display": [
                "screen", "display", "glass", "pixel", "brightness"
            ],
            "battery": [
                "battery", "charge", "charging", "drain", "power"
            ],
            "build": [
                "build", "quality", "material", "construction", "durability"
            ],
            "performance": [
                "fast", "slow", "lag", "speed", "processor", "cpu"
            ],
            "camera": [
                "camera", "photo", "image", "lens", "video"
            ]
        }

        valid_bertopic_topics = [
            terms
            for topic_id, terms in (bertopic_topics or {}).items()
            if topic_id != -1
        ]

        lda_term_lists = [
            topic.get("terms", [])
            for topic in (lda_topics or [])
        ]

        return {
            "lda_grouping_score": ModelEvaluator._score_grouping(
                lda_term_lists, semantic_groups
            ),
            "bertopic_grouping_score": ModelEvaluator._score_grouping(
                valid_bertopic_topics, semantic_groups
            ),
            "interpretation": (
                "Automated exact-keyword heuristic only; manual topic "
                "inspection is still required."
            )
        }

    @staticmethod
    def _score_grouping(
        topics: List[List[Tuple[str, float]]],
        semantic_groups: Dict[str, List[str]]
    ) -> float:
        """Calculate the average match proportion for detected word groups."""
        total_score = 0.0
        groups_found = 0

        for topic in topics:
            words = set()

            for item in topic:
                if isinstance(item, (tuple, list)) and item:
                    words.add(str(item[0]).lower())
                else:
                    words.add(str(item).lower())

            for related_words in semantic_groups.values():
                matches = words.intersection(related_words)

                if len(matches) > 1:
                    total_score += len(matches) / len(related_words)
                    groups_found += 1

        if groups_found == 0:
            return 0.0

        return total_score / groups_found

    @staticmethod
    def evaluate_sentiment_consistency(
        lda_sentiment_df: pd.DataFrame,
        bertopic_sentiment_df: pd.DataFrame
    ) -> Dict:
        """Compare high-level sentiment statistics for the two models."""
        required = {"negative_sentiment_score", "avg_rating"}

        for name, frame in (
            ("LDA", lda_sentiment_df),
            ("BERTopic", bertopic_sentiment_df)
        ):
            if not isinstance(frame, pd.DataFrame):
                raise TypeError(f"{name} sentiment results must be a DataFrame.")
            missing = required - set(frame.columns)
            if missing:
                raise ValueError(
                    f"{name} sentiment results are missing columns: "
                    f"{sorted(missing)}"
                )

        return {
            "lda_avg_neg_sentiment":
                lda_sentiment_df["negative_sentiment_score"].mean(),
            "bertopic_avg_neg_sentiment":
                bertopic_sentiment_df["negative_sentiment_score"].mean(),
            "lda_topics_with_low_rating":
                int((lda_sentiment_df["avg_rating"] < 3).sum()),
            "bertopic_topics_with_low_rating":
                int((bertopic_sentiment_df["avg_rating"] < 3).sum())
        }

    @staticmethod
    def build_topic_inspection_worksheet(
        model_name: str,
        topics: Any,
        topic_distribution_df: pd.DataFrame,
        review_text_column: str = "text",
        top_n_reviews: int = 5
    ) -> pd.DataFrame:
        """
        Build a worksheet for human inspection of model topics.

        Each topic includes its keywords, prevalence, and the most strongly
        associated representative reviews. Human annotation columns are
        intentionally left blank.

        Args:
            model_name: A label such as "LDA" or "BERTopic".
            topics: LDA list of topic dictionaries or BERTopic topic dictionary.
            topic_distribution_df: Review-level topic distribution DataFrame.
            review_text_column: Column containing original review text.
            top_n_reviews: Number of representative reviews per topic.

        Returns:
            One row per representative review, with blank human annotation
            columns ready to be completed manually.
        """
        if not isinstance(topic_distribution_df, pd.DataFrame):
            raise TypeError("topic_distribution_df must be a DataFrame.")

        if review_text_column not in topic_distribution_df.columns:
            raise ValueError(
                f"Review text column '{review_text_column}' was not found. "
                "Pass a DataFrame containing the original review text."
            )

        if top_n_reviews < 1:
            raise ValueError("top_n_reviews must be at least 1.")

        # Normalize both model topic formats into {topic_id: keyword list}.
        normalized_topics = {}

        if isinstance(topics, dict):
            for topic_id, terms in topics.items():
                if topic_id == -1:
                    continue
                normalized_topics[topic_id] = terms or []

        elif isinstance(topics, list):
            for topic in topics:
                if not isinstance(topic, dict):
                    continue
                topic_id = topic.get("topic_id")
                if topic_id is not None:
                    normalized_topics[topic_id] = topic.get("terms", [])

        else:
            raise TypeError(
                "topics must be a BERTopic dictionary or an LDA topic list."
            )

        rows = []

        for topic_id, terms in sorted(
            normalized_topics.items(), key=lambda item: str(item[0])
        ):
            column = f"topic_{topic_id}"

            if column not in topic_distribution_df.columns:
                raise ValueError(f"Topic {topic_id} has no distribution column.")

            scores = pd.to_numeric(
                topic_distribution_df[column], errors="coerce"
            ).fillna(0)

            associated = topic_distribution_df.loc[scores > 0].copy()
            associated_scores = scores.loc[scores > 0]

            if associated.empty:
                rows.append({
                    "model": model_name, "topic_id": topic_id,
                    "keywords": ModelEvaluator._topic_terms_to_text(terms),
                    "topic_prevalence_pct": 0.0,
                    "representative_review_rank": np.nan,
                    "topic_probability_or_weight": np.nan,
                    "rating": np.nan, "representative_review": "",
                    "human_topic_label": "", "human_interpretation": "",
                    "coherence_observation": "", "is_topic_coherent": "",
                })
                continue

            # Select the most representative reviews by topic weight.
            selected_indices = associated_scores.nlargest(
                top_n_reviews
            ).index

            prevalence = float((scores > 0).mean() * 100)
            keyword_text = ModelEvaluator._topic_terms_to_text(terms)

            for rank, index in enumerate(selected_indices, start=1):
                review = associated.loc[index, review_text_column]

                rating = (
                    associated.loc[index, "rating"]
                    if "rating" in associated.columns
                    else np.nan
                )

                rows.append({
                    "model": model_name,
                    "topic_id": topic_id,
                    "keywords": keyword_text,
                    "topic_prevalence_pct": prevalence,
                    "representative_review_rank": rank,
                    "topic_probability_or_weight": float(scores.loc[index]),
                    "rating": rating,
                    "representative_review": review,
                    "human_topic_label": "",
                    "human_interpretation": "",
                    "coherence_observation": "",
                    "is_topic_coherent": ""
                })

        columns = [
            "model",
            "topic_id",
            "keywords",
            "topic_prevalence_pct",
            "representative_review_rank",
            "topic_probability_or_weight",
            "rating",
            "representative_review",
            "human_topic_label",
            "human_interpretation",
            "coherence_observation",
            "is_topic_coherent"
        ]

        return pd.DataFrame(rows, columns=columns)

    @staticmethod
    def create_summary_report(
        lda_results: Dict,
        bertopic_results: Dict,
        output_path: Optional[str] = None
    ) -> str:
        """
        Create a results-driven comparison report.

        The method accepts the result dictionaries produced by the project
        pipeline. Missing optional metrics are reported as N/A rather than
        replaced with invented findings.
        """
        fmt = ModelEvaluator._fmt_num
        report = []

        def add_section(title: str):
            report.append(title)
            report.append("-" * 80)

        def append_one_star_results(label: str, frame: Any):
            report.append(f"{label} - One-star review aspect percentages:")

            if not isinstance(frame, pd.DataFrame) or frame.empty:
                report.append("  Not available.")
                return

            required = {"topic_id", "pct_of_one_star_reviews"}
            if not required.issubset(frame.columns):
                report.append(
                    "  DataFrame does not contain the expected "
                    "'topic_id' and 'one_star_percentage' columns."
                )
                return

            for _, row in frame.sort_values(
                "pct_of_one_star_reviews", ascending=False
            ).iterrows():
                report.append(
                    f"  Topic {row['topic_id']}: "
                    f"{fmt(row['pct_of_one_star_reviews'], 2)}%"
                )

        report.extend([
            "=" * 80,
            "ASPECT-BASED TOPIC MODELING AND SENTIMENT ANALYSIS",
            "MODEL COMPARISON REPORT",
            "=" * 80,
            ""
        ])

        # Dataset statistics
        add_section("DATASET STATISTICS")
        stats = lda_results.get("dataset_stats")

        if isinstance(stats, dict):
            report.append(
                f"Total Reviews: {stats.get('total_reviews', 'N/A')}"
            )
            report.append(
                f"Average Rating: {fmt(stats.get('avg_rating'), 2)}"
            )
            report.append(
                "Average Text Length: "
                f"{fmt(stats.get('avg_text_length'), 0)} chars"
            )
        else:
            report.append("Dataset statistics: N/A")

        report.append("")

        # Model configuration and coherence
        add_section("TOPIC MODELING RESULTS")

        lda_topic_count = lda_results.get(
            "optimal_topics", lda_results.get("num_topics")
        )
        lda_coherence = lda_results.get(
            "best_coherence", lda_results.get("lda_coherence")
        )

        bertopic_topic_count = bertopic_results.get("num_topics")
        bertopic_coherence = bertopic_results.get(
            "best_coherence", bertopic_results.get("bertopic_coherence")
        )

        report.append("LDA:")
        report.append(f"  Topic Count: {lda_topic_count or 'N/A'}")
        report.append(f"  Coherence: {fmt(lda_coherence)}")

        report.append("BERTopic:")
        report.append(f"  Topic Count: {bertopic_topic_count or 'N/A'}")
        report.append(f"  Coherence: {fmt(bertopic_coherence)}")
        if lda_topic_count != bertopic_topic_count:
            report.append("  Topic counts differ; use matched-count sweep rows for controlled comparisons.")
        for label, results in (("LDA", lda_results), ("BERTopic", bertopic_results)):
            quality = results.get("topic_quality")
            if quality:
                report.append(
                    f"{label} diversity: {fmt(quality['diversity'])}; "
                    f"near-duplicate pairs: {len(quality['redundant_pairs'])}; "
                    f"mean keyword stability: {fmt(results.get('stability'))}; "
                    f"mean assignment ARI: {fmt(results.get('assignment_ari'))}"
                )
                report.append(f"  Topic sizes: {quality['topic_sizes']}")

        if (
            lda_coherence is not None
            and bertopic_coherence is not None
            and np.isfinite(float(lda_coherence))
            and np.isfinite(float(bertopic_coherence))
        ):
            report.append(
                "  BERTopic minus LDA coherence: "
                f"{fmt(float(bertopic_coherence) - float(lda_coherence))}"
            )

        report.append("")

        # Topic-count sweep, if supplied by the pipeline
        coherence_comparison = lda_results.get(
            "coherence_comparison",
            bertopic_results.get("coherence_comparison")
        )

        add_section("COHERENCE COMPARISON ACROSS TOPIC COUNTS")

        if (
            isinstance(coherence_comparison, pd.DataFrame)
            and not coherence_comparison.empty
        ):
            expected = {
                "num_topics", "lda_coherence", "bertopic_coherence"
            }

            if expected.issubset(coherence_comparison.columns):
                report.append(
                    "Topic count | LDA coherence | BERTopic coherence"
                )
                for _, row in coherence_comparison.sort_values(
                    "num_topics"
                ).iterrows():
                    report.append(
                        f"{row['num_topics']:>11} | "
                        f"{fmt(row['lda_coherence']):>13} | "
                        f"{fmt(row['bertopic_coherence']):>18}"
                    )
            else:
                report.append(
                    "A coherence comparison was supplied, but it is missing "
                    "one or more expected columns."
                )
        else:
            report.append(
                "No topic-count comparison table was supplied."
            )

        report.append(
            "Both models use the same evaluation corpus and top-10 U_Mass rules. "
            "Consult keyword audit files for coverage; scores may still be biased "
            "by excluded keywords. An ineligible topic makes the overall score N/A."
        )
        report.append("")

        # Automated semantic grouping
        add_section("AUTOMATED SEMANTIC GROUPING (SUPPLEMENTARY)")

        grouping = lda_results.get(
            "semantic_grouping",
            bertopic_results.get("semantic_grouping")
        )

        if isinstance(grouping, dict):
            report.append(
                f"LDA keyword grouping score: "
                f"{fmt(grouping.get('lda_grouping_score'))}"
            )
            report.append(
                f"BERTopic keyword grouping score: "
                f"{fmt(grouping.get('bertopic_grouping_score'))}"
            )
        else:
            report.append("Automated semantic grouping scores: N/A")

        report.append(
            "This is an exact-keyword heuristic, not a human qualitative "
            "evaluation. Inspect the generated topic worksheet and record "
            "human labels and observations separately."
        )
        report.append("")

        # Negative drivers
        add_section("NEGATIVE RATING ASSOCIATIONS (NOT CAUSAL)")
        report.append(
            "Rates, prevalence, and intervals describe the analyzed sample. "
            "Rating-balanced sampling changes these quantities; intervals do not "
            "adjust for the sampling design, model fitting, multiple comparisons "
            "or confounding. The legacy impact score is a prevalence heuristic."
        )
        report.append(
            "Topics are not confirmed product defects; use independent human topic-type assessments."
        )

        for label, results in (
            ("LDA", lda_results),
            ("BERTopic", bertopic_results)
        ):
            drivers = results.get("negative_drivers")
            report.append(f"{label}:")

            if isinstance(drivers, pd.DataFrame) and not drivers.empty:
                for _, driver in drivers.head(5).iterrows():
                    report.append(
                        f"  Topic {driver.get('topic_id', 'N/A')}: "
                        f"{driver.get('keywords', 'N/A')}"
                    )
                    report.append(
                        f"    Impact score: "
                        f"{fmt(driver.get('impact_score'))}"
                    )
                    if "negative_rate_difference" in driver.index:
                        report.append(
                            "    P(negative|topic) - P(negative|other): "
                            f"{fmt(driver.get('negative_rate_difference'))} "
                            f"(95% CI {fmt(driver.get('difference_ci_lower'))}, "
                            f"{fmt(driver.get('difference_ci_upper'))})"
                        )
                        report.append(
                            "    Interval classification (not a causal claim): "
                            f"{driver.get('association_class', 'N/A')}"
                        )
                    if "pct_negative_reviews" in driver.index:
                        report.append(
                            "    Percentage of negative reviews: "
                            f"{fmt(driver.get('pct_negative_reviews'), 2)}%"
                        )
            else:
                report.append("  No negative-driver results available.")

        report.append("")

        # One-star aspect percentages
        add_section("ONE-STAR REVIEW ASPECT PERCENTAGES")
        append_one_star_results(
            "LDA", lda_results.get("one_star_percentages")
        )
        report.append("")
        append_one_star_results(
            "BERTopic", bertopic_results.get("one_star_percentages")
        )
        report.append(
            "Primary results use exactly one dominant topic per review for both "
            "models. LDA soft-membership results are supplementary."
        )
        report.append("")

        # Sentiment summary
        add_section("SENTIMENT SUMMARY")

        for label, results in (
            ("LDA", lda_results),
            ("BERTopic", bertopic_results)
        ):
            sentiment = results.get("aspect_sentiment")

            report.append(f"{label}:")
            if isinstance(sentiment, pd.DataFrame) and not sentiment.empty:
                if "avg_rating" in sentiment.columns:
                    report.append(
                        f"  Unweighted mean of topic ratings: "
                        f"{fmt(sentiment['avg_rating'].mean(), 2)}"
                    )
                if {"avg_rating", "count_docs"}.issubset(sentiment.columns):
                    report.append(
                        "  Review-weighted mean rating: "
                        f"{fmt(ModelEvaluator.rating_summary(sentiment)['review_weighted_mean_rating'], 2)}"
                    )
                if "negative_sentiment_score" in sentiment.columns:
                    report.append(
                        "  Unweighted mean negative sentiment score: "
                        f"{fmt(sentiment['negative_sentiment_score'].mean())}"
                    )
            else:
                report.append("  Aspect sentiment results: N/A")

        report.append("")
        report.append("=" * 80)

        report_text = "\n".join(report)

        if output_path:
            destination = Path(output_path)
            destination.parent.mkdir(parents=True, exist_ok=True)

            with destination.open("w", encoding="utf-8") as file:
                file.write(report_text)

            print(f"Report saved to {destination}")

        return report_text

    @staticmethod
    def visualize_comparison(
        lda_sentiment_df: pd.DataFrame,
        bertopic_sentiment_df: pd.DataFrame,
        title: str = "LDA vs BERTopic - Sentiment Analysis"
    ):
        """Create a side-by-side visualization of average topic ratings."""
        required = {"topic_id", "avg_rating"}

        for name, frame in (
            ("LDA", lda_sentiment_df),
            ("BERTopic", bertopic_sentiment_df)
        ):
            if not isinstance(frame, pd.DataFrame):
                raise TypeError(f"{name} sentiment results must be a DataFrame.")
            missing = required - set(frame.columns)
            if missing:
                raise ValueError(
                    f"{name} sentiment results are missing columns: "
                    f"{sorted(missing)}"
                )

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        for ax, sentiment, model_name in (
            (axes[0], lda_sentiment_df, "LDA"),
            (axes[1], bertopic_sentiment_df, "BERTopic")
        ):
            ratings = pd.to_numeric(
                sentiment["avg_rating"], errors="coerce"
            ).fillna(0)

            ax.bar(
                sentiment["topic_id"].astype(str),
                ratings,
                color=plt.cm.RdYlGn(ratings / 5.0)
            )
            ax.axhline(y=3, color="gray", linestyle="--", alpha=0.5)
            ax.set_ylabel("Average Rating")
            ax.set_xlabel("Topic ID")
            ax.set_ylim([0, 5])
            ax.set_title(f"{model_name} Model")

        fig.suptitle(title, fontsize=14, fontweight="bold")
        fig.tight_layout()
        return fig
