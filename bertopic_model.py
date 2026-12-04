
"""
BERTopic neural topic modeling implementation.
Uses contextual embeddings to identify semantically related topics.
"""

from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP
from evaluation import SharedCoherenceCorpus
import logging
import os
import re

logging.basicConfig(level=logging.WARNING)

DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

class BERTopicModel:
    """BERTopic neural topic model using transformer embeddings."""

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        language: str = "english",
        random_state: int = 42,
        embedding_revision: str = None,
    ):
        """
        Initialize BERTopic model.

        Args:
            embedding_model: Sentence transformer model to use.
            language: Language for stopword removal.
        """
        self.embedding_model_name = embedding_model
        self.embedding_revision = (embedding_revision if embedding_revision is not None
                                   else os.environ.get("NLP_EMBEDDING_REVISION",
                                                       DEFAULT_EMBEDDING_REVISION))
        if not re.fullmatch(r"[0-9a-f]{40}", self.embedding_revision):
            raise ValueError("Embedding revision must be a full lowercase 40-character commit SHA.")
        self.language = language
        self.random_state = random_state
        self.embeddings = None
        self.embedding_texts = None
        self.model = None
        self._sentence_model = None
        self.training_num_topics = None

    def _get_sentence_model(self):
        if self._sentence_model is None:
            device = "cuda" if torch.cuda.is_available() else None
            try:
                self._sentence_model = SentenceTransformer(
                    self.embedding_model_name,
                    device=device,
                    revision=self.embedding_revision,
                )
            except (OSError, ValueError) as exc:
                raise RuntimeError(
                    f"Could not load sentence transformer {self.embedding_model_name!r} "
                    f"at pinned revision {self.embedding_revision}. Check the revision, "
                    "model cache, and Hugging Face access."
                ) from exc
            print(f"Sentence embedding device: {self._sentence_model.device}")

        return self._sentence_model

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate sentence embeddings for texts."""
        texts = list(texts)

        print(
            f"Generating embeddings using "
            f"{self.embedding_model_name}..."
        )

        sentence_model = self._get_sentence_model()

        self.embeddings = sentence_model.encode(
            texts,
            show_progress_bar=True
        )

        self.embedding_texts = texts

        print(
            f"Generated {len(self.embeddings)} embeddings "
            f"of dimension {self.embeddings.shape[1]}"
        )

        return self.embeddings

    def train(
        self,
        texts: List[str],
        num_topics: int = 10,
        min_topic_size: int = 10
    ):
        """
        Train BERTopic model.

        Args:
            texts: List of review texts (already preprocessed).
            num_topics: Target number of topics.
            min_topic_size: Unused with KMeans, which does not
                            enforce a minimum size.

        Returns:
            Topic assignments and probabilities. KMeans does not
            produce probabilities, so the second return value is None.
        """
        texts = list(texts)

        # Generate embeddings if they are missing or belong to
        # a different set of input texts.
        if (
            self.embeddings is None
            or self.embedding_texts != texts
        ):
            self.generate_embeddings(texts)

        if num_topics > len(texts):
            raise ValueError(
                "num_topics cannot exceed the number of documents."
            )

        print(f"Training BERTopic with {num_topics} topics...")

        # Initialize clustering with KMeans for consistent topics.
        clustering_model = KMeans(
            n_clusters=num_topics,
            random_state=self.random_state,
            n_init=10
        )

        self.model = BERTopic(
            embedding_model=self._get_sentence_model(),
            language=self.language,
            hdbscan_model=clustering_model,
            umap_model=UMAP(n_neighbors=15, n_components=5,
                            min_dist=0.0, metric="cosine",
                            random_state=self.random_state),
            vectorizer_model=CountVectorizer(
                stop_words="english", ngram_range=(1, 2)
            ),
            verbose=True
        )

        topics, probabilities = self.model.fit_transform(
            texts,
            self.embeddings
        )
        self.training_num_topics = num_topics

        print("BERTopic training complete!")

        return topics, probabilities

    def calculate_coherence(
        self,
        tokenized_texts,
        top_n: int = 10,
        label: str = "BERTopic"
    ) -> float:
        """Evaluate displayed keywords using the shared U_Mass procedure."""
        if self.model is None:
            raise ValueError("Model not trained yet")
        corpus = tokenized_texts
        if not isinstance(corpus, SharedCoherenceCorpus):
            corpus = SharedCoherenceCorpus(
                [" ".join(text) if not isinstance(text, str) else text
                 for text in tokenized_texts]
            )
        topics = {topic_id: self.model.get_topic(topic_id)[:top_n]
                  if self.model.get_topic(topic_id) else []
                  for topic_id in sorted(set(self.model.topics_))
                  if topic_id != -1}
        score, self.coherence_audit = corpus.evaluate(topics)
        corpus.report_audit(label, self.coherence_audit)
        print(f"{label} U_Mass Coherence: {score:.4f}")
        return score

    def get_topics(
        self,
        top_n: int = 10
    ) -> Dict[int, List[Tuple[str, float]]]:
        """Get topics with top keywords."""
        if self.model is None:
            raise ValueError("Model not trained yet")

        topics_dict = {}

        for topic_id in sorted(set(self.model.topics_)):
            if topic_id != -1:
                keywords = self.model.get_topic(topic_id)

                topics_dict[topic_id] = keywords[:top_n] if keywords else []

        return topics_dict

    def get_topic_info(self) -> pd.DataFrame:
        """Get detailed information about all topics."""
        if self.model is None:
            raise ValueError("Model not trained yet")

        return self.model.get_topic_info()

    def get_document_topics(self, text: str) -> Dict[int, float]:
        """Get the assigned topic and its strength (1.0 for KMeans)."""
        if self.model is None:
            raise ValueError("Model not trained yet")

        topics, probabilities = self.model.transform([text])

        topic_dist = {}

        if probabilities is None:
            return {
                topic_id: 1.0
                for topic_id in topics
                if topic_id != -1
            }

        for topic_id, prob in zip(topics, probabilities):
            if topic_id != -1:
                topic_dist[topic_id] = float(prob)

        return topic_dist

    def get_review_topic_distribution(
        self,
        df: pd.DataFrame,
        text_column: str = 'text_cleaned'
    ) -> pd.DataFrame:
        """Get topic assignments for reviews; KMeans assignments are one-hot."""
        if self.model is None:
            raise ValueError("Model not trained yet")

        print("Generating topic distributions for all reviews...")

        texts = df[text_column].tolist()
        if self.embedding_texts == texts and len(self.model.topics_) == len(texts):
            topics, probabilities = self.model.topics_, None
        else:
            topics, probabilities = self.model.transform(texts)

        topic_ids = sorted(set(self.model.topics_) - {-1})

        results = []

        for idx, (row, topic) in enumerate(
            zip(df.itertuples(), topics)
        ):
            if probabilities is None:
                prob = 1.0
            elif isinstance(probabilities, np.ndarray) and probabilities.ndim == 2:
                topic_col_idx = topic_ids.index(topic) if topic in topic_ids else 0
                prob = float(probabilities[idx][topic_col_idx])
            else:
                prob = float(probabilities[idx])

            doc_dict = {}

            for topic_id in topic_ids:
                if topic_id == topic:
                    doc_dict[f'topic_{topic_id}'] = prob
                else:
                    doc_dict[f'topic_{topic_id}'] = 0.0

            doc_dict['review_id'] = row.Index
            if hasattr(row, "text"):
                doc_dict["text"] = row.text
            
            doc_dict['rating'] = (
                row.rating
                if hasattr(row, 'rating')
                else row.star_rating
            )

            results.append(doc_dict)

        return pd.DataFrame(results).fillna(0)

    def reduce_topics(self, nr_topics: int):
        """Reduce number of topics using merging."""
        if self.model is None:
            raise ValueError("Model not trained yet")

        print(f"Reducing to {nr_topics} topics...")

        self.model.reduce_topics(nr_topics=nr_topics)

        print("Topics reduced!")

    def save_model(self, path: str):
        """Save model to disk."""
        if self.model is None:
            raise ValueError("No model to save")

        self.model.save(path)

        print(f"Model saved to {path}")

    def load_model(self, path: str):
        """Load model from disk."""
        self.model = BERTopic.load(path)

        print(f"Model loaded from {path}")
