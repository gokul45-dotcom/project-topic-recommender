"""
recommender.py
--------------
Core NLP & Content-Based Filtering Engine for the
AI Project Topic Recommender System (Data Alcott Systems - Task AI-SS-003).

Implements:
- NLTK text preprocessing (lowercasing, regex cleaning, tokenization,
  stopword removal, and WordNet lemmatization)
- TF-IDF Vectorization (unigrams + bigrams)
- Cosine Similarity scoring
- Filtering by Difficulty, Domain, and Technology
- K-Means Topic Clustering & 2D SVD visualization
- Matplotlib chart generation (thread-safe Agg backend)
"""

from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parent / "data" / ".mplcache"),
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from dataset import load_project_dataset

# Fallback English stopwords used if NLTK stopwords corpus is unavailable
FALLBACK_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "having", "he", "her", "here", "hers", "herself", "him", "himself",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off",
    "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "s", "same", "she", "should", "so", "some", "such", "t",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "you", "your", "yours",
    "yourself", "yourselves", "using", "build", "create", "develop", "design",
    "system", "application", "project",
}

DEFAULT_DOMAIN_TRENDS = {
    "Artificial Intelligence": 94,
    "Machine Learning": 92,
    "Natural Language Processing": 89,
    "Data Science": 87,
    "Cybersecurity": 85,
    "Healthcare": 83,
    "Web Development": 80,
    "Finance": 78,
    "Internet of Things": 76,
    "Agriculture": 74,
}


def ensure_nltk_resources() -> dict[str, bool]:
    """
    Verify required NLTK corpora are available; attempt silent download if missing.
    Returns availability flags so preprocessing can gracefully fall back offline.
    """
    resources = {
        "punkt": ["tokenizers/punkt", "tokenizers/punkt.zip"],
        "punkt_tab": ["tokenizers/punkt_tab", "tokenizers/punkt_tab.zip"],
        "stopwords": ["corpora/stopwords", "corpora/stopwords.zip"],
        "wordnet": ["corpora/wordnet", "corpora/wordnet.zip"],
        "omw-1.4": ["corpora/omw-1.4", "corpora/omw-1.4.zip"],
    }
    status: dict[str, bool] = {}
    for pkg, paths in resources.items():
        found = False
        for path in paths:
            try:
                nltk.data.find(path)
                found = True
                break
            except LookupError:
                continue
        if not found:
            try:
                nltk.download(pkg, quiet=True)
                for path in paths:
                    try:
                        nltk.data.find(path)
                        found = True
                        break
                    except LookupError:
                        continue
            except Exception:
                found = False
        status[pkg] = found
    return status


class ProjectTopicRecommender:
    """
    Content-based recommender engine using NLTK preprocessing, TF-IDF vectorization,
    cosine similarity, and K-Means topic clustering.
    """

    def __init__(self, n_clusters: int = 5) -> None:
        self.nltk_status = ensure_nltk_resources()
        self.lemmatizer = WordNetLemmatizer()

        if self.nltk_status.get("stopwords"):
            self.stop_words = set(stopwords.words("english")) | {
                "using", "build", "create", "develop", "design", "system", "project"
            }
        else:
            self.stop_words = set(FALLBACK_STOPWORDS)

        self.df = load_project_dataset()
        self.n_clusters = min(n_clusters, max(2, len(self.df) // 4))

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            max_features=3000,
        )
        self.tfidf_matrix = None
        self.cluster_labels_map: dict[int, str] = {}
        self.svd_coords: np.ndarray | None = None

        self._fit_engine()

    def preprocess_text(self, text: str) -> str:
        """
        Perform full NLP text preprocessing:
        1. Lowercase conversion
        2. Special character removal
        3. Tokenization
        4. Stopword removal
        5. Lemmatization
        """
        if not text or not isinstance(text, str):
            return ""

        # 1. Lowercase conversion
        cleaned = text.lower()

        # Normalize common tech terms before punctuation removal
        cleaned = cleaned.replace("c++", "cpp").replace("c#", "csharp")
        cleaned = cleaned.replace("node.js", "nodejs").replace("chart.js", "chartjs")
        cleaned = cleaned.replace("scikit-learn", "scikitlearn")

        # 2. Special character removal (retain alphanumeric and spaces)
        cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        # 3. Tokenization
        if self.nltk_status.get("punkt") or self.nltk_status.get("punkt_tab"):
            try:
                tokens = word_tokenize(cleaned)
            except LookupError:
                tokens = cleaned.split()
        else:
            tokens = cleaned.split()

        # 4. Stopword removal & 5. Lemmatization
        processed_tokens: list[str] = []
        for token in tokens:
            if len(token) < 2 or token in self.stop_words:
                continue
            if self.nltk_status.get("wordnet"):
                try:
                    lemma = self.lemmatizer.lemmatize(token)
                except LookupError:
                    lemma = token
            else:
                lemma = token
            processed_tokens.append(lemma)

        return " ".join(processed_tokens)

    def _build_project_document(self, row: pd.Series) -> str:
        """
        Combine project fields with semantic weighting so title, domain,
        and technologies carry strong signal alongside the full description.
        """
        title = row["Project Title"]
        domain = row["Domain"]
        technologies = row["Technologies"]
        description = row["Description"]
        difficulty = row["Difficulty Level"]

        combined = (
            f"{title} {title} "
            f"{domain} {domain} "
            f"{technologies} {technologies} "
            f"{description} "
            f"{difficulty}"
        )
        return self.preprocess_text(combined)

    def _fit_engine(self) -> None:
        """Preprocess project corpus, build TF-IDF matrix, and cluster topics."""
        self.df["Processed Text"] = self.df.apply(self._build_project_document, axis=1)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["Processed Text"])

        # Bonus Feature: K-Means topic clustering
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.df["Cluster ID"] = kmeans.fit_predict(self.tfidf_matrix)

        feature_names = np.array(self.vectorizer.get_feature_names_out())
        order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
        self.cluster_labels_map = {}
        for cluster_idx in range(self.n_clusters):
            top_terms = [
                feature_names[ind]
                for ind in order_centroids[cluster_idx, :4]
                if len(feature_names[ind]) > 2
            ][:3]
            label = ", ".join(top_terms).title() if top_terms else f"Group {cluster_idx + 1}"
            self.cluster_labels_map[cluster_idx] = f"Cluster {cluster_idx + 1}: {label}"

        self.df["Cluster Label"] = self.df["Cluster ID"].map(self.cluster_labels_map)

        # 2D projection for cluster visualization
        svd = TruncatedSVD(n_components=2, random_state=42)
        self.svd_coords = svd.fit_transform(self.tfidf_matrix)
        self.df["SVD_X"] = self.svd_coords[:, 0]
        self.df["SVD_Y"] = self.svd_coords[:, 1]

    def build_student_profile_text(self, profile: dict[str, Any]) -> str:
        """Combine student profile attributes into a weighted query string."""
        interests = str(profile.get("interests", "")).strip()
        skills = str(profile.get("skills", "")).strip()
        department = str(profile.get("department", "")).strip()
        preferred_domain = str(profile.get("preferred_domain", "")).strip()
        experience_level = str(profile.get("experience_level", "")).strip()
        preferred_difficulty = str(profile.get("preferred_difficulty", "")).strip()
        tech_preferences = str(profile.get("tech_preferences", "")).strip()

        # Weight primary matching attributes (interests, skills, domain, tech prefs)
        combined = (
            f"{interests} {interests} "
            f"{skills} {skills} "
            f"{preferred_domain} {preferred_domain} "
            f"{tech_preferences} {tech_preferences} "
            f"{department} "
            f"{experience_level} {preferred_difficulty}"
        )
        return combined

    def recommend(
        self,
        profile: dict[str, Any],
        top_n: int = 5,
        difficulty_filter: str = "All",
        domain_filter: str = "All",
        tech_filter: str = "",
    ) -> dict[str, Any]:
        """
        Execute the full recommendation workflow:
        1. Combine student interests, skills, domain, and academic background
        2. Preprocess student profile text with NLTK
        3. Transform with fitted TF-IDF vectorizer
        4. Compute cosine similarity against all project topics
        5. Sort by similarity score descending
        6. Apply difficulty, domain, and technology filters
        7. Return Top-N recommendations with match percentages & matched terms
        """
        raw_profile_text = self.build_student_profile_text(profile)
        processed_profile = self.preprocess_text(raw_profile_text)

        if not processed_profile:
            return {
                "recommendations": [],
                "processed_profile": "",
                "total_candidates": 0,
                "filtered_candidates": 0,
                "error": "Please provide technical skills, interests, or a preferred domain.",
            }

        profile_vector = self.vectorizer.transform([processed_profile])
        similarity_scores = cosine_similarity(profile_vector, self.tfidf_matrix).flatten()

        scored_df = self.df.copy()
        scored_df["Similarity Raw"] = similarity_scores
        scored_df["Match Percentage"] = np.round(similarity_scores * 100.0, 1)

        # Identify overlapping preprocessed tokens for explainability
        profile_tokens = set(processed_profile.split())
        matched_keywords_list: list[str] = []
        for doc_text in scored_df["Processed Text"]:
            doc_tokens = set(str(doc_text).split())
            overlap = sorted(profile_tokens.intersection(doc_tokens))
            matched_keywords_list.append(", ".join(overlap[:6]) if overlap else "Contextual match")
        scored_df["Matched Keywords"] = matched_keywords_list

        # Sort descending by similarity score
        scored_df = scored_df.sort_values(
            by=["Similarity Raw", "Topic ID"], ascending=[False, True]
        )

        # Apply filters
        filtered_df = scored_df.copy()
        if difficulty_filter and difficulty_filter.lower() != "all":
            filtered_df = filtered_df[
                filtered_df["Difficulty Level"].str.lower() == difficulty_filter.strip().lower()
            ]

        if domain_filter and domain_filter.lower() != "all":
            filtered_df = filtered_df[
                filtered_df["Domain"].str.lower() == domain_filter.strip().lower()
            ]

        if tech_filter and tech_filter.strip().lower() != "all":
            needle = tech_filter.strip().lower()
            filtered_df = filtered_df[
                filtered_df["Technologies"].str.lower().str.contains(re.escape(needle), na=False)
            ]

        top_df = filtered_df.head(max(1, int(top_n)))

        recommendations: list[dict[str, Any]] = []
        for rank, (_, row) in enumerate(top_df.iterrows(), start=1):
            recommendations.append(
                {
                    "rank": rank,
                    "topic_id": row["Topic ID"],
                    "title": row["Project Title"],
                    "description": row["Description"],
                    "domain": row["Domain"],
                    "technologies": row["Technologies"],
                    "tech_list": [t.strip() for t in row["Technologies"].split(",") if t.strip()],
                    "difficulty": row["Difficulty Level"],
                    "duration": row["Estimated Duration"],
                    "match_percentage": float(row["Match Percentage"]),
                    "cluster_label": row["Cluster Label"],
                    "matched_keywords": row["Matched Keywords"],
                }
            )

        return {
            "recommendations": recommendations,
            "processed_profile": processed_profile,
            "total_candidates": len(scored_df),
            "filtered_candidates": len(filtered_df),
            "error": None,
        }

    def get_all_projects(
        self,
        domain: str = "All",
        difficulty: str = "All",
        technology: str = "",
        search_query: str = "",
    ) -> list[dict[str, Any]]:
        """Filter and return all project topics for the Explore Projects page."""
        filtered = self.df.copy()

        if domain and domain.lower() != "all":
            filtered = filtered[filtered["Domain"].str.lower() == domain.strip().lower()]

        if difficulty and difficulty.lower() != "all":
            filtered = filtered[
                filtered["Difficulty Level"].str.lower() == difficulty.strip().lower()
            ]

        if technology and technology.strip().lower() != "all":
            tech_needle = re.escape(technology.strip().lower())
            filtered = filtered[
                filtered["Technologies"].str.lower().str.contains(tech_needle, na=False)
            ]

        if search_query and search_query.strip():
            q = re.escape(search_query.strip().lower())
            mask = (
                filtered["Project Title"].str.lower().str.contains(q, na=False)
                | filtered["Description"].str.lower().str.contains(q, na=False)
                | filtered["Domain"].str.lower().str.contains(q, na=False)
                | filtered["Technologies"].str.lower().str.contains(q, na=False)
            )
            filtered = filtered[mask]

        projects: list[dict[str, Any]] = []
        for _, row in filtered.iterrows():
            projects.append(
                {
                    "topic_id": row["Topic ID"],
                    "title": row["Project Title"],
                    "description": row["Description"],
                    "domain": row["Domain"],
                    "technologies": row["Technologies"],
                    "tech_list": [t.strip() for t in row["Technologies"].split(",") if t.strip()],
                    "difficulty": row["Difficulty Level"],
                    "duration": row["Estimated Duration"],
                    "cluster_label": row["Cluster Label"],
                }
            )
        return projects

    def get_trending_domains(
        self, session_domain_hits: dict[str, int] | None = None
    ) -> list[dict[str, Any]]:
        """
        Compute trending project domains combining base industry relevance,
        topic coverage, and live session interest counts.
        """
        hits = session_domain_hits or {}
        domain_counts = self.df["Domain"].value_counts().to_dict()
        results: list[dict[str, Any]] = []
        for domain, count in domain_counts.items():
            base_score = DEFAULT_DOMAIN_TRENDS.get(domain, 75)
            boost = min(10, hits.get(domain, 0) * 2)
            trend_score = min(100, base_score + boost)
            results.append(
                {
                    "domain": domain,
                    "topic_count": int(count),
                    "trend_score": int(trend_score),
                    "session_queries": int(hits.get(domain, 0)),
                }
            )
        results.sort(key=lambda item: (-item["trend_score"], item["domain"]))
        return results

    def get_cluster_summary(self) -> list[dict[str, Any]]:
        """Return summary statistics for each K-Means project topic cluster."""
        summary: list[dict[str, Any]] = []
        for cid in sorted(self.cluster_labels_map.keys()):
            subset = self.df[self.df["Cluster ID"] == cid]
            top_domains = subset["Domain"].value_counts().head(2).index.tolist()
            summary.append(
                {
                    "cluster_id": int(cid + 1),
                    "label": self.cluster_labels_map[cid],
                    "count": int(len(subset)),
                    "top_domains": ", ".join(top_domains),
                    "sample_titles": subset["Project Title"].head(3).tolist(),
                }
            )
        return summary

    def render_similarity_chart(self, recommendations: list[dict[str, Any]]) -> bytes:
        """Render a horizontal Matplotlib bar chart of recommendation match scores."""
        fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=130)
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#f8faff")

        if not recommendations:
            ax.text(
                0.5, 0.5,
                "No recommendations to visualize yet.",
                ha="center", va="center", fontsize=12, color="#64748b",
            )
            ax.axis("off")
        else:
            titles = [
                (r["title"][:38] + "...") if len(r["title"]) > 41 else r["title"]
                for r in reversed(recommendations)
            ]
            scores = [r["match_percentage"] for r in reversed(recommendations)]
            palette = ["#7c3aed", "#6d28d9", "#4f46e5", "#3b82f6", "#2563eb"]
            colors = [palette[i % len(palette)] for i in range(len(scores))]

            bars = ax.barh(titles, scores, color=colors, height=0.58, edgecolor="none")
            max_score = max(scores) if scores else 100
            ax.set_xlim(0, max(100, max_score + 12))
            ax.set_xlabel("Cosine Similarity Match (%)", fontsize=10, fontweight="bold", color="#1e293b")
            ax.set_title(
                "Top Project Recommendations — Similarity Score (%)",
                fontsize=12, fontweight="bold", color="#1e1b4b", pad=12,
            )
            ax.grid(axis="x", linestyle="--", alpha=0.45, color="#cbd5e1")
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="both", labelsize=9, colors="#334155")

            for bar, score in zip(bars, scores):
                ax.text(
                    bar.get_width() + 1.2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{score:.1f}%",
                    va="center", ha="left", fontsize=9, fontweight="bold", color="#312e81",
                )

        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf.getvalue()

    def render_trending_domains_chart(
        self, session_domain_hits: dict[str, int] | None = None
    ) -> bytes:
        """Render a Matplotlib chart of trending project domains."""
        trends = self.get_trending_domains(session_domain_hits)
        domains = [t["domain"] for t in reversed(trends)]
        scores = [t["trend_score"] for t in reversed(trends)]

        fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=130)
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#f8faff")

        colors = plt.cm.cool(np.linspace(0.25, 0.85, len(domains)))
        bars = ax.barh(domains, scores, color=colors, height=0.62)
        ax.set_xlim(0, 112)
        ax.set_xlabel("Demand & Trend Index", fontsize=10, fontweight="bold", color="#1e293b")
        ax.set_title(
            "Trending Project Domains in Student Support NLP",
            fontsize=12, fontweight="bold", color="#1e1b4b", pad=12,
        )
        ax.grid(axis="x", linestyle="--", alpha=0.45, color="#cbd5e1")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", labelsize=9, colors="#334155")

        for bar, score in zip(bars, scores):
            ax.text(
                bar.get_width() + 1.2,
                bar.get_y() + bar.get_height() / 2,
                f"{score}",
                va="center", ha="left", fontsize=9, fontweight="bold", color="#312e81",
            )

        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf.getvalue()

    def render_cluster_chart(self) -> bytes:
        """Render a 2D SVD scatter plot of K-Means project topic clusters."""
        fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=130)
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#f8faff")

        cluster_colors = ["#2563eb", "#7c3aed", "#0891b2", "#4f46e5", "#9333ea", "#0284c7"]
        for cid in sorted(self.cluster_labels_map.keys()):
            subset = self.df[self.df["Cluster ID"] == cid]
            ax.scatter(
                subset["SVD_X"],
                subset["SVD_Y"],
                s=85,
                alpha=0.85,
                color=cluster_colors[cid % len(cluster_colors)],
                edgecolors="#ffffff",
                linewidth=0.9,
                label=self.cluster_labels_map[cid],
            )

        ax.set_title(
            "Project Topic Clusters (TF-IDF + K-Means + 2D SVD)",
            fontsize=12, fontweight="bold", color="#1e1b4b", pad=12,
        )
        ax.set_xlabel("Semantic Component 1", fontsize=9.5, color="#334155")
        ax.set_ylabel("Semantic Component 2", fontsize=9.5, color="#334155")
        ax.grid(True, linestyle="--", alpha=0.4, color="#cbd5e1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="upper right", fontsize=7.8, frameon=True,
            facecolor="#ffffff", edgecolor="#e2e8f0",
        )

        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf.getvalue()
