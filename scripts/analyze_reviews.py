#!/usr/bin/env python3
"""
Reproduce the sentiment outputs and figures from the anonymized review input.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import STOPWORDS, WordCloud


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/input/klasswagen_reviews_translated_anonymized.csv")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--figures-dir", default="figures")
    return parser.parse_args()


def vader_label(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def star_label(rating: float) -> str:
    if rating >= 4:
        return "positive"
    if rating <= 2:
        return "negative"
    return "neutral"


def build_wordcloud(texts: list[str], output_path: Path) -> None:
    extra_stopwords = {
        "klasswagen",
        "klass",
        "wagen",
        "kw",
        "sbz",
        "romania",
        "sibiu",
        "bucharest",
        "cluj",
        "napoca",
        "airport",
        "company",
        "team",
        "services",
        "service",
        "car",
        "cars",
        "rental",
        "rent",
        "vehicle",
        "vehicles",
        "hello",
        "hi",
        "dear",
        "thanks",
        "thank",
        "please",
    }
    stopwords = STOPWORDS.union(extra_stopwords)
    url_re = re.compile(r"https?://\S+")
    code_re = re.compile(r"\b(?:sbz)[\w-]*\b", flags=re.IGNORECASE)

    cleaned = []
    for text in texts:
        value = url_re.sub(" ", str(text))
        value = code_re.sub(" ", value)
        value = re.sub(r"\s+", " ", value).strip()
        if value:
            cleaned.append(value)

    cloud = WordCloud(
        width=1800,
        height=1000,
        background_color="white",
        stopwords=stopwords,
        collocations=True,
        max_words=400,
    ).generate("\n".join(cleaned))

    plt.figure(figsize=(18, 10))
    plt.imshow(cloud, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(output_path, dpi=180)
    plt.close()


def build_sentiment_distribution(df: pd.DataFrame, output_path: Path) -> None:
    order = ["positive", "neutral", "negative"]
    counts = df["sentiment_label"].value_counts().reindex(order, fill_value=0)
    colors = ["#2E7D32", "#757575", "#C62828"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(counts.index.str.title(), counts.values, color=colors)
    ax.set_ylabel("Number of reviews")
    ax.set_title("VADER sentiment distribution")
    ax.spines[["top", "right"]].set_visible(False)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 2, f"{int(height)}", ha="center")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def build_rating_scatter(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(df["rating"], df["vader_compound"], alpha=0.65, color="#1F77B4", edgecolor="white")
    ax.set_xlabel("Google star rating")
    ax.set_ylabel("VADER compound score")
    ax.set_title("Star rating and VADER sentiment")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(-1.05, 1.05)
    ax.axhline(0.05, color="#2E7D32", linestyle=":", linewidth=1)
    ax.axhline(-0.05, color="#C62828", linestyle=":", linewidth=1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def build_monthly_trend(output: pd.DataFrame, processed_dir: Path, output_path: Path) -> None:
    dated = output.copy()
    dated["iso_date"] = pd.to_datetime(dated["iso_date"], errors="coerce", utc=True)
    dated = dated.dropna(subset=["iso_date"])
    dated["month"] = dated["iso_date"].dt.tz_convert(None).dt.to_period("M").astype(str)
    monthly = (
        dated.groupby("month")
        .agg(
            n_reviews=("row_id", "count"),
            mean_compound=("vader_compound", "mean"),
            negative_share=("sentiment_label", lambda values: float((values == "negative").mean())),
        )
        .reset_index()
    )
    monthly.to_csv(processed_dir / "monthly_sentiment_summary.csv", index=False, encoding="utf-8")

    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    ax1.plot(monthly["month"], monthly["mean_compound"], marker="o", color="#1F77B4", label="Mean compound")
    ax1.set_ylabel("Mean VADER compound", color="#1F77B4")
    ax1.tick_params(axis="y", labelcolor="#1F77B4")
    ax1.set_ylim(-1.0, 1.0)
    ax1.axhline(0, color="#9E9E9E", linewidth=1)

    ax2 = ax1.twinx()
    ax2.bar(monthly["month"], monthly["n_reviews"], alpha=0.22, color="#757575", label="Review count")
    ax2.set_ylabel("Review count", color="#616161")
    ax2.tick_params(axis="y", labelcolor="#616161")
    ax2.set_ylim(0, max(10, int(monthly["n_reviews"].max()) + 2))

    ax1.set_title("Retrospective monthly sentiment view")
    ax1.set_xlabel("Review month")
    step = max(1, len(monthly) // 9)
    ax1.set_xticks(range(0, len(monthly), step), labels=monthly["month"].iloc[::step], rotation=45)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def build_confusion_matrix_figure(matrix: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    image = ax.imshow(matrix.values, cmap="Blues")
    ax.set_xticks(range(len(matrix.columns)), labels=[c.title() for c in matrix.columns])
    ax.set_yticks(range(len(matrix.index)), labels=[i.title() for i in matrix.index])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Rating-derived label")
    ax.set_title("VADER validation against rating-derived labels")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, int(matrix.iloc[i, j]), ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def add_validation_outputs(output: pd.DataFrame, processed_dir: Path, figures_dir: Path) -> dict:
    labels = ["positive", "neutral", "negative"]
    output["rating_derived_label"] = output["rating"].map(star_label)

    matrix = pd.DataFrame(
        confusion_matrix(output["rating_derived_label"], output["sentiment_label"], labels=labels),
        index=labels,
        columns=labels,
    )
    matrix.to_csv(processed_dir / "vader_rating_confusion_matrix.csv")
    build_confusion_matrix_figure(matrix, figures_dir / "vader_rating_confusion_matrix.png")

    validation = {
        "validation_type": "rating-derived labels",
        "rating_label_rule": {
            "positive": "rating >= 4",
            "neutral": "rating == 3",
            "negative": "rating <= 2",
        },
        "warning": "Rating-derived labels are weak labels. They are useful for triangulation but are not a substitute for manual sentiment annotation.",
        "vader_accuracy": float(accuracy_score(output["rating_derived_label"], output["sentiment_label"])),
        "vader_macro_f1": float(f1_score(output["rating_derived_label"], output["sentiment_label"], labels=labels, average="macro", zero_division=0)),
        "vader_weighted_f1": float(f1_score(output["rating_derived_label"], output["sentiment_label"], labels=labels, average="weighted", zero_division=0)),
        "vader_classification_report": classification_report(
            output["rating_derived_label"],
            output["sentiment_label"],
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
    }

    class_counts = output["rating_derived_label"].value_counts()
    min_class_count = int(class_counts.min())
    if min_class_count >= 2:
        n_splits = min(5, min_class_count)
        pipeline = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        )
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        predictions = cross_val_predict(pipeline, output["text_en"], output["rating_derived_label"], cv=cv)
        validation["tfidf_logistic_regression"] = {
            "cross_validation_folds": int(n_splits),
            "accuracy": float(accuracy_score(output["rating_derived_label"], predictions)),
            "macro_f1": float(f1_score(output["rating_derived_label"], predictions, labels=labels, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(output["rating_derived_label"], predictions, labels=labels, average="weighted", zero_division=0)),
            "classification_report": classification_report(
                output["rating_derived_label"],
                predictions,
                labels=labels,
                output_dict=True,
                zero_division=0,
            ),
        }
        benchmark = output[["row_id", "rating_derived_label", "sentiment_label"]].copy()
        benchmark["tfidf_logistic_regression_label"] = predictions
        benchmark.to_csv(processed_dir / "benchmark_predictions.csv", index=False, encoding="utf-8")
    else:
        validation["tfidf_logistic_regression"] = {
            "warning": "Not enough observations in every class for stratified cross-validation."
        }

    (processed_dir / "validation_summary.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    return validation


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    processed_dir = Path(args.processed_dir)
    figures_dir = Path(args.figures_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    required = {"row_id", "rating", "iso_date", "text_en"}
    missing = required.difference(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {', '.join(sorted(missing))}")

    analyzer = SentimentIntensityAnalyzer()
    scores = df["text_en"].fillna("").map(analyzer.polarity_scores)
    score_df = pd.DataFrame(scores.tolist())

    output = pd.concat([df[["row_id", "iso_date", "rating", "text_en"]], score_df], axis=1)
    output = output.rename(
        columns={"neg": "vader_neg", "neu": "vader_neu", "pos": "vader_pos", "compound": "vader_compound"}
    )
    output["sentiment_label"] = output["vader_compound"].map(vader_label)
    validation = add_validation_outputs(output, processed_dir, figures_dir)
    output.to_csv(processed_dir / "sentiment_by_review.csv", index=False, encoding="utf-8")

    counts = output["sentiment_label"].value_counts().to_dict()
    summary = {
        "n_reviews": int(output.shape[0]),
        "vader_compound_mean": float(output["vader_compound"].mean()),
        "vader_compound_median": float(output["vader_compound"].median()),
        "counts": {
            "positive": int(counts.get("positive", 0)),
            "neutral": int(counts.get("neutral", 0)),
            "negative": int(counts.get("negative", 0)),
        },
        "rating_vs_compound_correlation": float(output["rating"].corr(output["vader_compound"])),
    }
    (processed_dir / "sentiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    build_wordcloud(output["text_en"].tolist(), figures_dir / "wordcloud_translated.png")
    build_sentiment_distribution(output, figures_dir / "sentiment_distribution.png")
    build_rating_scatter(output, figures_dir / "rating_vs_vader.png")
    build_monthly_trend(output, processed_dir, figures_dir / "monthly_sentiment_trend.png")

    print("Reproduction complete.")
    print(f"VADER rating-derived accuracy: {validation['vader_accuracy']:.3f}")


if __name__ == "__main__":
    main()
