# Listening at Scale, Reproducibility Package

This repository contains the anonymized input data, processing scripts, derived sentiment outputs, and figures used for the study "Listening at Scale: A Replicable, Low-Cost Pipeline for Collecting and Analyzing Google Business Reviews with SerpApi and VADER."

## Contents

- `data/input/klasswagen_reviews_translated_anonymized.csv`: anonymized translated Google review input used in the analysis.
- `data/processed/sentiment_by_review.csv`: per-review VADER scores and labels generated from the input file.
- `data/processed/sentiment_summary.json`: aggregate sentiment metrics.
- `data/processed/validation_summary.json`: rating-derived validation and TF-IDF logistic-regression benchmark results.
- `data/processed/vader_rating_confusion_matrix.csv`: VADER confusion matrix against rating-derived weak labels.
- `data/processed/benchmark_predictions.csv`: row-level VADER and TF-IDF logistic-regression benchmark predictions.
- `data/processed/monthly_sentiment_summary.csv`: retrospective monthly sentiment summary based on review timestamps.
- `figures/wordcloud_translated.png`: exploratory word cloud.
- `figures/sentiment_distribution.png`: sentiment-label distribution.
- `figures/rating_vs_vader.png`: star-rating and VADER-score scatter plot.
- `figures/vader_rating_confusion_matrix.png`: validation confusion matrix.
- `figures/monthly_sentiment_trend.png`: retrospective monthly sentiment trend.
- `scripts/analyze_reviews.py`: reproduces processed outputs and figures from the anonymized input file.
- `scripts/collect_reviews_serpapi.py`: optional collection helper for users who have a SerpApi key and want to collect a comparable dataset.

## Reproducing the Analysis

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the analysis:

```bash
python scripts/analyze_reviews.py
```

The script reads `data/input/klasswagen_reviews_translated_anonymized.csv` and regenerates:

- `data/processed/sentiment_by_review.csv`
- `data/processed/sentiment_summary.json`
- `data/processed/validation_summary.json`
- `data/processed/vader_rating_confusion_matrix.csv`
- `data/processed/benchmark_predictions.csv`
- `data/processed/monthly_sentiment_summary.csv`
- `figures/wordcloud_translated.png`
- `figures/sentiment_distribution.png`
- `figures/rating_vs_vader.png`
- `figures/vader_rating_confusion_matrix.png`
- `figures/monthly_sentiment_trend.png`

## Validation and Benchmark

The validation uses star ratings as weak labels:

- 4 or 5 stars: positive
- 3 stars: neutral
- 1 or 2 stars: negative

This is a triangulation check, not a substitute for independent human annotation. Against these rating-derived labels, VADER reaches 95.0% accuracy and a weighted F1 score of 0.969. A TF-IDF logistic-regression benchmark evaluated with stratified 5-fold cross-validation reaches 96.0% accuracy and a weighted F1 score of 0.960.

## Optional Collection

The collection script is included for transparency, but the published analysis does not require a SerpApi account because the anonymized input file is already provided.

Set the API key as an environment variable before running:

```bash
set SERPAPI_API_KEY=your_key_here
python scripts/collect_reviews_serpapi.py --place-id ChIJQbiBR6JCTEcRllC2V-CB2uI
```

Do not commit API keys or raw API responses containing personal profile fields.

## Data Handling

The shareable input file removes direct Google profile identifiers, contributor IDs, profile links, review links, thumbnails, and raw API metadata. Review rows are identified only through internal IDs such as `R001`. The text field is retained because it is necessary to reproduce the sentiment analysis.
