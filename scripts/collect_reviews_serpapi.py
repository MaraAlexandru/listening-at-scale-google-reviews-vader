#!/usr/bin/env python3
"""
Optional data-collection helper for Google Maps reviews via SerpApi.

The published analysis can be reproduced from data/input without running this
script. This helper is included only to document how a comparable dataset can
be collected. It never stores an API key in the source code.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

from serpapi import GoogleSearch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--place-id", required=True, help="Google Maps place_id.")
    parser.add_argument("--output-prefix", default="data/input/google_reviews_translated")
    parser.add_argument("--hl", default="en", help="Google interface language.")
    parser.add_argument("--sort-by", default="newestFirst")
    parser.add_argument("--max-translated", type=int, default=200)
    parser.add_argument("--sleep", type=float, default=0.35)
    return parser.parse_args()


def flatten_review(review: dict[str, Any], row_id: int) -> dict[str, Any]:
    extracted = review.get("extracted_snippet") or {}
    return {
        "row_id": f"R{row_id:03d}",
        "rating": review.get("rating"),
        "date": review.get("date"),
        "iso_date": review.get("iso_date"),
        "likes": review.get("likes"),
        "text_en": extracted.get("translated"),
        "original_language_text_present": bool(extracted.get("original")),
    }


def fetch_translated_reviews(args: argparse.Namespace, api_key: str) -> dict[str, Any]:
    params = {
        "engine": "google_maps_reviews",
        "api_key": api_key,
        "place_id": args.place_id,
        "sort_by": args.sort_by,
        "hl": args.hl,
    }
    search = GoogleSearch(params)
    place_info = None
    reviews: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    while len(reviews) < args.max_translated:
        result = search.get_dict()
        if "error" in result:
            raise RuntimeError(f"SerpApi error: {result['error']}")

        if place_info is None:
            place_info = result.get("place_info")

        for review in result.get("reviews", []) or []:
            review_id = review.get("review_id")
            if review_id and review_id in seen_ids:
                continue

            translated = (review.get("extracted_snippet") or {}).get("translated")
            if isinstance(translated, str) and translated.strip():
                reviews.append(review)
                if review_id:
                    seen_ids.add(review_id)
                if len(reviews) >= args.max_translated:
                    break

        pagination = result.get("serpapi_pagination") or {}
        next_token = result.get("next_page_token") or pagination.get("next_page_token")
        if len(reviews) >= args.max_translated or not next_token:
            break

        search.params_dict.update({"next_page_token": next_token, "num": 20})
        time.sleep(args.sleep)

    return {"place_info": place_info, "reviews": reviews[: args.max_translated]}


def write_outputs(payload: dict[str, Any], output_prefix: str) -> None:
    output = Path(output_prefix)
    output.parent.mkdir(parents=True, exist_ok=True)

    raw_json = output.with_suffix(".raw.json")
    anonymized_csv = output.with_suffix(".anonymized.csv")

    raw_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = [flatten_review(review, i + 1) for i, review in enumerate(payload.get("reviews") or [])]
    fieldnames = list(rows[0].keys()) if rows else list(flatten_review({}, 1).keys())
    with anonymized_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {raw_json}")
    print(f"Wrote {anonymized_csv}")


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("SERPAPI_API_KEY")
    if not api_key:
        raise SystemExit("Set SERPAPI_API_KEY before running this script.")

    payload = fetch_translated_reviews(args, api_key)
    write_outputs(payload, args.output_prefix)


if __name__ == "__main__":
    main()
