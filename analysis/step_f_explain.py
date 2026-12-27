"""Step F: explain predictions and search price/free-to-play counterfactuals.

Loads the Step E model, scores held-out test pairs, and writes:
- analysis/outputs/step_f_examples.json
- analysis/outputs/step_f_summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explain import (
    counterfactuals_for_pair,
    describe_pair,
    format_pair_report,
    load_bundle,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "analysis" / "outputs"


def load_test() -> pd.DataFrame:
    test = pd.read_csv(PROCESSED / "test.csv", dtype={"user_id": str, "item_id": str})
    return test


def score_test(bundle: dict, test: pd.DataFrame) -> pd.DataFrame:
    scored = test.copy()
    probabilities = bundle["pipeline"].predict_proba(test[bundle["feature_columns"]])[:, 1]
    scored["probability_interested"] = probabilities
    scored["predicted_interested"] = probabilities >= float(bundle["threshold"])
    return scored


def pick_examples(bundle: dict, scored: pd.DataFrame) -> list[pd.Series]:
    chosen: list[pd.Series] = []

    def take(mask) -> pd.Series | None:
        subset = scored.loc[mask]
        if subset.empty:
            return None
        row = subset.iloc[0]
        chosen.append(row)
        return row

    take(scored["predicted_interested"])

    negative_paid = scored.loc[
        (~scored["predicted_interested"]) & (scored["is_free"] == 0)
    ]
    discount_row = None
    free_only_row = None
    no_flip_row = None
    for _, row in negative_paid.iterrows():
        counters = counterfactuals_for_pair(bundle, row)
        changes = {item["change"] for item in counters["suggestions"]}
        if discount_row is None and "lower_price" in changes:
            discount_row = row
        elif (
            free_only_row is None
            and "lower_price" not in changes
            and "make_free_to_play" in changes
        ):
            free_only_row = row
        elif no_flip_row is None and not changes:
            no_flip_row = row
        if discount_row is not None and free_only_row is not None and no_flip_row is not None:
            break

    if discount_row is not None:
        chosen.append(discount_row)
    if free_only_row is not None:
        chosen.append(free_only_row)
    take((~scored["predicted_interested"]) & (scored["is_free"] == 1))
    if no_flip_row is not None:
        chosen.append(no_flip_row)
    return chosen


def coverage_summary(bundle: dict, scored: pd.DataFrame) -> dict:
    predicted_negative = 0
    already_free = 0
    flipped_by_discount = 0
    flipped_only_by_free = 0
    not_flipped = 0
    negatives = scored.loc[~scored["predicted_interested"]]
    for _, row in negatives.iterrows():
        predicted_negative += 1
        counters = counterfactuals_for_pair(bundle, row)
        changes = {item["change"] for item in counters["suggestions"]}
        if int(row["is_free"]) == 1:
            already_free += 1
            not_flipped += 1
        elif "lower_price" in changes:
            flipped_by_discount += 1
        elif "make_free_to_play" in changes:
            flipped_only_by_free += 1
        else:
            not_flipped += 1
    return {
        "n_test": int(len(scored)),
        "predicted_not_interested": predicted_negative,
        "already_free_cannot_change": already_free,
        "flipped_by_price_discount": flipped_by_discount,
        "flipped_only_by_free_to_play": flipped_only_by_free,
        "not_flipped_by_allowed_changes": not_flipped,
    }


def compact_example(result: dict) -> dict:
    explanation = result["explanation"]
    return {
        "user_id": result["user_id"],
        "item_id": result["item_id"],
        "app_name": result["app_name"],
        "price": result["price"],
        "is_free": result["is_free"],
        "actual_interested": result["actual_interested"],
        "prediction_label": explanation["prediction_label"],
        "probability_interested": explanation["probability_interested"],
        "raised_interest": [
            {"sentence": item["sentence"], "contribution": item["contribution"]}
            for item in explanation["raised_interest"]
        ],
        "lowered_interest": [
            {"sentence": item["sentence"], "contribution": item["contribution"]}
            for item in explanation["lowered_interest"]
        ],
        "counterfactuals": result["counterfactuals"],
    }


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    bundle = load_bundle()
    test = load_test()
    scored = score_test(bundle, test)
    examples = [describe_pair(bundle, row) for row in pick_examples(bundle, scored)]
    summary = coverage_summary(bundle, scored)
    summary["n_examples"] = len(examples)
    summary["threshold"] = float(bundle["threshold"])
    summary["mutable_fields"] = ["price", "is_free"]

    with (OUTPUTS / "step_f_examples.json").open("w", encoding="utf-8") as handle:
        json.dump([compact_example(item) for item in examples], handle, indent=2)
    with (OUTPUTS / "step_f_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    for result in examples:
        print(format_pair_report(result))
        print("-" * 72)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {OUTPUTS / 'step_f_examples.json'}")
    print(f"Wrote {OUTPUTS / 'step_f_summary.json'}")


if __name__ == "__main__":
    main()
