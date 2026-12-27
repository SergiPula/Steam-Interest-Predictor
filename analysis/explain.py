"""Local explanations and price/free-to-play counterfactuals.

The saved logistic regression scores one user-game pair. Explanations
rank each feature's contribution to that score. Counterfactuals may
change only price and the free-to-play flag.
"""

from __future__ import annotations

import math
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "logreg_pipeline.joblib"

FEATURE_LABELS = {
    "price": "game price",
    "is_free": "game is free-to-play",
    "early_access": "game is Early Access",
    "release_year": "game release year",
    "release_year_missing": "release year was missing",
    "n_genres": "number of game genres",
    "history_size": "games in history",
    "history_missing": "no remaining library history",
    "history_median_playtime": "median playtime in history",
    "history_share_free": "share of free games in history",
    "history_median_price": "median price of games in history",
    "genre_overlap": "overlap between game genres and favorite genres",
}

TOP_REASONS = 5
MIN_ABS_CONTRIBUTION = 0.05


def load_bundle(path: Path = MODEL_PATH) -> dict:
    return joblib.load(path)


def readable_feature(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("game_genre_"):
        return "game genre: " + name.removeprefix("game_genre_").replace("_", " ")
    if name.startswith("game_spec_"):
        return "game spec: " + name.removeprefix("game_spec_").replace("_", " ")
    if name.startswith("game_tag_"):
        return "game tag: " + name.removeprefix("game_tag_").replace("_", " ")
    if name.startswith("user_fav_genre_"):
        return "favorite genre: " + name.removeprefix("user_fav_genre_").replace("_", " ")
    return name.replace("_", " ")


def _as_frame(row: pd.Series, feature_columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{name: row[name] for name in feature_columns}])


def format_probability(probability: float) -> str:
    """Show two decimal places so 89.96% is not displayed as 90.0%."""
    return f"{float(probability):.2%}"


def score_pair(bundle: dict, row: pd.Series) -> dict:
    features = bundle["feature_columns"]
    probability = float(bundle["pipeline"].predict_proba(_as_frame(row, features))[0, 1])
    threshold = float(bundle["threshold"])
    interested = probability >= threshold
    return {
        "probability_interested": round(probability, 4),
        "probability_interested_raw": probability,
        "threshold": threshold,
        "predicted_interested": bool(interested),
        "prediction_label": "interested" if interested else "not interested",
    }


def _describe_value(feature: str, value: float) -> str:
    if feature == "price":
        return f"The game costs ${value:.2f}"
    if feature == "is_free":
        return "The game is free-to-play" if value >= 0.5 else "The game is paid"
    if feature == "early_access":
        return "The game is in Early Access" if value >= 0.5 else "The game is not in Early Access"
    if feature == "release_year":
        return f"The game was released in {int(value)}"
    if feature == "release_year_missing":
        return (
            "The release year was missing"
            if value >= 0.5
            else "The release year is known"
        )
    if feature == "n_genres":
        return f"The game lists {int(value)} genres"
    if feature == "history_size":
        return f"This user has {int(value)} other games in the library"
    if feature == "history_missing":
        return (
            "This user has no remaining library history"
            if value >= 0.5
            else "This user has library history"
        )
    if feature == "history_median_playtime":
        return f"The user's median playtime on other games is {value:.0f} minutes"
    if feature == "history_share_free":
        return f"{value:.0%} of the user's priced history games are free-to-play"
    if feature == "history_median_price":
        return f"The median price of the user's other games is ${value:.2f}"
    if feature == "genre_overlap":
        return f"The game shares {int(value)} genres with the user's favorites"
    if feature.startswith("game_genre_"):
        genre = feature.removeprefix("game_genre_").replace("_", " ")
        return (
            f"The game has the {genre} genre"
            if value >= 0.5
            else f"The game does not have the {genre} genre"
        )
    if feature.startswith("game_spec_"):
        spec = feature.removeprefix("game_spec_").replace("_", " ")
        return f"The game supports {spec}" if value >= 0.5 else f"The game does not support {spec}"
    if feature.startswith("game_tag_"):
        tag = feature.removeprefix("game_tag_").replace("_", " ")
        return f"The game has the {tag} tag" if value >= 0.5 else f"The game does not have the {tag} tag"
    if feature.startswith("user_fav_genre_"):
        genre = feature.removeprefix("user_fav_genre_").replace("_", " ")
        if value >= 0.5:
            return f"{genre.capitalize()} is one of this user's favorite genres"
        return f"{genre.capitalize()} is not one of this user's favorite genres"
    return f"{readable_feature(feature)} is {value}"


HISTORY_DETAIL_FEATURES = {
    "history_size",
    "history_median_playtime",
    "history_share_free",
    "history_median_price",
    "genre_overlap",
}


def _keep_for_plain_explanation(feature: str, value: float, history_missing: bool) -> bool:
    if history_missing and (
        feature in HISTORY_DETAIL_FEATURES or feature.startswith("user_fav_genre_")
    ):
        return False
    if feature == "is_free":
        return True
    if feature in {"early_access", "history_missing", "release_year_missing"}:
        return value >= 0.5
    if feature.startswith(("game_genre_", "game_spec_", "game_tag_", "user_fav_genre_")):
        return value >= 0.5
    return True


def local_contributions(bundle: dict, row: pd.Series) -> list[dict]:
    pipeline = bundle["pipeline"]
    features = bundle["feature_columns"]
    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["clf"]
    scaled = scaler.transform(_as_frame(row, features))[0]
    history_missing = bool(float(row["history_missing"]) >= 0.5)
    items = []
    for index, name in enumerate(features):
        contribution = float(classifier.coef_[0][index] * scaled[index])
        value = float(row[name])
        direction = "raised" if contribution > 0 else "lowered"
        items.append(
            {
                "feature": name,
                "label": readable_feature(name),
                "value": value,
                "contribution": round(contribution, 4),
                "direction": direction,
                "show_in_plain_explanation": _keep_for_plain_explanation(
                    name, value, history_missing
                ),
                "sentence": (
                    f"{_describe_value(name, value)}, which {direction} "
                    "the chance of interest."
                ),
            }
        )
    items.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return items


def explain_pair(bundle: dict, row: pd.Series, top_n: int = TOP_REASONS) -> dict:
    contributions = local_contributions(bundle, row)
    strong = [
        item
        for item in contributions
        if item["show_in_plain_explanation"]
        and abs(item["contribution"]) >= MIN_ABS_CONTRIBUTION
    ]
    raised = [item for item in strong if item["contribution"] > 0][:top_n]
    lowered = [item for item in strong if item["contribution"] < 0][:top_n]
    score = score_pair(bundle, row)
    shown = format_probability(score["probability_interested_raw"])
    if score["predicted_interested"]:
        summary = f"The model predicts interested, with probability {shown}."
    else:
        summary = (
            f"The model predicts not interested, with probability of interest {shown}."
        )
    return {
        **score,
        "summary": summary,
        "raised_interest": raised,
        "lowered_interest": lowered,
        "all_contributions": contributions,
    }


def _price_coefficient_per_dollar(bundle: dict) -> float:
    pipeline = bundle["pipeline"]
    features = bundle["feature_columns"]
    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["clf"]
    index = features.index("price")
    return float(classifier.coef_[0][index] / scaler.scale_[index])


def _score_with_offer(bundle: dict, row: pd.Series, price: float, is_free: int) -> float:
    trial = row.copy()
    trial["price"] = float(price)
    trial["is_free"] = int(is_free)
    return float(
        bundle["pipeline"].predict_proba(_as_frame(trial, bundle["feature_columns"]))[0, 1]
    )


def _smallest_discount_price(bundle: dict, row: pd.Series) -> float | None:
    current_price = float(row["price"])
    if int(row["is_free"]) == 1 or current_price <= 0:
        return None

    features = bundle["feature_columns"]
    pipeline = bundle["pipeline"]
    logit = float(pipeline.decision_function(_as_frame(row, features))[0])
    threshold = float(bundle["threshold"])
    target_logit = math.log(threshold / (1.0 - threshold))
    coef_per_dollar = _price_coefficient_per_dollar(bundle)
    if coef_per_dollar >= 0:
        return None

    needed = target_logit - logit
    max_flip_price = current_price + needed / coef_per_dollar
    if max_flip_price >= current_price:
        candidate = round(current_price - 0.01, 2)
    else:
        candidate = math.floor(max_flip_price * 100.0) / 100.0

    # Check the analytic price, then a couple of cents below it in case
    # rounding left the probability just under the cutoff.
    for _ in range(5):
        if candidate <= 0 or candidate >= current_price:
            return None
        probability = _score_with_offer(bundle, row, candidate, 0)
        if probability >= threshold:
            return round(candidate, 2)
        candidate = round(candidate - 0.01, 2)
    return None


def counterfactuals_for_pair(bundle: dict, row: pd.Series) -> dict:
    score = score_pair(bundle, row)
    current_price = float(row["price"])
    current_free = int(row["is_free"])
    result = {
        "needed": not score["predicted_interested"],
        "current_price": current_price,
        "current_is_free": current_free,
        "suggestions": [],
        "note": "",
    }
    if score["predicted_interested"]:
        result["note"] = "No counterfactual is needed because the prediction is interested."
        return result

    if current_free == 1 or current_price <= 0:
        result["note"] = (
            "This game is already free-to-play. The allowed changes are price "
            "and free-to-play, so there is no further store change to try."
        )
        return result

    discount_price = _smallest_discount_price(bundle, row)
    if discount_price is not None:
        new_probability = _score_with_offer(bundle, row, discount_price, 0)
        result["suggestions"].append(
            {
                "change": "lower_price",
                "new_price": discount_price,
                "new_is_free": 0,
                "new_probability_interested": round(new_probability, 4),
                "new_prediction": "interested",
                "sentence": (
                    f"Lower the price from ${current_price:.2f} to ${discount_price:.2f}. "
                    "That is the smallest price drop that changes the prediction. "
                    f"The probability of interest would rise to {format_probability(new_probability)}."
                ),
            }
        )

    free_probability = _score_with_offer(bundle, row, 0.0, 1)
    if free_probability >= float(bundle["threshold"]):
        result["suggestions"].append(
            {
                "change": "make_free_to_play",
                "new_price": 0.0,
                "new_is_free": 1,
                "new_probability_interested": round(free_probability, 4),
                "new_prediction": "interested",
                "sentence": (
                    "Make the game free-to-play. "
                    f"The probability of interest would rise to {format_probability(free_probability)}."
                ),
            }
        )

    if result["suggestions"]:
        result["note"] = (
            "These suggestions change only price or free-to-play. "
            "Genre, tags, and release year stay fixed."
        )
        return result

    best_probability = free_probability
    result["note"] = (
        "No allowed change flips this prediction to interested. "
        f"Making the game free-to-play would raise the probability only to "
        f"{format_probability(best_probability)}, still below the {float(bundle['threshold']):.0%} cutoff."
    )
    result["best_failed_change"] = {
        "change": "make_free_to_play",
        "new_price": 0.0,
        "new_is_free": 1,
        "new_probability_interested": round(best_probability, 4),
        "new_prediction": "not interested",
    }
    return result


def describe_pair(bundle: dict, row: pd.Series) -> dict:
    explanation = explain_pair(bundle, row)
    counters = counterfactuals_for_pair(bundle, row)
    return {
        "user_id": None if "user_id" not in row else str(row["user_id"]),
        "item_id": None if "item_id" not in row else str(row["item_id"]),
        "app_name": None if "app_name" not in row else str(row["app_name"]),
        "price": float(row["price"]),
        "is_free": int(row["is_free"]),
        "actual_interested": None
        if "interested" not in row
        else int(row["interested"]),
        "explanation": explanation,
        "counterfactuals": counters,
    }


def format_pair_report(result: dict) -> str:
    explanation = result["explanation"]
    counters = result["counterfactuals"]
    lines = [
        f"Game: {result['app_name']}",
        f"User: {result['user_id']}",
        f"Price: ${result['price']:.2f} | free-to-play: {result['is_free']}",
        f"Prediction: {explanation['prediction_label']}",
        f"Probability of interest: {format_probability(explanation['probability_interested_raw'])}",
        f"Cutoff: {explanation['threshold']:.0%}",
        "",
        "What raised the chance of interest:",
    ]
    if explanation["raised_interest"]:
        lines.extend(f"- {item['sentence']}" for item in explanation["raised_interest"])
    else:
        lines.append("- No strong raising factors.")
    lines.append("")
    lines.append("What lowered the chance of interest:")
    if explanation["lowered_interest"]:
        lines.extend(f"- {item['sentence']}" for item in explanation["lowered_interest"])
    else:
        lines.append("- No strong lowering factors.")
    lines.append("")
    lines.append("Counterfactuals:")
    if counters["suggestions"]:
        lines.extend(f"- {item['sentence']}" for item in counters["suggestions"])
    lines.append(f"- {counters['note']}")
    return "\n".join(lines)
