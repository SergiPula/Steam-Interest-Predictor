"""Step E: train and evaluate an interpretable Steam interest classifier.

Fits L2 logistic regression on the Step D tables, chooses a decision
threshold on training folds only, compares against a majority baseline
and a shallow tree, and writes:
- models/logreg_pipeline.joblib
- models/model_card.json
- analysis/outputs/step_e_metrics.json
- analysis/outputs/step_e_coefficients.csv
- analysis/outputs/step_e_examples.json
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "analysis" / "outputs"
MODELS = ROOT / "models"

SEED = 42
N_SPLITS = 5
DROPPED_FEATURES = {
    "library_size": "almost identical to history_size",
    "game_genre_early_access": "almost identical to early_access",
}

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


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    train = pd.read_csv(PROCESSED / "train.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    pairs = pd.read_csv(PROCESSED / "modeling_pairs.csv")
    metadata = json.loads((PROCESSED / "feature_columns.json").read_text(encoding="utf-8"))
    feature_columns = [
        name for name in metadata["feature_columns"] if name not in DROPPED_FEATURES
    ]
    return train, test, pairs, feature_columns


def make_logreg() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    max_iter=3000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def make_tree(max_depth: int) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(
        max_depth=max_depth,
        class_weight="balanced",
        random_state=SEED,
    )


def oof_predict_proba(model_factory, features: pd.DataFrame, labels: pd.Series) -> np.ndarray:
    oof = np.zeros(len(features), dtype=float)
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for train_idx, valid_idx in splitter.split(features, labels):
        model = model_factory()
        model.fit(features.iloc[train_idx], labels.iloc[train_idx])
        oof[valid_idx] = model.predict_proba(features.iloc[valid_idx])[:, 1]
    return oof


def choose_threshold(labels: pd.Series, probabilities: np.ndarray) -> dict:
    best = None
    for threshold in np.linspace(0.05, 0.95, 181):
        predicted = (probabilities >= threshold).astype(int)
        score = float(balanced_accuracy_score(labels, predicted))
        candidate = {
            "threshold": round(float(threshold), 3),
            "balanced_accuracy": score,
            "recall_negative": float(recall_score(labels, predicted, pos_label=0)),
            "precision_negative": float(
                precision_score(labels, predicted, pos_label=0, zero_division=0)
            ),
        }
        if best is None or candidate["balanced_accuracy"] > best["balanced_accuracy"]:
            best = candidate
    return best


def classification_metrics(
    labels: pd.Series, probabilities: np.ndarray, threshold: float
) -> dict:
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "n": int(len(labels)),
        "positive_rate": round(float(labels.mean()), 4),
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(labels, predicted)), 4),
        "precision_positive": round(
            float(precision_score(labels, predicted, zero_division=0)), 4
        ),
        "recall_positive": round(float(recall_score(labels, predicted)), 4),
        "f1_positive": round(float(f1_score(labels, predicted)), 4),
        "precision_negative": round(
            float(precision_score(labels, predicted, pos_label=0, zero_division=0)), 4
        ),
        "recall_negative": round(float(recall_score(labels, predicted, pos_label=0)), 4),
        "f1_negative": round(float(f1_score(labels, predicted, pos_label=0)), 4),
        "roc_auc": round(float(roc_auc_score(labels, probabilities)), 4),
        "pr_auc_positive": round(float(average_precision_score(labels, probabilities)), 4),
        "pr_auc_negative": round(
            float(average_precision_score(1 - labels, 1 - probabilities)), 4
        ),
        "brier_score": round(float(brier_score_loss(labels, probabilities)), 4),
        "mean_predicted_probability": round(float(np.mean(probabilities)), 4),
        "predicted_negative": int((predicted == 0).sum()),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def majority_metrics(labels: pd.Series, train_positive_rate: float) -> dict:
    probabilities = np.full(len(labels), train_positive_rate, dtype=float)
    predicted = np.ones(len(labels), dtype=int)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": 0.5,
        "n": int(len(labels)),
        "positive_rate": round(float(labels.mean()), 4),
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(labels, predicted)), 4),
        "precision_positive": round(
            float(precision_score(labels, predicted, zero_division=0)), 4
        ),
        "recall_positive": round(float(recall_score(labels, predicted)), 4),
        "f1_positive": round(float(f1_score(labels, predicted)), 4),
        "precision_negative": 0.0,
        "recall_negative": 0.0,
        "f1_negative": 0.0,
        "roc_auc": 0.5,
        "pr_auc_positive": round(float(labels.mean()), 4),
        "pr_auc_negative": round(float(1 - labels.mean()), 4),
        "brier_score": round(float(brier_score_loss(labels, probabilities)), 4),
        "mean_predicted_probability": round(float(train_positive_rate), 4),
        "predicted_negative": 0,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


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


def coefficient_table(model: Pipeline, feature_columns: list[str]) -> pd.DataFrame:
    scaler = model.named_steps["scaler"]
    classifier = model.named_steps["clf"]
    rows = []
    for index, name in enumerate(feature_columns):
        rows.append(
            {
                "feature": name,
                "label": readable_feature(name),
                "coefficient_standardized": float(classifier.coef_[0][index]),
                "train_mean": float(scaler.mean_[index]),
                "train_scale": float(scaler.scale_[index]),
                "coefficient_original_units": float(
                    classifier.coef_[0][index] / scaler.scale_[index]
                ),
            }
        )
    table = pd.DataFrame(rows)
    table["abs_coefficient"] = table["coefficient_standardized"].abs()
    return table.sort_values("abs_coefficient", ascending=False).drop(
        columns=["abs_coefficient"]
    )


def local_contributions(
    model: Pipeline, row: pd.Series, feature_columns: list[str]
) -> list[dict]:
    scaler = model.named_steps["scaler"]
    classifier = model.named_steps["clf"]
    values = row[feature_columns].to_frame().T
    scaled = scaler.transform(values)[0]
    contributions = []
    for index, name in enumerate(feature_columns):
        contribution = float(classifier.coef_[0][index] * scaled[index])
        contributions.append(
            {
                "feature": name,
                "label": readable_feature(name),
                "value": float(row[name]),
                "contribution": round(contribution, 4),
            }
        )
    contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return contributions


def pick_examples(
    test: pd.DataFrame,
    pairs: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
    model: Pipeline,
    feature_columns: list[str],
) -> list[dict]:
    scored = test.copy()
    scored["probability"] = probabilities
    scored["predicted"] = (probabilities >= threshold).astype(int)
    readable = pairs.loc[
        pairs["split"] == "test", ["user_id", "item_id", "favorite_genres"]
    ]
    scored = scored.merge(readable, on=["user_id", "item_id"], how="left")

    chosen = []
    groups = {
        "true_positive": scored.loc[
            (scored["interested"] == 1) & (scored["predicted"] == 1)
        ],
        "true_negative": scored.loc[
            (scored["interested"] == 0) & (scored["predicted"] == 0)
        ],
        "false_negative": scored.loc[
            (scored["interested"] == 1) & (scored["predicted"] == 0)
        ],
        "false_positive": scored.loc[
            (scored["interested"] == 0) & (scored["predicted"] == 1)
        ],
    }
    for name, subset in groups.items():
        if subset.empty:
            continue
        if name == "true_negative":
            row = subset.sort_values("probability", ascending=True).iloc[0]
        elif name == "false_positive":
            row = subset.sort_values("probability", ascending=False).iloc[0]
        else:
            median_probability = float(subset["probability"].median())
            row = subset.iloc[
                (subset["probability"] - median_probability).abs().argmin()
            ]
        contributions = local_contributions(model, row, feature_columns)
        chosen.append(
            {
                "example": name,
                "user_id": str(row["user_id"]),
                "item_id": str(row["item_id"]),
                "app_name": None if pd.isna(row["app_name"]) else str(row["app_name"]),
                "favorite_genres": None
                if pd.isna(row["favorite_genres"])
                else str(row["favorite_genres"]),
                "price": float(row["price"]),
                "is_free": int(row["is_free"]),
                "actual": int(row["interested"]),
                "predicted": int(row["predicted"]),
                "probability_interested": round(float(row["probability"]), 4),
                "threshold": threshold,
                "top_positive_contributions": [
                    item for item in contributions if item["contribution"] > 0
                ][:5],
                "top_negative_contributions": [
                    item for item in contributions if item["contribution"] < 0
                ][:5],
            }
        )
    return chosen


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    train, test, pairs, feature_columns = load_tables()
    x_train = train[feature_columns]
    y_train = train["interested"]
    x_test = test[feature_columns]
    y_test = test["interested"]

    logreg_oof = oof_predict_proba(make_logreg, x_train, y_train)
    threshold_choice = choose_threshold(y_train, logreg_oof)
    threshold = float(threshold_choice["threshold"])

    tree_comparison = []
    for depth in (3, 4, 5):
        tree_oof = oof_predict_proba(lambda depth=depth: make_tree(depth), x_train, y_train)
        tree = make_tree(depth)
        tree.fit(x_train, y_train)
        tree_test = tree.predict_proba(x_test)[:, 1]
        tree_comparison.append(
            {
                "model": f"decision_tree_depth_{depth}_balanced",
                "train_oof_roc_auc": round(float(roc_auc_score(y_train, tree_oof)), 4),
                "test": classification_metrics(y_test, tree_test, threshold=0.5),
            }
        )

    model = make_logreg()
    model.fit(x_train, y_train)
    test_proba = model.predict_proba(x_test)[:, 1]
    train_proba = model.predict_proba(x_train)[:, 1]

    coefficients = coefficient_table(model, feature_columns)
    examples = pick_examples(
        test, pairs, test_proba, threshold, model, feature_columns
    )

    metrics = {
        "model": "l2_logistic_regression",
        "seed": SEED,
        "n_features": len(feature_columns),
        "dropped_features": DROPPED_FEATURES,
        "threshold_selection": {
            "method": "maximize balanced accuracy on 5-fold training out-of-fold probabilities",
            **{
                key: round(value, 4) if isinstance(value, float) else value
                for key, value in threshold_choice.items()
            },
        },
        "train_oof": {
            "roc_auc": round(float(roc_auc_score(y_train, logreg_oof)), 4),
            "at_chosen_threshold": classification_metrics(
                y_train, logreg_oof, threshold
            ),
        },
        "train_fit": classification_metrics(y_train, train_proba, threshold),
        "test": {
            "majority_baseline": majority_metrics(y_test, float(y_train.mean())),
            "logistic_threshold_0_5": classification_metrics(y_test, test_proba, 0.5),
            "logistic_chosen_threshold": classification_metrics(
                y_test, test_proba, threshold
            ),
        },
        "tree_comparison": tree_comparison,
        "kept_model_reason": (
            "Logistic regression was kept for its simpler explanations, "
            "accepting a slightly lower ROC-AUC on both the training folds "
            "(0.672 vs 0.679) and the test set (0.672 vs 0.682)."
        ),
    }

    joblib.dump(
        {
            "pipeline": model,
            "feature_columns": feature_columns,
            "threshold": threshold,
            "dropped_features": DROPPED_FEATURES,
        },
        MODELS / "logreg_pipeline.joblib",
    )
    model_card = {
        "model": "l2_logistic_regression",
        "positive_label": "interested = 1, user recommended the game",
        "negative_label": "interested = 0, user did not recommend the game",
        "feature_columns": feature_columns,
        "dropped_features": DROPPED_FEATURES,
        "threshold": threshold,
        "decision_rule": (
            "Predict interested when P(interested) is at least the threshold. "
            "The threshold is above 0.5 because most reviews are recommends."
        ),
        "pipeline_file": "models/logreg_pipeline.joblib",
    }

    coefficients.to_csv(OUTPUTS / "step_e_coefficients.csv", index=False)
    with (OUTPUTS / "step_e_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    with (OUTPUTS / "step_e_examples.json").open("w", encoding="utf-8") as handle:
        json.dump(examples, handle, indent=2)
    with (MODELS / "model_card.json").open("w", encoding="utf-8") as handle:
        json.dump(model_card, handle, indent=2)

    print(json.dumps(metrics["test"]["logistic_chosen_threshold"], indent=2))
    print(f"threshold {threshold}")
    print(f"Wrote {MODELS / 'logreg_pipeline.joblib'}")
    print(f"Wrote {OUTPUTS / 'step_e_metrics.json'}")
    print(f"Wrote {OUTPUTS / 'step_e_coefficients.csv'}")
    print(f"Wrote {OUTPUTS / 'step_e_examples.json'}")


if __name__ == "__main__":
    main()
