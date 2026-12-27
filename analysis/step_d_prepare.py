"""Step D: build the Steam modeling table, train/test split, and dictionary inputs.

Reads the raw UCSD files, applies the Step C cleaning rules, builds
history features that exclude the target game, fits tag and imputation
choices on the training split only, and writes:
- data/processed/modeling_pairs.csv
- data/processed/train.csv
- data/processed/test.csv
- data/processed/feature_columns.json
- analysis/outputs/step_d_summary.json
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step_c_explore import RAW, load_games, load_reviews, parse_ucsd_lines

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "analysis" / "outputs"

SEED = 42
TEST_SIZE = 0.20
TOP_TAGS = 15

GAME_GENRES = [
    "Action",
    "Adventure",
    "Casual",
    "Indie",
    "RPG",
    "Simulation",
    "Strategy",
    "Free to Play",
    "Early Access",
    "Sports",
    "Massively Multiplayer",
    "Racing",
]
GAME_SPECS = ["Single-player", "Multi-player", "Co-op"]

ID_COLUMNS = ["user_id", "item_id", "app_name", "interested"]


def slug(value: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", value.strip().lower())
    return text.strip("_")


def load_libraries() -> dict[str, list[tuple[str, float]]]:
    libraries: dict[str, list[tuple[str, float]]] = {}
    for user in parse_ucsd_lines(RAW / "australian_users_items.json.gz"):
        user_id = str(user.get("user_id"))
        items = []
        for item in user.get("items") or []:
            item_id = str(item.get("item_id"))
            playtime = float(item.get("playtime_forever") or 0)
            items.append((item_id, playtime))
        libraries[user_id] = items
    return libraries


def clean_reviews(reviews: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    reviews = reviews.drop_duplicates(subset=["user_id", "item_id"], keep="first")
    labeled = reviews.merge(games, on="item_id", how="inner")
    labeled = labeled.loc[~labeled["price_missing"].eq(True)].copy()
    labeled["interested"] = labeled["recommend"].astype(int)
    return labeled.reset_index(drop=True)


def history_for_pair(
    user_id: str,
    target_item_id: str,
    libraries: dict[str, list[tuple[str, float]]],
    games_by_id: dict[str, dict],
) -> dict:
    items = libraries.get(user_id, [])
    history = [(item_id, playtime) for item_id, playtime in items if item_id != target_item_id]
    history_missing = int(len(history) == 0)

    genre_counter: Counter = Counter()
    playtimes = []
    free_flags = []
    prices = []
    for item_id, playtime in history:
        playtimes.append(playtime)
        game = games_by_id.get(item_id)
        if game is None:
            continue
        genres = game["genres"] if isinstance(game["genres"], list) else []
        genre_counter.update(genres)
        if pd.notna(game["price"]):
            prices.append(float(game["price"]))
            free_flags.append(bool(game["is_free"]))

    favorite_genres = [name for name, _ in genre_counter.most_common(3)]
    return {
        "library_size": int(len(items)),
        "history_size": int(len(history)),
        "history_missing": history_missing,
        "favorite_genres": favorite_genres,
        "history_median_playtime": float(pd.Series(playtimes).median()) if playtimes else 0.0,
        "history_share_free": float(sum(free_flags) / len(free_flags)) if free_flags else 0.0,
        "history_median_price": float(pd.Series(prices).median()) if prices else 0.0,
        "history_genre_counts": dict(genre_counter),
    }


def genre_overlap(game_genres, favorite_genres) -> int:
    if not isinstance(game_genres, list) or not favorite_genres:
        return 0
    return len(set(game_genres) & set(favorite_genres))


def add_indicator(frame: pd.DataFrame, column: str, values: list[str], prefix: str) -> list[str]:
    created = []
    for value in values:
        name = f"{prefix}_{slug(value)}"
        frame[name] = frame[column].apply(
            lambda items, target=value: int(isinstance(items, list) and target in items)
        )
        created.append(name)
    return created


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    games = load_games()
    reviews = load_reviews()
    libraries = load_libraries()
    pairs = clean_reviews(reviews, games)

    games_by_id = games.set_index("item_id").to_dict(orient="index")
    history_rows = [
        history_for_pair(row.user_id, row.item_id, libraries, games_by_id)
        for row in pairs.itertuples(index=False)
    ]
    history = pd.DataFrame(history_rows)
    pairs = pd.concat([pairs.reset_index(drop=True), history], axis=1)
    pairs["genre_overlap"] = [
        genre_overlap(genres, favs)
        for genres, favs in zip(pairs["genres"], pairs["favorite_genres"])
    ]

    train_idx, test_idx = train_test_split(
        pairs.index,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=pairs["interested"],
    )
    pairs["split"] = "train"
    pairs.loc[test_idx, "split"] = "test"

    train_pairs = pairs.loc[train_idx]
    tag_counts: Counter = Counter()
    for tags in train_pairs["tags"]:
        if isinstance(tags, list):
            tag_counts.update(tags)
    top_tags = [name for name, _ in tag_counts.most_common(TOP_TAGS)]

    year_median = float(train_pairs["release_year"].median())
    pairs["release_year_missing"] = pairs["release_year"].isna().astype(int)
    pairs["release_year"] = pairs["release_year"].fillna(year_median)

    feature_columns = [
        "price",
        "is_free",
        "early_access",
        "release_year",
        "release_year_missing",
        "n_genres",
        "library_size",
        "history_size",
        "history_missing",
        "history_median_playtime",
        "history_share_free",
        "history_median_price",
        "genre_overlap",
    ]
    feature_columns += add_indicator(pairs, "genres", GAME_GENRES, "game_genre")
    feature_columns += add_indicator(pairs, "specs", GAME_SPECS, "game_spec")
    feature_columns += add_indicator(pairs, "tags", top_tags, "game_tag")
    feature_columns += add_indicator(pairs, "favorite_genres", GAME_GENRES, "user_fav_genre")

    pairs["is_free"] = pairs["is_free"].astype(int)
    pairs["early_access"] = pairs["early_access"].astype(int)

    readable = pairs[
        [
            "user_id",
            "item_id",
            "app_name",
            "interested",
            "split",
            "price",
            "is_free",
            "genres",
            "tags",
            "specs",
            "early_access",
            "release_year",
            "release_year_missing",
            "library_size",
            "history_size",
            "history_missing",
            "favorite_genres",
            "genre_overlap",
            "history_median_playtime",
            "history_share_free",
            "history_median_price",
        ]
    ].copy()
    readable["genres"] = readable["genres"].apply(
        lambda values: "|".join(values) if isinstance(values, list) else ""
    )
    readable["tags"] = readable["tags"].apply(
        lambda values: "|".join(values) if isinstance(values, list) else ""
    )
    readable["specs"] = readable["specs"].apply(
        lambda values: "|".join(values) if isinstance(values, list) else ""
    )
    readable["favorite_genres"] = readable["favorite_genres"].apply(
        lambda values: "|".join(values) if isinstance(values, list) else ""
    )

    model_table = pairs[ID_COLUMNS + ["split"] + feature_columns].copy()
    train = model_table[model_table["split"] == "train"].drop(columns=["split"])
    test = model_table[model_table["split"] == "test"].drop(columns=["split"])

    readable.to_csv(PROCESSED / "modeling_pairs.csv", index=False)
    train.to_csv(PROCESSED / "train.csv", index=False)
    test.to_csv(PROCESSED / "test.csv", index=False)

    metadata = {
        "seed": SEED,
        "test_size": TEST_SIZE,
        "id_columns": ID_COLUMNS,
        "feature_columns": feature_columns,
        "game_genres": GAME_GENRES,
        "game_specs": GAME_SPECS,
        "top_tags_from_train": top_tags,
        "release_year_median_from_train": year_median,
        "blocked_features": [
            "review_text",
            "target_playtime_forever",
            "user_id",
            "item_id",
        ],
    }
    with (PROCESSED / "feature_columns.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    summary = {
        "n_pairs": int(len(pairs)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "train_positive_rate": round(float(train["interested"].mean()), 4),
        "test_positive_rate": round(float(test["interested"].mean()), 4),
        "n_features": len(feature_columns),
        "history_missing_share": round(float(pairs["history_missing"].mean()), 4),
        "top_tags_from_train": top_tags,
        "release_year_median_from_train": year_median,
        "users_in_both_splits": int(
            len(set(train["user_id"]) & set(test["user_id"]))
        ),
    }
    with (OUTPUTS / "step_d_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Wrote {PROCESSED / 'modeling_pairs.csv'}")
    print(f"Wrote {PROCESSED / 'train.csv'}")
    print(f"Wrote {PROCESSED / 'test.csv'}")
    print(f"Wrote {PROCESSED / 'feature_columns.json'}")


if __name__ == "__main__":
    main()
