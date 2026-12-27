"""Step C: explore the Steam files and write a labeled sample.

Reads the three raw UCSD Steam files, prints schema and join checks,
and writes:
- analysis/outputs/step_c_summary.json
- data/processed/labeled_sample.csv
"""

from __future__ import annotations

import ast
import gzip
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "analysis" / "outputs"

FREE_PRICE_TOKENS = ("free",)
SAMPLE_SEED = 42
SAMPLE_PER_CLASS = 20


def parse_ucsd_lines(path: Path):
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield ast.literal_eval(line)
            except (ValueError, SyntaxError):
                yield json.loads(line)


def parse_price(value):
    if isinstance(value, (int, float)) and pd.notna(value):
        return float(value), False
    if isinstance(value, str):
        text = value.strip().lower()
        if any(token in text for token in FREE_PRICE_TOKENS):
            return 0.0, True
        try:
            return float(text.replace("$", "")), False
        except ValueError:
            return None, False
    return None, False


def parse_year(value):
    if not isinstance(value, str) or not value.strip():
        return None
    digits = "".join(ch if ch.isdigit() else " " for ch in value).split()
    years = [int(part) for part in digits if len(part) == 4 and part.startswith(("19", "20"))]
    return years[-1] if years else None


def load_games() -> pd.DataFrame:
    rows = []
    for game in parse_ucsd_lines(RAW / "steam_games.json.gz"):
        price, is_free = parse_price(game.get("price"))
        genres = game.get("genres") or []
        tags = game.get("tags") or []
        specs = game.get("specs") or []
        rows.append(
            {
                "item_id": str(game.get("id")) if game.get("id") is not None else None,
                "app_name": game.get("app_name") or game.get("title"),
                "price": price,
                "is_free": bool(is_free or price == 0.0),
                "price_missing": price is None,
                "genres": genres,
                "n_genres": len(genres),
                "tags": tags,
                "n_tags": len(tags),
                "specs": specs,
                "n_specs": len(specs),
                "early_access": bool(game.get("early_access")),
                "release_date": game.get("release_date"),
                "release_year": parse_year(game.get("release_date")),
                "developer": game.get("developer"),
                "publisher": game.get("publisher"),
            }
        )
    games = pd.DataFrame(rows)
    games = games.dropna(subset=["item_id"]).drop_duplicates(subset=["item_id"], keep="first")
    return games


def load_reviews() -> pd.DataFrame:
    rows = []
    empty_review_users = 0
    for user in parse_ucsd_lines(RAW / "australian_user_reviews.json.gz"):
        reviews = user.get("reviews") or []
        if not reviews:
            empty_review_users += 1
            continue
        for review in reviews:
            rows.append(
                {
                    "user_id": str(user.get("user_id")),
                    "item_id": str(review.get("item_id")),
                    "recommend": bool(review.get("recommend")),
                    "posted": review.get("posted"),
                    "review_text": review.get("review"),
                }
            )
    reviews = pd.DataFrame(rows)
    reviews.attrs["empty_review_users"] = empty_review_users
    return reviews


def load_libraries() -> tuple[pd.DataFrame, dict]:
    rows = []
    library_sizes = {}
    for user in parse_ucsd_lines(RAW / "australian_users_items.json.gz"):
        user_id = str(user.get("user_id"))
        items = user.get("items") or []
        library_sizes[user_id] = int(user.get("items_count") or len(items))
        for item in items:
            rows.append(
                {
                    "user_id": user_id,
                    "item_id": str(item.get("item_id")),
                    "playtime_forever": item.get("playtime_forever") or 0,
                    "playtime_2weeks": item.get("playtime_2weeks") or 0,
                }
            )
    library = pd.DataFrame(rows)
    return library, library_sizes


def history_features(user_id, target_item_id, library_by_user, games_by_id, library_sizes):
    user_lib = library_by_user.get(user_id)
    if user_lib is None or user_lib.empty:
        return {
            "library_size": int(library_sizes.get(user_id, 0)),
            "history_size_excluding_target": 0,
            "target_in_library": False,
            "target_playtime_forever": None,
            "history_median_playtime": None,
            "history_share_free": None,
            "history_median_price": None,
            "favorite_genres": [],
        }

    target_rows = user_lib[user_lib["item_id"] == target_item_id]
    history = user_lib[user_lib["item_id"] != target_item_id]
    target_playtime = int(target_rows["playtime_forever"].iloc[0]) if len(target_rows) else None

    genre_counter = Counter()
    free_flags = []
    prices = []
    for item_id in history["item_id"]:
        game = games_by_id.get(item_id)
        if game is None:
            continue
        genres = game["genres"] if isinstance(game["genres"], list) else []
        genre_counter.update(genres)
        if pd.notna(game["is_free"]):
            free_flags.append(bool(game["is_free"]))
        if pd.notna(game["price"]):
            prices.append(float(game["price"]))
    favorite_genres = [name for name, _ in genre_counter.most_common(3)]
    playtimes = history["playtime_forever"]
    return {
        "library_size": int(library_sizes.get(user_id, 0)),
        "history_size_excluding_target": int(len(history)),
        "target_in_library": bool(len(target_rows)),
        "target_playtime_forever": target_playtime,
        "history_median_playtime": float(playtimes.median()) if len(playtimes) else None,
        "history_share_free": float(sum(free_flags) / len(free_flags)) if free_flags else None,
        "history_median_price": float(pd.Series(prices).median()) if prices else None,
        "favorite_genres": favorite_genres,
    }


def genre_overlap(game_genres, favorite_genres):
    if not game_genres or not favorite_genres:
        return 0
    return len(set(game_genres) & set(favorite_genres))


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    games = load_games()
    reviews = load_reviews()
    library, library_sizes = load_libraries()

    n_reviews_raw = len(reviews)
    duplicate_pairs = int(reviews.duplicated(subset=["user_id", "item_id"]).sum())
    reviews = reviews.drop_duplicates(subset=["user_id", "item_id"], keep="first")

    joined = reviews.merge(games, on="item_id", how="left", indicator=True)
    unmatched_reviews = int((joined["_merge"] != "both").sum())
    labeled = joined[joined["_merge"] == "both"].drop(columns=["_merge"]).copy()

    labeled["price_missing"] = labeled["price_missing"].eq(True)
    missing_price = int(labeled["price_missing"].sum())
    labeled_with_price = labeled.loc[~labeled["price_missing"]].copy()

    library_pairs = set(zip(library["user_id"], library["item_id"]))
    target_in_library = pd.Series(
        [
            (user_id, item_id) in library_pairs
            for user_id, item_id in zip(labeled_with_price["user_id"], labeled_with_price["item_id"])
        ],
        index=labeled_with_price.index,
    )

    review_users = set(reviews["user_id"])
    library_users = set(library_sizes)
    users_missing_library = sorted(review_users - library_users)

    pos = int(labeled_with_price["recommend"].sum())
    n = int(len(labeled_with_price))
    neg = n - pos

    genre_counts = Counter()
    for genres in games["genres"]:
        genre_counts.update(genres)

    price_series = labeled_with_price["price"]
    summary = {
        "games": {
            "n_games": int(len(games)),
            "missing_name": int(games["app_name"].isna().sum()),
            "missing_genres": int((games["n_genres"] == 0).sum()),
            "missing_tags": int((games["n_tags"] == 0).sum()),
            "missing_or_unparsed_price": int(games["price_missing"].sum()),
            "free_games": int(games["is_free"].sum()),
            "numeric_paid_games": int(((~games["price_missing"]) & (~games["is_free"])).sum()),
            "missing_release_year": int(games["release_year"].isna().sum()),
            "early_access_games": int(games["early_access"].sum()),
            "price_min": float(games.loc[~games["price_missing"], "price"].min()),
            "price_median": float(games.loc[~games["price_missing"], "price"].median()),
            "price_max": float(games.loc[~games["price_missing"], "price"].max()),
            "top_genres": genre_counts.most_common(10),
        },
        "reviews": {
            "n_review_users_with_reviews": int(reviews["user_id"].nunique()),
            "empty_review_users": int(reviews.attrs.get("empty_review_users", 0)),
            "n_reviews_raw": n_reviews_raw,
            "duplicate_user_item_pairs": duplicate_pairs,
            "recommend_true": int(reviews["recommend"].sum()),
            "recommend_false": int((~reviews["recommend"]).sum()),
            "reviews_per_user_median": float(reviews.groupby("user_id").size().median()),
            "reviews_per_user_mean": float(reviews.groupby("user_id").size().mean()),
        },
        "libraries": {
            "n_library_users": int(len(library_sizes)),
            "n_owned_rows": int(len(library)),
            "library_size_median": float(pd.Series(list(library_sizes.values())).median()),
            "zero_playtime_share": float((library["playtime_forever"] == 0).mean()),
        },
        "joins": {
            "reviews_without_game_metadata": unmatched_reviews,
            "review_users_missing_library": len(users_missing_library),
            "labeled_rows_after_metadata_join": int(len(labeled)),
            "labeled_rows_missing_price": missing_price,
            "modeling_rows_with_price": n,
            "modeling_positive": pos,
            "modeling_negative": neg,
            "modeling_positive_rate": round(pos / n, 4) if n else None,
            "modeling_rows_target_in_library": int(target_in_library.sum()),
        },
        "modeling_price": {
            "min": float(price_series.min()),
            "median": float(price_series.median()),
            "max": float(price_series.max()),
            "free_share": float(labeled_with_price["is_free"].mean()),
        },
        "task": {
            "unit": "one user review of one game",
            "positive": "recommend is true",
            "negative": "recommend is false",
            "keep_rule": "keep reviews that join to game metadata and have a parsed price, including free-to-play as price 0",
        },
    }

    positives = labeled_with_price[labeled_with_price["recommend"]].sample(
        n=min(SAMPLE_PER_CLASS, pos), random_state=SAMPLE_SEED
    )
    negatives = labeled_with_price[~labeled_with_price["recommend"]].sample(
        n=min(SAMPLE_PER_CLASS, neg), random_state=SAMPLE_SEED
    )
    sample = pd.concat([positives, negatives], ignore_index=True)

    library_by_user = {user_id: frame for user_id, frame in library.groupby("user_id", sort=False)}
    games_by_id = games.set_index("item_id").to_dict(orient="index")
    history_rows = []
    for row in sample.itertuples(index=False):
        feats = history_features(row.user_id, row.item_id, library_by_user, games_by_id, library_sizes)
        history_rows.append(feats)
    history_df = pd.DataFrame(history_rows)
    sample = pd.concat([sample.reset_index(drop=True), history_df], axis=1)
    sample["genre_overlap_with_favorites"] = [
        genre_overlap(genres, favs) for genres, favs in zip(sample["genres"], sample["favorite_genres"])
    ]
    sample["interested"] = sample["recommend"].map({True: 1, False: 0})
    sample["genres"] = sample["genres"].apply(lambda values: "|".join(values) if isinstance(values, list) else "")
    sample["tags"] = sample["tags"].apply(lambda values: "|".join(values[:8]) if isinstance(values, list) else "")
    sample["specs"] = sample["specs"].apply(lambda values: "|".join(values) if isinstance(values, list) else "")
    sample["favorite_genres"] = sample["favorite_genres"].apply(
        lambda values: "|".join(values) if isinstance(values, list) else ""
    )

    sample_columns = [
        "user_id",
        "item_id",
        "app_name",
        "interested",
        "recommend",
        "price",
        "is_free",
        "genres",
        "tags",
        "specs",
        "early_access",
        "release_year",
        "library_size",
        "history_size_excluding_target",
        "favorite_genres",
        "genre_overlap_with_favorites",
        "history_median_playtime",
        "history_share_free",
        "history_median_price",
        "target_in_library",
        "target_playtime_forever",
        "posted",
    ]
    sample[sample_columns].to_csv(PROCESSED / "labeled_sample.csv", index=False)

    overlap_pos = sample.loc[sample["interested"] == 1, "genre_overlap_with_favorites"]
    overlap_neg = sample.loc[sample["interested"] == 0, "genre_overlap_with_favorites"]
    summary["sample"] = {
        "n_rows": int(len(sample)),
        "n_positive": int((sample["interested"] == 1).sum()),
        "n_negative": int((sample["interested"] == 0).sum()),
        "mean_genre_overlap_positive": float(overlap_pos.mean()) if len(overlap_pos) else None,
        "mean_genre_overlap_negative": float(overlap_neg.mean()) if len(overlap_neg) else None,
        "share_target_in_library": float(sample["target_in_library"].mean()),
    }

    with (OUTPUTS / "step_c_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Wrote {PROCESSED / 'labeled_sample.csv'}")
    print(f"Wrote {OUTPUTS / 'step_c_summary.json'}")


if __name__ == "__main__":
    main()
