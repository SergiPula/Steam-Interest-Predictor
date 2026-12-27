"""Build one model-ready user-game row from catalog data and library history."""

from __future__ import annotations

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step_c_explore import RAW, load_games, parse_ucsd_lines
from step_d_prepare import GAME_GENRES, GAME_SPECS, genre_overlap, slug

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def load_feature_metadata() -> dict:
    return json.loads((PROCESSED / "feature_columns.json").read_text(encoding="utf-8"))


def load_history_games() -> pd.DataFrame:
    """All games with metadata, including rows whose price could not be parsed.

    Step D used this full table when it built history features. The app must
    use the same table, otherwise favorite genres can change at prediction time.
    """
    games = load_games()
    games["item_id"] = games["item_id"].astype(str)
    games["app_name"] = games["app_name"].fillna(games["item_id"])
    return games.reset_index(drop=True)


def load_game_catalog() -> pd.DataFrame:
    games = load_history_games()
    games = games.loc[~games["price_missing"].eq(True)].copy()
    return games.reset_index(drop=True)


def load_library_index() -> dict[str, list[dict]]:
    cache_path = PROCESSED / "libraries.pkl"
    if cache_path.exists():
        with cache_path.open("rb") as handle:
            return pickle.load(handle)

    libraries: dict[str, list[dict]] = {}
    for user in parse_ucsd_lines(RAW / "australian_users_items.json.gz"):
        user_id = str(user.get("user_id"))
        items = []
        for item in user.get("items") or []:
            items.append(
                {
                    "item_id": str(item.get("item_id")),
                    "item_name": item.get("item_name") or str(item.get("item_id")),
                    "playtime_forever": float(item.get("playtime_forever") or 0),
                }
            )
        libraries[user_id] = items
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(libraries, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return libraries


def load_review_pairs() -> pd.DataFrame:
    pairs = pd.read_csv(
        PROCESSED / "modeling_pairs.csv",
        dtype={"user_id": str, "item_id": str},
    )
    return pairs


def history_from_library(
    library_items: list[dict],
    target_item_id: str | None,
    games_by_id: dict[str, dict],
) -> dict:
    history = [
        item
        for item in library_items
        if target_item_id is None or str(item["item_id"]) != str(target_item_id)
    ]
    history_missing = int(len(history) == 0)

    genre_counter: Counter = Counter()
    playtimes = []
    free_flags = []
    prices = []
    for item in history:
        playtimes.append(float(item.get("playtime_forever") or 0))
        game = games_by_id.get(str(item["item_id"]))
        if game is None:
            continue
        genres = game["genres"] if isinstance(game["genres"], list) else []
        genre_counter.update(genres)
        if pd.notna(game.get("price")):
            prices.append(float(game["price"]))
            free_flags.append(bool(game.get("is_free")))

    favorite_genres = [name for name, _ in genre_counter.most_common(3)]
    return {
        "library_size": int(len(library_items)),
        "history_size": int(len(history)),
        "history_missing": history_missing,
        "favorite_genres": favorite_genres,
        "history_median_playtime": float(pd.Series(playtimes).median()) if playtimes else 0.0,
        "history_share_free": float(sum(free_flags) / len(free_flags)) if free_flags else 0.0,
        "history_median_price": float(pd.Series(prices).median()) if prices else 0.0,
    }


def build_pair_row(
    *,
    user_id: str,
    item_id: str,
    app_name: str,
    price: float,
    is_free: bool,
    genres: list[str],
    tags: list[str],
    specs: list[str],
    early_access: bool,
    release_year: float | None,
    library_items: list[dict],
    games_by_id: dict[str, dict],
    metadata: dict,
) -> pd.Series:
    history = history_from_library(library_items, item_id, games_by_id)
    year_median = float(metadata["release_year_median_from_train"])
    year_missing = int(release_year is None or pd.isna(release_year))
    year_value = year_median if year_missing else float(release_year)
    top_tags = list(metadata["top_tags_from_train"])

    row = {
        "user_id": str(user_id),
        "item_id": str(item_id),
        "app_name": app_name,
        "price": float(price),
        "is_free": int(bool(is_free) or float(price) == 0.0),
        "early_access": int(bool(early_access)),
        "release_year": year_value,
        "release_year_missing": year_missing,
        "n_genres": int(len(genres)),
        "library_size": history["library_size"],
        "history_size": history["history_size"],
        "history_missing": history["history_missing"],
        "history_median_playtime": history["history_median_playtime"],
        "history_share_free": history["history_share_free"],
        "history_median_price": history["history_median_price"],
        "genre_overlap": genre_overlap(genres, history["favorite_genres"]),
        "favorite_genres": history["favorite_genres"],
        "genres": genres,
        "tags": tags,
        "specs": specs,
    }
    for genre in GAME_GENRES:
        row[f"game_genre_{slug(genre)}"] = int(genre in genres)
        row[f"user_fav_genre_{slug(genre)}"] = int(genre in history["favorite_genres"])
    for spec in GAME_SPECS:
        row[f"game_spec_{slug(spec)}"] = int(spec in specs)
    for tag in top_tags:
        row[f"game_tag_{slug(tag)}"] = int(tag in tags)
    return pd.Series(row)
