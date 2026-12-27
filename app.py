"""Streamlit app for Steam interest predictions, explanations, and counterfactuals."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))

from explain import describe_pair, format_probability, load_bundle
from pair_features import (
    build_pair_row,
    load_feature_metadata,
    load_game_catalog,
    load_history_games,
    load_library_index,
    load_review_pairs,
)
from step_d_prepare import GAME_GENRES, GAME_SPECS
from ui_helpers import (
    HISTORY_COLUMN_LABELS,
    catalog_offer,
    filter_labels,
    game_label,
    item_id_from_label,
    keep_selected_label,
    synced_offer,
    validate_playtime,
    validate_price,
    validate_release_year,
)

EXAMPLES = {
    "Positive example: The Wolf Among Us": {
        "user_id": "doctr",
        "item_id": "250320",
    },
    "Negative example: Euro Truck Simulator 2": {
        "user_id": "js41637",
        "item_id": "227300",
    },
    "Already free: Unturned": {
        "user_id": "DJKamBer",
        "item_id": "304930",
    },
}

REQUIRED_FILES = [
    ROOT / "models" / "logreg_pipeline.joblib",
    ROOT / "data" / "processed" / "modeling_pairs.csv",
    ROOT / "data" / "processed" / "feature_columns.json",
    ROOT / "data" / "raw" / "steam_games.json.gz",
    ROOT / "data" / "raw" / "australian_users_items.json.gz",
]


st.set_page_config(page_title="Steam interest predictor", layout="wide")


@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_data
def get_metadata():
    return load_feature_metadata()


@st.cache_data
def get_games():
    return load_game_catalog()


@st.cache_data
def get_history_games():
    return load_history_games()


@st.cache_resource
def get_libraries():
    return load_library_index()


@st.cache_data
def get_pairs():
    return load_review_pairs()


def missing_required_files() -> list[str]:
    return [str(path.relative_to(ROOT)) for path in REQUIRED_FILES if not path.exists()]


def game_record(games: pd.DataFrame, item_id: str) -> dict | None:
    match = games.loc[games["item_id"] == str(item_id)]
    if match.empty:
        return None
    row = match.iloc[0]
    return {
        "item_id": str(row["item_id"]),
        "app_name": str(row["app_name"]),
        "price": 0.0 if pd.isna(row["price"]) else float(row["price"]),
        "is_free": bool(row["is_free"]),
        "genres": list(row["genres"]) if isinstance(row["genres"], list) else [],
        "tags": list(row["tags"]) if isinstance(row["tags"], list) else [],
        "specs": list(row["specs"]) if isinstance(row["specs"], list) else [],
        "early_access": bool(row["early_access"]),
        "release_year": None if pd.isna(row["release_year"]) else float(row["release_year"]),
    }


def added_history_key(user_id: str, target_item_id: str) -> str:
    return f"added_history_{user_id}_{target_item_id}"


def history_message_key(user_id: str, target_item_id: str) -> str:
    return f"history_add_message_{user_id}_{target_item_id}"


def add_history_game(
    user_id: str,
    target_item_id: str,
    games: pd.DataFrame,
    remaining_ids: set[str],
) -> None:
    add_key = f"history_add_{user_id}_{target_item_id}"
    playtime_key = f"history_playtime_{user_id}_{target_item_id}"
    added_key = added_history_key(user_id, target_item_id)
    message_key = history_message_key(user_id, target_item_id)
    add_label = st.session_state.get(add_key, "(none)")
    if add_label == "(none)":
        st.session_state[message_key] = "Choose a game before adding it."
        return

    playtime = float(st.session_state.get(playtime_key, 60))
    playtime_error = validate_playtime(playtime)
    if playtime_error:
        st.session_state[message_key] = playtime_error
        return

    add_id = item_id_from_label(add_label)
    if add_id == str(target_item_id):
        st.session_state[message_key] = "The target game is left out of history, so it was not added."
        return
    if add_id in remaining_ids:
        st.session_state[message_key] = "That game is already in this user's history."
        return

    game = game_record(games, add_id)
    if game is None:
        st.session_state[message_key] = "That game is not in the metadata table."
        return
    added = list(st.session_state.get(added_key, []))
    added.append(
        {
            "item_id": add_id,
            "item_name": game["app_name"],
            "playtime_forever": playtime,
        }
    )
    st.session_state[added_key] = added
    st.session_state[add_key] = "(none)"
    st.session_state[message_key] = f"Added {game['app_name'] if game else add_id}."


def remove_added_history_game(user_id: str, target_item_id: str, item_id: str) -> None:
    added_key = added_history_key(user_id, target_item_id)
    st.session_state[added_key] = [
        item for item in st.session_state.get(added_key, []) if item["item_id"] != item_id
    ]


def offer_free_key(item_id: str) -> str:
    return f"offer_free_{item_id}"


def offer_price_key(item_id: str) -> str:
    return f"offer_price_{item_id}"


def offer_free_prev_key(item_id: str) -> str:
    return f"offer_free_prev_{item_id}"


def reset_store_offer(item_id: str) -> None:
    st.session_state.pop(offer_free_key(item_id), None)
    st.session_state.pop(offer_price_key(item_id), None)
    st.session_state.pop(offer_free_prev_key(item_id), None)


def init_store_offer(item_id: str, catalog_game: dict) -> None:
    free_key = offer_free_key(item_id)
    price_key = offer_price_key(item_id)
    catalog_price, catalog_free = catalog_offer(catalog_game)
    if free_key not in st.session_state:
        st.session_state[free_key] = catalog_free
    if price_key not in st.session_state:
        st.session_state[price_key] = catalog_price


def sync_store_offer(item_id: str, catalog_game: dict) -> None:
    init_store_offer(item_id, catalog_game)
    free_key = offer_free_key(item_id)
    price_key = offer_price_key(item_id)
    price, is_free = synced_offer(
        current_price=float(st.session_state[price_key]),
        current_free=bool(st.session_state[free_key]),
        previous_free=st.session_state.get(offer_free_prev_key(item_id)),
        catalog_game=catalog_game,
    )
    st.session_state[price_key] = price
    st.session_state[free_key] = is_free


def render_store_offer(item_id: str, catalog_game: dict) -> tuple[float, bool]:
    st.caption(
        "Price and free-to-play can be changed to try a counterfactual. "
        "Leave genres and tags unchanged when you do that. "
        "A price of $0.00 is treated as free-to-play."
    )
    sync_store_offer(item_id, catalog_game)
    is_free = st.checkbox("Free-to-play", key=offer_free_key(item_id))
    price = st.number_input(
        "Price in US dollars",
        step=0.01,
        key=offer_price_key(item_id),
        disabled=bool(is_free),
    )
    st.session_state[offer_free_prev_key(item_id)] = bool(is_free)
    if is_free:
        price = 0.0
    return float(price), bool(is_free)


def apply_counterfactual(item_id: str, new_price: float, new_is_free: bool) -> None:
    st.session_state[offer_free_key(item_id)] = bool(new_is_free)
    st.session_state[offer_price_key(item_id)] = 0.0 if new_is_free else float(new_price)
    st.session_state[offer_free_prev_key(item_id)] = bool(new_is_free)
    st.session_state.pending_predict = True


def pair_signature(
    *,
    user_id: str,
    item_id: str,
    price: float,
    is_free: bool,
    genres: list[str],
    tags: list[str],
    specs: list[str],
    early_access: bool,
    release_year: float | None,
    history: list[dict],
) -> tuple:
    history_sig = tuple(
        sorted(
            (str(item["item_id"]), float(item.get("playtime_forever") or 0))
            for item in history
        )
    )
    return (
        str(user_id),
        str(item_id),
        round(float(price), 2),
        bool(is_free),
        tuple(genres),
        tuple(tags),
        tuple(specs),
        bool(early_access),
        None if release_year is None else float(release_year),
        history_sig,
    )


def clear_example_state(user_id: str, item_id: str) -> None:
    reset_store_offer(item_id)
    for key in (
        f"genres_{item_id}",
        f"tags_{item_id}",
        f"specs_{item_id}",
        f"early_access_{item_id}",
        f"release_year_{item_id}",
        f"empty_history_{user_id}_{item_id}",
        f"history_remove_{user_id}_{item_id}",
        added_history_key(user_id, item_id),
        f"history_add_{user_id}_{item_id}",
        f"history_add_query_{user_id}_{item_id}",
        f"history_playtime_{user_id}_{item_id}",
        history_message_key(user_id, item_id),
    ):
        st.session_state.pop(key, None)
    st.session_state.pop("last_result", None)
    st.session_state.pop("last_pair", None)
    st.session_state.pop("last_signature", None)


def render_history_editor(
    library_items: list[dict],
    games: pd.DataFrame,
    user_id: str,
    target_item_id: str,
) -> list[dict]:
    st.subheader("Play history")
    st.caption(
        "The model uses the user's other games, not the target game. "
        "Start from the selected user's library, or start empty and add games."
    )
    start_empty = st.checkbox(
        "Start from an empty history",
        key=f"empty_history_{user_id}_{target_item_id}",
    )
    history_rows = []
    if not start_empty:
        history_rows = [
            item for item in library_items if str(item["item_id"]) != str(target_item_id)
        ]
        names = {
            game_label(item["item_name"], item["item_id"]): item["item_id"]
            for item in history_rows
        }
        remove_labels = st.multiselect(
            "Remove games from history",
            options=list(names.keys()),
            key=f"history_remove_{user_id}_{target_item_id}",
        )
        history_rows = [
            item
            for item in history_rows
            if item["item_id"] not in {names[label] for label in remove_labels}
        ]

    added_key = added_history_key(user_id, target_item_id)
    added_games = [
        item
        for item in st.session_state.get(added_key, [])
        if item["item_id"] not in {row["item_id"] for row in history_rows}
        and item["item_id"] != str(target_item_id)
    ]
    st.session_state[added_key] = added_games
    remaining = list(history_rows) + added_games

    add_query = st.text_input(
        "Find a game to add to history",
        key=f"history_add_query_{user_id}_{target_item_id}",
    )
    catalog_options = [
        (str(row.app_name), str(row.item_id))
        for row in games.itertuples(index=False)
    ]
    add_matches = filter_labels(catalog_options, add_query)
    if add_query.strip() and not add_matches:
        st.caption("No games match that search.")
    add_options = ["(none)"] + [game_label(name, item_id) for name, item_id in add_matches]
    add_key = f"history_add_{user_id}_{target_item_id}"
    if st.session_state.get(add_key) not in add_options:
        st.session_state[add_key] = "(none)"
    st.selectbox(
        "Game to add",
        options=add_options,
        key=add_key,
    )
    st.number_input(
        "Playtime for the added game, in minutes",
        value=60,
        key=f"history_playtime_{user_id}_{target_item_id}",
    )
    st.button(
        "Add game to history",
        on_click=add_history_game,
        args=(
            user_id,
            target_item_id,
            games,
            {item["item_id"] for item in remaining},
        ),
    )
    message_key = history_message_key(user_id, target_item_id)
    if st.session_state.get(message_key):
        st.caption(st.session_state[message_key])

    if added_games:
        st.caption("Games added in this session")
        for item in added_games:
            cols = st.columns([4, 1])
            cols[0].write(f"{item['item_name']} · {int(item['playtime_forever'])} minutes")
            cols[1].button(
                "Remove",
                key=f"remove_added_{user_id}_{target_item_id}_{item['item_id']}",
                on_click=remove_added_history_game,
                args=(user_id, target_item_id, item["item_id"]),
            )

    st.caption(f"{len(remaining)} history games will be used for this prediction.")
    if remaining:
        history_frame = pd.DataFrame(remaining)[["item_name", "item_id", "playtime_forever"]]
        history_frame = history_frame.rename(columns=HISTORY_COLUMN_LABELS)
        st.caption("Scroll the table to see every history game.")
        st.dataframe(history_frame, hide_index=True, width="stretch", height=220)
    else:
        st.info("This user has no remaining library history.")
    return remaining


def main() -> None:
    st.title("Steam interest predictor")
    st.write(
        "Design a user–game pair, then see whether the model predicts interest, "
        "why, and what store change could flip a negative prediction."
    )
    st.caption(
        "Interested means the user would recommend the game. "
        "The model uses game attributes and the user's other games."
    )

    missing = missing_required_files()
    if missing:
        st.error(
            "The app cannot start because these files are missing: "
            + ", ".join(missing)
            + ". Run python analysis/download_data.py, then the prepare and train scripts in the README."
        )
        return

    bundle = get_bundle()
    metadata = get_metadata()
    games = get_games()
    history_games = get_history_games()
    libraries = get_libraries()
    pairs = get_pairs()
    games_by_id = history_games.set_index("item_id").to_dict(orient="index")
    top_tags = list(metadata["top_tags_from_train"])

    default_example = EXAMPLES["Positive example: The Wolf Among Us"]
    if "example_user" not in st.session_state:
        st.session_state.example_user = default_example["user_id"]
        st.session_state.example_item = default_example["item_id"]
    if "selected_user" not in st.session_state:
        st.session_state.selected_user = st.session_state.example_user
    if "selected_item" not in st.session_state:
        st.session_state.selected_item = st.session_state.example_item
    if "form_nonce" not in st.session_state:
        st.session_state.form_nonce = 0

    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.header("1. Design the pair")
        example_name = st.selectbox("Load an example pair", options=list(EXAMPLES.keys()))
        if st.button("Use this example"):
            example_user = EXAMPLES[example_name]["user_id"]
            example_item = EXAMPLES[example_name]["item_id"]
            st.session_state.example_user = example_user
            st.session_state.example_item = example_item
            st.session_state.selected_user = example_user
            st.session_state.selected_item = example_item
            st.session_state.form_nonce += 1
            clear_example_state(example_user, example_item)
            st.rerun()

        form_nonce = st.session_state.form_nonce
        mode = st.radio(
            "How do you want to design the pair?",
            options=["Pick an existing user and game", "Set the attributes yourself"],
            key=f"design_mode_{form_nonce}",
        )

        user_ids = sorted(pairs["user_id"].unique())
        user_query = st.text_input(
            "Find a user ID",
            value=st.session_state.selected_user,
            key=f"user_query_{form_nonce}",
        )
        query = user_query.strip()
        if query:
            user_matches = [user_id for user_id in user_ids if query.lower() in user_id.lower()]
        else:
            user_matches = list(user_ids)
        shown_users = user_matches[:40]
        selected_user = st.session_state.selected_user
        if selected_user not in shown_users:
            shown_users = keep_selected_label(shown_users, selected_user)
        if query and not user_matches:
            st.caption("No user IDs match that search. The current user stays selected.")
        elif query and selected_user not in user_matches:
            st.caption("The current user stays in the list because it does not match this search.")
        user_id = st.selectbox(
            "User",
            options=shown_users or [selected_user],
            index=(shown_users or [selected_user]).index(selected_user)
            if selected_user in (shown_users or [selected_user])
            else 0,
            key=f"user_select_{form_nonce}",
        )
        st.session_state.selected_user = user_id

        game_query = st.text_input("Find a game", value="", key=f"game_query_{form_nonce}")
        game_options = [
            (str(row.app_name), str(row.item_id))
            for row in games.itertuples(index=False)
        ]
        game_matches = filter_labels(game_options, game_query, limit=50)
        selected_game = game_record(games, st.session_state.selected_item)
        if selected_game is None:
            st.session_state.selected_item = st.session_state.example_item
            selected_game = game_record(games, st.session_state.selected_item)
        selected_game_label = game_label(selected_game["app_name"], selected_game["item_id"])
        game_labels = [game_label(name, item_id) for name, item_id in game_matches]
        game_labels = keep_selected_label(game_labels, selected_game_label)
        if game_query.strip() and not game_matches:
            st.caption("No games match that search. The current game stays selected.")
        elif game_query.strip() and selected_game["item_id"] not in {item_id for _, item_id in game_matches}:
            st.caption("The current game stays in the list because it does not match this search.")
        selected_game_label = st.selectbox(
            "Game",
            options=game_labels,
            index=game_labels.index(selected_game_label) if selected_game_label in game_labels else 0,
            key=f"game_select_{form_nonce}",
        )
        item_id = item_id_from_label(selected_game_label)
        st.session_state.selected_item = item_id
        catalog_game = game_record(games, item_id)
        if catalog_game is None:
            st.error("That game is not in the catalog with a usable price.")
            return

        if mode == "Pick an existing user and game":
            genres = catalog_game["genres"]
            tags = catalog_game["tags"]
            specs = catalog_game["specs"]
            early_access = catalog_game["early_access"]
            release_year = catalog_game["release_year"]
            st.write(f"**{catalog_game['app_name']}**")
            st.caption(
                "Genres: " + (", ".join(genres) if genres else "none listed")
            )
            price, is_free = render_store_offer(item_id, catalog_game)
        else:
            st.subheader("Game attributes")
            price, is_free = render_store_offer(item_id, catalog_game)
            extra_genres = [g for g in catalog_game["genres"] if g not in GAME_GENRES]
            selected_genres = st.multiselect(
                "Genres",
                options=GAME_GENRES,
                default=[g for g in catalog_game["genres"] if g in GAME_GENRES],
                key=f"genres_{item_id}",
            )
            genres = list(selected_genres) + extra_genres
            tags = st.multiselect(
                "Tags used by the model",
                options=top_tags,
                default=[t for t in catalog_game["tags"] if t in top_tags],
                key=f"tags_{item_id}",
            )
            specs = st.multiselect(
                "Specs",
                options=GAME_SPECS,
                default=[s for s in catalog_game["specs"] if s in GAME_SPECS],
                key=f"specs_{item_id}",
            )
            early_access = st.checkbox(
                "Early Access",
                value=catalog_game["early_access"],
                key=f"early_access_{item_id}",
            )
            year_default = int(catalog_game["release_year"] or metadata["release_year_median_from_train"])
            release_year = st.number_input(
                "Release year",
                value=year_default,
                key=f"release_year_{item_id}",
            )
            if extra_genres:
                st.caption(
                    "This game also lists genres outside the model's genre boxes: "
                    + ", ".join(extra_genres)
                    + ". Those extra genres still count toward the number of genres."
                )
            if "Free to Play" in genres:
                st.warning(
                    "The Free to Play genre can cancel part of a free-to-play offer. "
                    "Leave that genre unchanged when you try a store counterfactual."
                )

        form_errors = [
            message
            for message in (
                validate_price(price),
                validate_release_year(release_year) if mode == "Set the attributes yourself" else None,
            )
            if message
        ]
        for message in form_errors:
            st.error(message)

        library_items = list(libraries.get(user_id, []))
        edited_history = render_history_editor(library_items, history_games, user_id, item_id)
        target_in_library = any(str(item["item_id"]) == str(item_id) for item in library_items)
        start_empty = bool(st.session_state.get(f"empty_history_{user_id}_{item_id}", False))
        full_library = list(edited_history)
        if target_in_library and not start_empty:
            owned = next(item for item in library_items if str(item["item_id"]) == str(item_id))
            full_library.append(owned)

        predict = st.button("Predict interest", type="primary")
        should_predict = bool(predict or st.session_state.pop("pending_predict", False))
        if form_errors:
            should_predict = False
        current_signature = pair_signature(
            user_id=user_id,
            item_id=item_id,
            price=float(price),
            is_free=bool(is_free),
            genres=list(genres),
            tags=list(tags),
            specs=list(specs),
            early_access=bool(early_access),
            release_year=None if release_year is None else float(release_year),
            history=edited_history,
        )

    with right:
        st.header("2. Prediction")
        if form_errors:
            st.info("Fix the highlighted fields, then click Predict interest.")
            return
        pair_changed = (
            "last_signature" in st.session_state
            and st.session_state.last_signature != current_signature
        )
        if pair_changed and not should_predict:
            st.info("The pair changed. Click Predict interest to score the current design.")
            return
        if not should_predict and "last_result" not in st.session_state:
            st.info("Design a pair, then click Predict interest.")
            return

        if should_predict:
            row = build_pair_row(
                user_id=user_id,
                item_id=item_id,
                app_name=catalog_game["app_name"],
                price=float(price),
                is_free=bool(is_free),
                genres=list(genres),
                tags=list(tags),
                specs=list(specs),
                early_access=bool(early_access),
                release_year=None if release_year is None else float(release_year),
                library_items=full_library,
                games_by_id=games_by_id,
                metadata=metadata,
            )
            st.session_state.last_result = describe_pair(bundle, row)
            st.session_state.last_signature = current_signature
            st.session_state.last_pair = {
                "user_id": user_id,
                "game": catalog_game["app_name"],
                "price": float(price),
                "is_free": int(bool(is_free) or float(price) == 0.0),
                "history_size": int(row["history_size"]),
                "favorite_genres": row["favorite_genres"],
            }

        result = st.session_state.last_result
        pair = st.session_state.last_pair
        explanation = result["explanation"]
        counters = result["counterfactuals"]
        shown_probability = format_probability(explanation["probability_interested_raw"])

        st.write(f"**User:** {pair['user_id']}")
        st.write(f"**Game:** {pair['game']}")
        st.write(
            f"**Price:** ${pair['price']:.2f} · "
            f"{'free-to-play' if pair.get('is_free') else 'paid'}"
        )
        st.write(f"**History games used:** {pair['history_size']}")
        if pair["favorite_genres"]:
            st.write("**Favorite genres:** " + ", ".join(pair["favorite_genres"]))

        if explanation["predicted_interested"]:
            st.success(f"Interested · probability {shown_probability}")
        else:
            st.warning(f"Not interested · probability of interest {shown_probability}")
        st.caption(
            f"The model predicts interested when the probability is at least "
            f"{explanation['threshold']:.0%}."
        )

        st.header("3. Explanation")
        st.write(explanation["summary"])
        st.subheader("What raised the chance of interest")
        if explanation["raised_interest"]:
            for item in explanation["raised_interest"]:
                st.write("- " + item["sentence"])
        else:
            st.write("- No strong raising factors.")
        st.subheader("What lowered the chance of interest")
        if explanation["lowered_interest"]:
            for item in explanation["lowered_interest"]:
                st.write("- " + item["sentence"])
        else:
            st.write("- No strong lowering factors.")

        st.header("4. Counterfactuals")
        if explanation["predicted_interested"]:
            st.write("No counterfactual is needed because the prediction is interested.")
        elif counters["suggestions"]:
            st.write("These changes affect only price or free-to-play:")
            for index, item in enumerate(counters["suggestions"]):
                st.write("- " + item["sentence"])
                st.button(
                    "Apply this change",
                    key=f"apply_cf_{item_id}_{index}_{item['change']}",
                    on_click=apply_counterfactual,
                    args=(item_id, float(item["new_price"]), bool(item["new_is_free"])),
                )
            st.caption(
                counters["note"]
                + " Apply this change updates only price and free-to-play. "
                "Leave the Free to Play genre unchanged."
            )
        else:
            st.write(counters["note"])


if __name__ == "__main__":
    main()
