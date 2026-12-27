"""Search ranking, offer mapping, and form validation for the Streamlit app."""

from __future__ import annotations


def filter_labels(
    options: list[tuple[str, str]],
    query: str,
    limit: int = 40,
) -> list[tuple[str, str]]:
    query = query.strip().lower()
    if not query:
        return options[:limit]

    exact_id: list[tuple[str, str]] = []
    exact_name: list[tuple[str, str]] = []
    prefix: list[tuple[str, str]] = []
    substring: list[tuple[str, str]] = []
    for name, item_id in options:
        name_l = name.lower()
        id_l = item_id.lower()
        if query == id_l:
            exact_id.append((name, item_id))
        elif query == name_l:
            exact_name.append((name, item_id))
        elif name_l.startswith(query) or id_l.startswith(query):
            prefix.append((name, item_id))
        elif query in name_l or query in id_l:
            substring.append((name, item_id))
    return (exact_id + exact_name + prefix + substring)[:limit]


def keep_selected_label(labels: list[str], selected_label: str) -> list[str]:
    if selected_label in labels:
        return labels
    return [selected_label] + labels


def game_label(name: str, item_id: str) -> str:
    return f"{name} ({item_id})"


def item_id_from_label(label: str) -> str:
    return label.rsplit("(", 1)[-1].rstrip(")")


def catalog_offer(catalog_game: dict) -> tuple[float, bool]:
    is_free = bool(catalog_game["is_free"]) or float(catalog_game["price"]) == 0.0
    price = 0.0 if is_free else float(catalog_game["price"])
    return price, is_free


def synced_offer(
    *,
    current_price: float,
    current_free: bool,
    previous_free: bool | None,
    catalog_game: dict,
) -> tuple[float, bool]:
    catalog_price, catalog_free = catalog_offer(catalog_game)
    if previous_free is True and current_free is False:
        if catalog_free:
            return 0.0, True
        return catalog_price, False
    if current_free or float(current_price) == 0.0:
        return 0.0, True
    return float(current_price), False


def validate_price(price: float) -> str | None:
    if float(price) < 0:
        return "Price cannot be negative."
    return None


def validate_playtime(playtime: float) -> str | None:
    if float(playtime) < 0:
        return "Playtime cannot be negative."
    return None


def validate_release_year(year: float | None) -> str | None:
    if year is None:
        return None
    year_value = float(year)
    if year_value < 1980 or year_value > 2018:
        return "Release year must be between 1980 and 2018."
    return None


HISTORY_COLUMN_LABELS = {
    "item_name": "Game",
    "item_id": "ID",
    "playtime_forever": "Playtime (minutes)",
}
