"""Checks for app search ranking, offer mapping, and form validation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from pair_features import load_game_catalog
from ui_helpers import (
    filter_labels,
    keep_selected_label,
    synced_offer,
    validate_playtime,
    validate_price,
    validate_release_year,
)


class AppUiTests(unittest.TestCase):
    def test_exact_title_ranks_ahead_of_substring_matches(self) -> None:
        options = [
            ("Euro Truck Simulator 2 - Going East!", "227310"),
            ("Euro Truck Simulator 2", "227300"),
            ("Euro Truck Simulator 2 - Ice Cold Paint Jobs Pack", "266930"),
        ]
        matches = filter_labels(options, "Euro Truck Simulator 2", limit=50)
        self.assertEqual(matches[0], ("Euro Truck Simulator 2", "227300"))

    def test_exact_id_ranks_first(self) -> None:
        options = [
            ("The Wolf Among Us", "250320"),
            ("Euro Truck Simulator 2", "227300"),
        ]
        matches = filter_labels(options, "227300")
        self.assertEqual(matches[0][1], "227300")

    def test_unmatched_query_returns_no_rows(self) -> None:
        options = [("The Wolf Among Us", "250320")]
        self.assertEqual(filter_labels(options, "δοκιμή"), [])

    def test_current_selection_stays_in_filtered_labels(self) -> None:
        labels = keep_selected_label(["DJKamBer"], "js41637")
        self.assertEqual(labels[0], "js41637")
        self.assertIn("DJKamBer", labels)

    def test_zero_price_maps_to_free_to_play(self) -> None:
        catalog = {"price": 24.99, "is_free": False}
        price, is_free = synced_offer(
            current_price=0.0,
            current_free=False,
            previous_free=False,
            catalog_game=catalog,
        )
        self.assertEqual(price, 0.0)
        self.assertTrue(is_free)

    def test_unchecking_free_restores_catalog_price(self) -> None:
        catalog = {"price": 19.99, "is_free": False}
        price, is_free = synced_offer(
            current_price=0.0,
            current_free=False,
            previous_free=True,
            catalog_game=catalog,
        )
        self.assertEqual(price, 19.99)
        self.assertFalse(is_free)

    def test_invalid_form_values_are_rejected(self) -> None:
        self.assertEqual(validate_price(-5), "Price cannot be negative.")
        self.assertEqual(validate_playtime(-5), "Playtime cannot be negative.")
        self.assertEqual(
            validate_release_year(1970),
            "Release year must be between 1980 and 2018.",
        )
        self.assertIsNone(validate_price(24.99))
        self.assertIsNone(validate_release_year(2013))

    def test_catalog_title_search_finds_euro_truck_base_game(self) -> None:
        catalog = load_game_catalog()
        options = [
            (str(row.app_name), str(row.item_id))
            for row in catalog.itertuples(index=False)
        ]
        matches = filter_labels(options, "Euro Truck Simulator 2", limit=50)
        self.assertTrue(matches)
        self.assertEqual(matches[0][1], "227300")
        self.assertIn("227300", [item_id for _, item_id in matches])


if __name__ == "__main__":
    unittest.main()
