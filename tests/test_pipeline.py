"""Regression checks for features, scoring, explanations, and counterfactuals."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from explain import (
    counterfactuals_for_pair,
    describe_pair,
    format_probability,
    load_bundle,
    score_pair,
)
from pair_features import (
    build_pair_row,
    load_feature_metadata,
    load_game_catalog,
    load_history_games,
)
from step_c_explore import RAW, parse_ucsd_lines

EXAMPLES = [
    ("doctr", "250320"),
    ("js41637", "227300"),
    ("DJKamBer", "304930"),
]


def load_libraries_for(user_ids: set[str]) -> dict[str, list[dict]]:
    libraries: dict[str, list[dict]] = {}
    for user in parse_ucsd_lines(RAW / "australian_users_items.json.gz"):
        user_id = str(user.get("user_id"))
        if user_id not in user_ids:
            continue
        libraries[user_id] = [
            {
                "item_id": str(item.get("item_id")),
                "item_name": item.get("item_name") or str(item.get("item_id")),
                "playtime_forever": float(item.get("playtime_forever") or 0),
            }
            for item in (user.get("items") or [])
        ]
        if len(libraries) == len(user_ids):
            break
    return libraries


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_bundle()
        cls.metadata = load_feature_metadata()
        cls.catalog = load_game_catalog()
        cls.history_games = load_history_games()
        cls.catalog_by_id = cls.catalog.set_index("item_id").to_dict(orient="index")
        cls.history_by_id = cls.history_games.set_index("item_id").to_dict(orient="index")
        cls.test = pd.read_csv(
            ROOT / "data" / "processed" / "test.csv",
            dtype={"user_id": str, "item_id": str},
        )
        needed = {user_id for user_id, _ in EXAMPLES} | {"XuMeneghel"}
        cls.libraries = load_libraries_for(needed)

    def _saved_row(self, user_id: str, item_id: str) -> pd.Series:
        match = self.test[(self.test["user_id"] == user_id) & (self.test["item_id"] == item_id)]
        self.assertEqual(len(match), 1)
        return match.iloc[0]

    def _rebuild(self, user_id: str, item_id: str, games_by_id: dict) -> pd.Series:
        saved = self._saved_row(user_id, item_id)
        game = self.catalog_by_id[item_id]
        return build_pair_row(
            user_id=user_id,
            item_id=item_id,
            app_name=str(saved["app_name"]),
            price=float(saved["price"]),
            is_free=bool(saved["is_free"]),
            genres=list(game["genres"]) if isinstance(game["genres"], list) else [],
            tags=list(game["tags"]) if isinstance(game["tags"], list) else [],
            specs=list(game["specs"]) if isinstance(game["specs"], list) else [],
            early_access=bool(game["early_access"]),
            release_year=None if pd.isna(game["release_year"]) else float(game["release_year"]),
            library_items=self.libraries[user_id],
            games_by_id=games_by_id,
            metadata=self.metadata,
        )

    def test_threshold_is_ninety_percent(self) -> None:
        self.assertEqual(float(self.bundle["threshold"]), 0.90)

    def test_probability_format_does_not_round_across_cutoff(self) -> None:
        self.assertEqual(format_probability(0.8996), "89.96%")
        self.assertEqual(format_probability(0.9033), "90.33%")

    def test_example_features_match_saved_test_rows(self) -> None:
        feature_columns = self.bundle["feature_columns"]
        for user_id, item_id in EXAMPLES:
            saved = self._saved_row(user_id, item_id)
            rebuilt = self._rebuild(user_id, item_id, self.history_by_id)
            for column in feature_columns:
                self.assertAlmostEqual(
                    float(rebuilt[column]),
                    float(saved[column]),
                    places=8,
                    msg=f"{user_id}/{item_id} {column}",
                )

    def test_history_features_need_full_game_metadata(self) -> None:
        saved = self._saved_row("XuMeneghel", "730")
        rebuilt = self._rebuild("XuMeneghel", "730", self.history_by_id)
        catalog_rebuilt = self._rebuild("XuMeneghel", "730", self.catalog_by_id)
        self.assertEqual(int(rebuilt["user_fav_genre_free_to_play"]), int(saved["user_fav_genre_free_to_play"]))
        self.assertNotEqual(
            int(catalog_rebuilt["user_fav_genre_free_to_play"]),
            int(saved["user_fav_genre_free_to_play"]),
        )

    def test_example_predictions(self) -> None:
        positive = describe_pair(self.bundle, self._saved_row("doctr", "250320"))
        negative = describe_pair(self.bundle, self._saved_row("js41637", "227300"))
        self.assertTrue(positive["explanation"]["predicted_interested"])
        self.assertFalse(negative["explanation"]["predicted_interested"])
        self.assertGreaterEqual(positive["explanation"]["probability_interested_raw"], 0.90)
        self.assertLess(negative["explanation"]["probability_interested_raw"], 0.90)
        self.assertTrue(negative["counterfactuals"]["suggestions"])

    def test_counterfactuals_change_only_price_and_free_flag(self) -> None:
        row = self._saved_row("js41637", "227300")
        counters = counterfactuals_for_pair(self.bundle, row)
        self.assertTrue(counters["needed"])
        for suggestion in counters["suggestions"]:
            self.assertIn(suggestion["change"], {"lower_price", "make_free_to_play"})
            trial = row.copy()
            trial["price"] = float(suggestion["new_price"])
            trial["is_free"] = int(suggestion["new_is_free"])
            scored = score_pair(self.bundle, trial)
            self.assertTrue(scored["predicted_interested"])
            for column in self.bundle["feature_columns"]:
                if column in {"price", "is_free"}:
                    continue
                self.assertEqual(trial[column], row[column])


if __name__ == "__main__":
    unittest.main()
