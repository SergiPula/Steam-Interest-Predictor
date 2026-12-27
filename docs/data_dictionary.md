# Data dictionary

This describes the Step D modeling tables. Rebuild them with:

```bash
python analysis/step_d_prepare.py
```

## Files

| File | Contents |
| --- | --- |
| `data/processed/modeling_pairs.csv` | Readable user–game pairs with history summaries and the train/test flag |
| `data/processed/train.csv` | Model-ready training rows: IDs, label, and numeric features |
| `data/processed/test.csv` | Model-ready test rows, same columns as train |
| `data/processed/feature_columns.json` | Feature list, top tags chosen on train, and blocked columns |

The cleaned table has 52,499 pairs. The split is stratified by `interested`, with seed 42: 41,999 train rows and 10,500 test rows. Both splits keep the 89.4% positive rate.

The same user can appear in both splits. That is allowed because the prediction unit is a pair, and history features never use the target game.

## Label and IDs

| Column | Role | Meaning |
| --- | --- | --- |
| `user_id` | ID | Steam user. Kept for the app, not used as a model feature |
| `item_id` | ID | Steam game. Kept for the app, not used as a model feature |
| `app_name` | ID | Game title |
| `interested` | Label | 1 if the user recommended the game, 0 otherwise |
| `split` | Split | `train` or `test` in `modeling_pairs.csv` only |

## Game features

| Column | Meaning |
| --- | --- |
| `price` | Store price in US dollars. Free-to-play is 0 |
| `is_free` | 1 if the game is free-to-play |
| `early_access` | 1 if the game is marked Early Access |
| `release_year` | Release year. Missing years are filled with the training median, 2013 |
| `release_year_missing` | 1 if the original release year was missing |
| `n_genres` | Number of genres listed for the game |
| `game_genre_*` | 1 if the game has that genre |
| `game_spec_single_player` | 1 if the game lists Single-player |
| `game_spec_multi_player` | 1 if the game lists Multi-player |
| `game_spec_co_op` | 1 if the game lists Co-op |
| `game_tag_*` | 1 if the game has that tag. The 15 tags are the most common tags on training games |

Game genres used as indicators: Action, Adventure, Casual, Indie, RPG, Simulation, Strategy, Free to Play, Early Access, Sports, Massively Multiplayer, Racing. `game_genre_early_access` is built in Step D, then dropped before training because it is almost identical to `early_access`.

## User history features

History is the user's library **excluding the target game**.

| Column | Meaning |
| --- | --- |
| `library_size` | Number of games in the user's library. Built in Step D, then dropped before training because it is almost identical to `history_size` |
| `history_size` | Number of library games after removing the target game |
| `history_missing` | 1 if the user has no remaining history games |
| `history_median_playtime` | Median lifetime playtime, in minutes, of history games |
| `history_share_free` | Share of history games with a known price that are free-to-play |
| `history_median_price` | Median price of history games with a known price |
| `favorite_genres` | Up to three most common genres in the user's history, readable table only |
| `user_fav_genre_*` | 1 if that genre is among the user's top three history genres |
| `genre_overlap` | Number of genres shared by the target game and the user's favorite genres |

If history is missing, the numeric history fields are 0 and the favorite-genre indicators are 0.

## Blocked columns

These are not model features:

- review text, because it is written with the recommend decision
- target-game playtime, because it is known only after the user engaged with the game
- `user_id` and `item_id`, because they are identifiers

## Counterfactual fields

Later, a negative prediction may change only `price` and `is_free`. Genre, tags, specs, and release year stay fixed.
