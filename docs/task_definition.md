# Prediction task

This note locks Step C for the Steam project. Modeling starts in Step D.

## Dataset

We use the UCSD Steam Video Game and Bundle Data, Australian subset plus game metadata:

- Source: https://cseweb.ucsd.edu/~jmcauley/datasets.html
- Files: https://mcauleylab.ucsd.edu/public_datasets/data/steam/
- Local copies: `data/raw/steam_games.json.gz`, `data/raw/australian_user_reviews.json.gz`, `data/raw/australian_users_items.json.gz`

Games are the entities. Users have no demographic fields. Each user is described by a library of owned games and playtimes.

## Unit of prediction

One row is one user–game pair: a specific user reviewing a specific game.

After cleaning, the modeling table has **52,499** such pairs.

## What “interested” means

A pair is **positive** when the user recommended the game (`recommend = true`).

A pair is **negative** when the user did not recommend the game (`recommend = false`).

This is an explicit preference label. We do not invent negatives from games the user never reviewed.

In the cleaned table:

- Positive: 46,922 pairs (89.4%)
- Negative: 5,577 pairs (10.6%)

The label is post-play satisfaction: the user played the game and then said whether they recommend it. For this project, that is the operational definition of interested versus not interested.

## Cleaning rules

Keep a review only when all of the following hold:

1. The user–game pair is unique. If the same user reviewed the same game more than once, keep the first review. This dropped 874 duplicate pairs.
2. The game ID joins to a metadata row in `steam_games.json.gz`. This dropped 5,234 reviews with no game metadata.
3. The game has a parsed price. Free-to-play strings such as `Free` and `Free to Play` become price `0`. This dropped 698 joined reviews whose price could not be parsed.

Users with an empty library stay in the table. Their history features are empty or zero. Four review users have no library row.

Games with missing genres stay in the table. Genre indicators are then all zero, and tags can still describe the game.

## Features we will build in Step D

User features come from library history, **excluding the target game**:

- library size
- favorite genres
- median playtime
- share of free-to-play games
- median price of owned games

Game features:

- price
- free-to-play flag
- genres
- tags
- specs such as single-player, multi-player, co-op
- early access
- release year

We will **not** use:

- the review text, because it is written with the recommend decision
- the target game’s own playtime, because that is observed after the user already engaged with the game
- Steam user IDs as predictive attributes

## Counterfactuals

If the prediction is not interested, the app may change only entity attributes that a store could realistically change:

- price
- free-to-play versus paid

Genre, tags, developer, and release year stay fixed.

## Evaluation notes for later steps

Accuracy alone will look high because 89.4% of labels are positive. Later evaluation must also report precision, recall, and a confusion matrix.

A 40-row labeled sample is in `data/processed/labeled_sample.csv`: 20 recommended pairs and 20 not-recommended pairs, with game attributes and history summaries. Rebuild it with:

```bash
python analysis/step_c_explore.py
```

The exploration counts are in `analysis/outputs/step_c_summary.json`.
