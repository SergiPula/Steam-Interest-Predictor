# Explanations and counterfactuals

This note records Step F. Rebuild the examples with:

```bash
python analysis/step_f_explain.py
```

The reusable functions are in `analysis/explain.py`. The later app can call the same code.

## Prediction

The Step E logistic regression scores one user–game pair. A pair is predicted **interested** when the probability of interest is at least 0.90.

## Explanation

Each feature gets a local contribution:

`coefficient × standardized feature value`

A positive contribution raised the chance of interest. A negative contribution lowered it.

The plain-language list keeps the strongest factors that are actually true of this pair, such as the game’s tags, the user’s favorite genres, price, and release year. Absent tags and absent favorite genres stay in the full contribution table, but they are left out of the short explanation.

## Counterfactuals

Counterfactuals are searched only when the prediction is not interested. The only allowed changes are:

- lower the price
- make the game free-to-play

Genre, tags, specs, and release year stay fixed.

If a price discount can flip the prediction, the script reports the smallest such discount. It also reports making the game free-to-play when that flip works. If the game is already free, or if even a free offer stays below 0.90, the script says that no allowed change flips the prediction.

## Test-set coverage

On the 10,500 test pairs, the model predicted not interested for 4,430 pairs.

- 88 could be flipped by a price discount
- 2,385 more could be flipped only by making the game free-to-play
- 1,957 could not be flipped by the allowed changes, including 1,301 games that were already free

Price has only a small effect in this model, so a discount rarely flips a prediction by itself.

The free-to-play search sets `price = 0` and `is_free = 1`, and leaves the Free to Play genre unchanged. A second check also set that genre flag to 1. Of the 2,473 predictions that reverse when the game is made free, only 2 still reverse after the genre change.
