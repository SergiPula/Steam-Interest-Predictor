# Interpretable model

This note records Step E. Rebuild the model with:

```bash
python analysis/step_e_train.py
```

## What the model predicts

One row is one user–game pair. The positive class is **interested**: the user recommended the game. The negative class is **not interested**: the user did not recommend the game.

The model is L2 logistic regression on 53 features. It returns a probability of interest. The saved pipeline is `models/logreg_pipeline.joblib`.

## Features used

The model uses the Step D game attributes and leakage-safe history features, with two columns removed:

- `library_size`, because it is almost identical to `history_size`
- `game_genre_early_access`, because it is almost identical to `early_access`

User IDs, game IDs, review text, and the target game’s own playtime are not features.

Numeric features are standardized on the training set. Coefficients in `analysis/outputs/step_e_coefficients.csv` are on that standardized scale, so they can be compared with each other.

## Decision rule

Most reviews are recommends, so a 0.5 cutoff almost never predicts “not interested.” On the test set, that cutoff predicted only 4 negatives out of 10,500 pairs.

The decision threshold is **0.90**. It was chosen by maximizing balanced accuracy on 5-fold out-of-fold training probabilities. A pair is predicted interested when `P(interested) >= 0.90`.

The probability itself stays calibrated: the mean test probability is 0.8945, close to the 0.8938 test positive rate.

## Test results

The held-out test set has 10,500 pairs, including 1,115 not-recommend pairs.

| Model | Accuracy | Balanced accuracy | ROC-AUC | Recall, not interested | Precision, not interested |
| --- | --- | --- | --- | --- | --- |
| Always predict interested | 0.894 | 0.500 | 0.500 | 0.000 | 0.000 |
| Logistic regression, cutoff 0.50 | 0.893 | 0.500 | 0.672 | 0.000 | 0.000 |
| Logistic regression, cutoff 0.90 | 0.608 | 0.623 | 0.672 | 0.642 | 0.162 |
| Depth-5 tree, balanced, cutoff 0.50 | 0.746 | 0.633 | 0.682 | 0.489 | 0.206 |

Accuracy is a weak score here. Always predicting interested already gets 89.4% accuracy and never finds a negative case.

At cutoff 0.90, the logistic regression confusion matrix on the test set is:

|  | Predicted not interested | Predicted interested |
| --- | --- | --- |
| Actual not interested | 716 | 399 |
| Actual interested | 3,714 | 5,671 |

The depth-5 tree had a slightly higher ROC-AUC on the training folds, 0.679 against 0.672, and on the test set, 0.682 against 0.672. Logistic regression is the kept model because its explanation is a short list of coefficients. Its own coefficients are the explanation.

## What the coefficients say

The largest standardized effects include:

- no remaining library history lowers the probability of interest
- a later release year lowers the probability of interest
- a higher price lowers the probability of interest, but the price effect is small
- free-to-play has mixed indicators: `is_free` is positive, while the Free to Play genre flag is negative, so those two columns should be read together

A local contribution is `coefficient × standardized feature value`. It measures how that feature moves this pair away from the training average.

## Example test predictions

These examples are in `analysis/outputs/step_e_examples.json`.

- True positive: user `abcd123d` and Call of Duty: Black Ops. Actual recommend, predicted interested, probability 0.935.
- True negative: user `BigAndySon` and ACE - Arena: Cyber Evolution. Actual not recommend, predicted not interested, probability 0.526. The high price of $189.96 is one of the negative contributions.
- False negative: a recommended pair whose probability, 0.858, sits below the 0.90 cutoff.
- False positive: Commander Keen, released in 1990. The user did not recommend it, but the early release year pushed the probability to 0.995.

## Next step

Step F turns these coefficients into plain-language explanations and searches counterfactuals that change only price and free-to-play. See `docs/explanations.md`.
