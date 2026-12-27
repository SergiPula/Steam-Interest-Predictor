# Interpretable Steam interest predictions

This folder is the submission package for Advanced Customer Analytics, Project 2: Interpretable Predictions.

The project predicts whether a Steam user would recommend a game, explains that prediction in plain language, and, when the prediction is not interested, suggests a store change that could reverse it.

Open `report.html` in a browser for the design decisions, constraints, and limitations.

## Dataset

The data come from the UCSD Steam Video Game and Bundle Data, Australian subset, together with game metadata:

- Source: https://cseweb.ucsd.edu/~jmcauley/datasets.html
- Files: https://mcauleylab.ucsd.edu/public_datasets/data/steam/

Local copies:

- `data/raw/steam_games.json.gz` — game price, genres, tags, specs, release year
- `data/raw/australian_user_reviews.json.gz` — user reviews with a recommend flag
- `data/raw/australian_users_items.json.gz` — each user's owned games and playtimes

Users have no demographic fields. Each user is described by library history.

The Australian crawl is from about 2017. Dated reviews run mainly from 2010 to 2015, and game releases run through 2017. The model therefore describes Steam from that period.

Download the raw files with:

```bash
python analysis/download_data.py
```

## What “interested” means

One row is one user–game pair: a specific user reviewing a specific game.

- **Positive / interested:** the user recommended the game (`recommend = true`)
- **Negative / not interested:** the user did not recommend the game (`recommend = false`)

This is an explicit preference label. Negatives are not inferred from games the user never reviewed. The label is post-play satisfaction: the user played the game and then said whether they recommend it.

After cleaning, the modeling table has 52,499 pairs: 46,922 interested (89.4%) and 5,577 not interested (10.6%).

History features use the user's other games only. The target game's own playtime, the review text, and the user and game IDs are not model features.

## Model

The model is L2 logistic regression on 53 features. Numeric features are standardized on the training set. A pair is predicted interested when the probability of interest is at least **0.90**. That cutoff was chosen on training folds because a 0.50 cutoff almost never predicts “not interested.”

The model is interpretable: each feature has a coefficient, and a local explanation is `coefficient × standardized feature value`.

Held-out test results on 10,500 pairs:

| Model | Accuracy | Balanced accuracy | ROC-AUC | Recall, not interested | Precision, not interested |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always predict interested | 0.894 | 0.500 | 0.500 | 0.000 | 0.000 |
| Logistic regression, cutoff 0.90 | 0.608 | 0.623 | 0.672 | 0.642 | 0.162 |

Accuracy alone is a weak score here. Always predicting interested already reaches 89.4% accuracy and never finds a negative case. The model ranks pairs better than chance, and it is not a strong classifier. Many predicted negatives are false alarms.

If the prediction is not interested, the app may change only:

- price
- free-to-play versus paid

This project treats price and free-to-play as the store-changeable fields. Genre, tags, specs, and release year stay fixed. On the test set, 4,430 pairs were predicted not interested. A price discount reversed 88 of them. Making the game free-to-play reversed 2,385 more. Of the 2,473 reversed predictions, about 96% require making a paid game free, which is a larger change than a small discount. Those free-to-play flips leave the Free to Play genre unchanged. If that genre is also added, only 2 of the 2,473 still reverse. The rest could not be reversed with the allowed changes, including 1,301 games that were already free.

## Run locally

Python 3.13 was used for this project. From this folder:

```bash
pip install -r requirements.txt
python analysis/download_data.py
python analysis/step_d_prepare.py
python analysis/step_e_train.py
python -m streamlit run app.py
```

Then open the local URL Streamlit prints.

The processed tables and `models/logreg_pipeline.joblib` are already included, so the prepare and train steps can be skipped and the app can be started directly.

The first app start builds `data/processed/libraries.pkl` from the library file. That cache is large and is not included. Later starts reuse it. The first start can take about 20 to 40 seconds while the library index loads.

Optional checks:

```bash
python analysis/step_c_explore.py
python analysis/step_f_explain.py
python -m unittest tests.test_pipeline tests.test_app_ui -v
```

## App

The browser app lets a person:

1. Pick an existing user and game, or set the game attributes and edit play history
2. See interested / not interested and the probability
3. Read which attributes raised or lowered the chance of interest
4. See price or free-to-play counterfactuals when the prediction is not interested

Example pairs in the app:

- Positive prediction: user `doctr`, The Wolf Among Us. P(interested) = 90.33%, at or above the 0.90 cutoff.
- Negative prediction with a counterfactual: user `js41637`, Euro Truck Simulator 2. P(interested) = 87.71%, below the 0.90 cutoff. This user actually recommended the game. The model still predicts not interested. Making the game free-to-play raises P(interested) to 93.60%.
- Already free: user `DJKamBer`, Unturned. P(interested) = 85.49%, below the 0.90 cutoff. No further store change is allowed.

![Positive prediction for The Wolf Among Us](screenshots/positive_prediction.png)

![Negative prediction for Euro Truck Simulator 2](screenshots/negative_prediction.png)

![Free-to-play counterfactual for Euro Truck Simulator 2](screenshots/negative_counterfactual.png)

## Folder layout

- `report.html` — design decisions, constraints, and limitations
- `app.py` — Streamlit app
- `analysis/` — download, explore, prepare, train, explain, and app helpers
- `data/raw/` — source files
- `data/processed/` — modeling tables
- `models/` — saved logistic regression pipeline
- `docs/` — task definition, data dictionary, model notes, explanation notes
- `tests/` — regression checks
- `screenshots/` — positive prediction, negative prediction, and counterfactual
- `eda/` — exploratory charts used in `report.html`
