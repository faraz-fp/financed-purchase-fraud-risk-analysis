# Fraud Detection in Financed Purchases

An independent analysis of a BNP Paribas Personal Finance challenge hosted on ENS Challenge Data. The project explores how information about financed-purchase baskets can help prioritize applications for fraud review.

This is a personal project based on a public challenge. It was not commissioned or endorsed by BNP Paribas, and it does not represent work performed at the bank.

## Research question

Can basket information help identify applications flagged as fraudulent, while keeping the number of cases sent for review manageable?

The task concerns **financed purchases**, not general payment-card fraud. Model scores are used here to illustrate review prioritization; a flag is not proof of fraud or a recommendation for an automatic credit decision.

## Data source

The [ENS Challenge Data page](https://challengedata.ens.fr/challenges/104) describes financed purchases from one retail partner and provides a binary `fraud_flag` label: `1` for fraud and `0` for no fraud. Each basket can contain up to 24 described item positions, with fields such as item category, price, manufacturer, model, product code and quantity.

The challenge started on 6 January 2023. That is the challenge's start date, not a confirmed date or location for the underlying observations. Fraud cases are rare, so a model that mainly predicts the majority class can appear accurate while identifying few flagged cases.

Raw challenge data are **not included** in this repository. Access requires an ENS Challenge Data account and registration for the challenge. On the analyst's computer, they remain in `data/raw/`; `.gitignore` prevents Git from tracking them, but it does not make a manual ZIP safe to share. Under the [platform's terms of use](https://challengedata.ens.fr/terms_of_use), study data are subject to the Etalab Open Licence by default unless the provider specifies different terms. Consult the challenge description, downloaded materials and applicable terms before use or redistribution.

## Method

The labeled training data provided by the challenge are divided into stratified training, validation and holdout sets. The validation set is used for model selection; the local holdout is reserved for the final assessment. The review capacities below are fixed illustrative scenarios, not thresholds selected from the local holdout. The challenge's separate, unlabeled test inputs are not used as the local holdout.

The analysis compares a simple dummy baseline with Logistic Regression and HistGradientBoosting. It focuses on:

- **Average precision**, the challenge's precision–recall metric, alongside the positive-class prevalence.
- **Top-k review**, examining how many cases labeled as fraudulent can be found when only a limited number of applications can be reviewed.
- The trade-off between identifying more fraud-labeled cases and sending more non-fraud-labeled applications for review.

A separate group-aware sensitivity analysis keeps records with identical basket features in the same split to assess the influence of repeated baskets. Its results are reported separately from the main random-split results.

### Modelling scope and feature design

The core specification uses 15 interpretable per-basket features: basket size, recorded-price and quantity summaries, within-basket completeness counts, and the first item category. It deliberately excludes ID and does not treat recorded slot-price sums as confirmed purchase spending or multiply recorded prices by quantities without a confirmed field definition.

The project is a controlled comparison of model families, not an attempt to maximize a competition score through a broad hyperparameter search. The boosted-tree configuration is deliberately constrained and fixed (`max_iter=100`, `max_leaf_nodes=15`, `min_samples_leaf=80`) so that the comparison remains reproducible and easy to explain. A future production-oriented study would use a separately documented tuning, calibration, and temporal-validation process.

The notebook also performs a development-only feature audit. In the training partition, two missingness-count features are constant at zero, the occupied-slot / recorded-price-count / recorded-quantity-count fields form one exact-duplicate group, and missing-manufacturer/model counts are exact duplicates. A validation-only ablation that removes five constant or exact-duplicate inputs leaves the boosted model's validation AP unchanged at **0.1022**. The 15-field baseline is kept as the transparent reference specification; the smaller 10-feature version is shown separately as a robustness check, so redundant inputs are not over-interpreted.

## Results

All figures below are local, reproducible results from the challenge's labeled training data. They are not an official challenge score, a leaderboard submission, or evidence of production performance.

| Evaluation | Result |
| --- | --- |
| Labeled applications / fraud-labeled applications | 92,790 / 1,319 (1.42%) |
| Selected model | HistGradientBoosting, selected by validation AP |
| Validation AP: boosting / logistic regression / dummy | 0.1022 / 0.0475 / 0.0142 |
| Local random holdout AP / ROC-AUC | 0.1138 / 0.8257 |
| Top 1% local-review illustration | 37 of 264 fraud-labeled cases found; 19.9% precision, 14.0% recall |
| Top 5% local-review illustration | 81 of 264 found; 8.7% precision, 30.7% recall |
| Random local-holdout baskets already seen in development | 78.7% |
| Grouped-basket sensitivity AP / ROC-AUC | 0.0686 / 0.8133, with 0% exact-basket overlap into its holdout |

### Evaluation at a glance

The random and grouped experiments are complementary, not directly interchangeable: they use different partitions and separately fitted models. The comparison below makes the key robustness caveat visible before interpreting the stronger random-holdout score.

| Diagnostic | Random stratified split | Grouped-basket sensitivity |
| --- | ---: | ---: |
| Holdout applications / fraud labels | 18,558 / 264 | 18,557 / 263 |
| Selected-model validation AP | 0.1022 | 0.0707 |
| Exact holdout baskets seen in development | 78.7% | 0.0% |
| Holdout AP / ROC-AUC | 0.1138 / 0.8257 | 0.0686 / 0.8133 |

### Important generalisation caveat: repeated baskets

Of the 92,790 labelled applications, **73,803 (79.5%)** share an identical full-basket pattern with at least one other application. The random-split local holdout is useful for the main ranking experiment, but **78.7% of its applications have an exact full-basket pattern already present in development data**. This is not direct target leakage and does not prove overfitting by itself, but it makes the random-split result optimistic for genuinely unseen basket patterns.

The separate grouped-basket sensitivity keeps exact basket hashes out of the other partitions. Its holdout AP falls from **0.1138** to **0.0686** while ROC-AUC changes from **0.8257** to **0.8133**. The two experiments use different partitions and separately fitted models, so their difference is a robustness warning—not a precise estimate of a “leakage percentage.” In a portfolio or interview, both results should be presented together.

At the 5% illustration, 231 applications shared the cutoff score and only 135 could fit in the fixed review budget. The displayed count uses stable input order to resolve that tie; another operational tie-break can change the top-k counts. In the labelled evaluation, the 793 applications strictly above the cutoff contain 73 fraud labels; depending on which tied applications fill the remaining 135 positions, the total could range from 73 to 88 rather than the stable-order count of 81. This bound is an evaluation sensitivity, not a rule that uses labels to break ties in practice.

### Main visual evidence

**Validation model comparison.** The boosted model is selected on validation AP only; it is not presented as an optimized competition winner.

![Validation AP comparison](figures/validation_model_comparison.png)

**Review-capacity perspective.** Scores are used to prioritize human review, not to make an automatic fraud finding.

![Review capacity](figures/review_capacity.png)

**Repeated-basket sensitivity.** The grouped-basket experiment is the key caveat for interpreting the stronger random-split holdout result.

![Random versus grouped-basket sensitivity](figures/split_sensitivity_comparison.png)

### Descriptive model signals

Validation-only permutation importance indicates that the first item category and recorded-price summaries have the largest association with ranking quality in this dataset: shuffling `first_item_category`, `sum_recorded_slot_prices`, `max_recorded_slot_price`, or `mean_recorded_slot_prices` lowers validation AP by approximately 0.0647, 0.0604, 0.0568, and 0.0394 respectively. These are predictive associations within this experiment, not causal explanations of fraud; correlated price summaries should be interpreted jointly rather than as independent drivers.

![Validation-only permutation importance](figures/validation_permutation_importance.png)

## Run the project

### 1. Obtain the data

1. Create an account or sign in to [ENS Challenge Data](https://challengedata.ens.fr/challenges/104), then register for the challenge as an individual participant.
2. In the challenge's **Fichiers / Files** section, download the training input file (`X_train`) and training label file (`Y_train`). The downloaded filenames may contain additional characters.
3. Inside the project folder, create `data/raw/` if necessary. Copy the two files there and rename the local copies to:

   ```text
   data/raw/X_train.csv
   data/raw/y_train.csv
   ```

4. Optionally download the challenge's test input file and save a local copy as `data/raw/X_test.csv`. Its labels are hidden by the challenge platform; it is not required for the local labeled evaluation.

The notebook does not sign in, download the dataset or install packages automatically. Do not commit the raw data or row-level predictions to the repository.

### 2. Set up the environment

From the project directory, create and activate a Python environment, then install the dependencies explicitly. The project was executed with Python 3.13.9:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook fraud-detection.ipynb
```

On Windows PowerShell, use `./.venv/Scripts/Activate.ps1`; on Command Prompt, use `.venv\Scripts\activate.bat`. Run the notebook cells in order. Dependencies are pinned in `requirements.txt`.

Optionally, check the synthetic unit tests with:

```bash
python -m unittest discover -s tests -v
```

## Project structure

```text
.
├── data/raw/                 # local challenge data; not versioned
├── figures/                  # project visualizations
├── reports/aggregates/       # reviewed aggregate outputs
├── src/fraud_analysis.py     # analysis functions
├── tests/                    # synthetic checks; never read raw challenge data
├── fraud-detection.ipynb     # analysis notebook
├── STUDY_GUIDE_FA.md         # concise Persian review/interview guide
├── requirements.txt
└── README.md
```

## Limitations and responsible use

- The data come from one partner. The observation period and geography are not specified on the challenge page, and a random split does not demonstrate performance on future applications.
- Exact basket repetition is substantial. The grouped-basket sensitivity is more conservative for unseen basket patterns, but it is still not a time, customer, store, or fraud-network split.
- Empty item positions are a structural feature of the basket layout; missing values can also occur within populated positions. The 24-position limit may not describe every item in larger baskets.
- Results depend on the dataset's labels and class balance. Scores are not validated production probabilities, and a threshold or review capacity chosen here is illustrative. A broad hyperparameter search, probability calibration, and formal cost optimization were intentionally outside this project's scope.
- Basket characteristics may act as proxies for customer attributes. The available features do not by themselves establish fairness across demographic groups. Review decisions should remain subject to appropriate human oversight.

## Attribution

Dataset and challenge: [How to detect a niche of fraudsters? — BNP Paribas Personal Finance, ENS Challenge Data](https://challengedata.ens.fr/challenges/104).
