"""Basket-fraud analysis helpers for the ENS / BNP Paribas PF challenge.

The public challenge's label describes fraud in financed purchases, not card
payment fraud.  All inputs are read-only: this module never writes raw data,
submits predictions, or contacts the challenge website.

``cash_price`` is aggregated as a *recorded slot price*.  Its sum is not
presented as the actual amount spent, and it is never multiplied by quantity
without a confirmed definition of those fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ID_COLUMN = "ID"
TARGET_COLUMN = "fraud_flag"
SLOT_COUNT = 24
SLOT_PREFIXES = (
    "item",
    "cash_price",
    "make",
    "model",
    "goods_code",
    "Nbr_of_prod_purchas",
)
RAW_BASKET_COLUMNS = tuple(
    f"{prefix}{slot}"
    for prefix in SLOT_PREFIXES
    for slot in range(1, SLOT_COUNT + 1)
) + ("Nb_of_items",)

NUMERIC_FEATURES = (
    "reported_item_count",
    "occupied_slots",
    "recorded_price_count",
    "missing_price_in_occupied_slots",
    "sum_recorded_slot_prices",
    "mean_recorded_slot_prices",
    "max_recorded_slot_price",
    "zero_recorded_price_count",
    "recorded_quantity_count",
    "missing_quantity_in_occupied_slots",
    "sum_recorded_quantities",
    "max_recorded_quantity",
    "missing_make_in_occupied_slots",
    "missing_model_in_occupied_slots",
)
CATEGORICAL_FEATURES = ("first_item_category",)
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass(frozen=True)
class DatasetSplits:
    """Separate model-development and final-evaluation partitions.

    ``X_holdout`` is a local holdout from the labelled challenge training
    file.  It is not the site's separate, normally unlabelled X_test file.
    """

    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_holdout: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_holdout: pd.Series


@dataclass(frozen=True)
class ModelSelection:
    """Models fitted on training data and selected on validation AP only."""

    selected_name: str
    selected_model: Pipeline
    models: Mapping[str, Pipeline]
    validation_results: pd.DataFrame


def _require_unique_columns(frame: pd.DataFrame, description: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{description} must be a pandas DataFrame.")
    if frame.columns.duplicated().any():
        raise ValueError(f"{description} contains duplicate column names.")


def _require_raw_schema(frame: pd.DataFrame) -> None:
    _require_unique_columns(frame, "Basket input")
    missing = [name for name in RAW_BASKET_COLUMNS if name not in frame.columns]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"Basket input is missing {len(missing)} required columns "
            f"(first: {preview})."
        )


def _checked_ids(frame: pd.DataFrame, description: str) -> pd.Series:
    _require_unique_columns(frame, description)
    if ID_COLUMN not in frame.columns:
        raise ValueError(f"{description} must contain an {ID_COLUMN} column.")
    ids = frame[ID_COLUMN].astype("string")
    missing = ids.isna() | ids.str.strip().eq("").fillna(False)
    if missing.any():
        raise ValueError(f"{description} has {int(missing.sum())} missing IDs.")
    duplicate_count = int(ids.duplicated().sum())
    if duplicate_count:
        raise ValueError(f"{description} has {duplicate_count} duplicate IDs.")
    return ids


def _checked_target(y: Sequence, expected_index: pd.Index | None = None) -> pd.Series:
    """Validate binary labels without silently changing row alignment."""
    if isinstance(y, pd.Series):
        if expected_index is not None and not y.index.equals(expected_index):
            raise ValueError("Feature and target indexes are not aligned.")
        result = y.copy()
    else:
        values = np.asarray(y)
        if values.ndim != 1:
            raise ValueError("Target must be one-dimensional.")
        if expected_index is not None and len(values) != len(expected_index):
            raise ValueError("Feature and target lengths differ.")
        result = pd.Series(values, index=expected_index)
    if result.empty:
        raise ValueError("Target must not be empty.")
    numeric = pd.to_numeric(result, errors="coerce")
    if numeric.isna().any() or not numeric.isin([0, 1]).all():
        raise ValueError("Target must contain only non-missing binary 0/1 values.")
    return numeric.astype("int8").rename(TARGET_COLUMN)


def load_challenge_data(
    data_dir: str | Path = "data/raw",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame | None]:
    """Read and safely align the challenge files by unique, non-missing ID.

    Required files are ``X_train.csv`` and ``y_train.csv``. ``X_test.csv`` is
    optional and is returned separately, without labels.  The extra ``index``
    field in the supplied label file is deliberately ignored. An exact match
    between the two labelled ID sets is required; IDs are used only to align
    records and are not model features.
    """
    folder = Path(data_dir)
    X = pd.read_csv(folder / "X_train.csv", dtype={ID_COLUMN: "string"}, low_memory=False)
    labels = pd.read_csv(folder / "y_train.csv", dtype={ID_COLUMN: "string"}, low_memory=False)
    X_ids = _checked_ids(X, "X_train")
    label_ids = _checked_ids(labels, "y_train")
    _require_raw_schema(X)
    if TARGET_COLUMN in X.columns:
        raise ValueError("X_train must not contain the target column.")
    if TARGET_COLUMN not in labels.columns:
        raise ValueError(f"y_train must contain {TARGET_COLUMN}.")

    missing_labels = int((~X_ids.isin(label_ids)).sum())
    extra_labels = int((~label_ids.isin(X_ids)).sum())
    if missing_labels or extra_labels:
        raise ValueError(
            "X_train/y_train ID mismatch: "
            f"{missing_labels} feature rows have no label; "
            f"{extra_labels} labels have no feature row."
        )
    X = X.copy()
    X[ID_COLUMN] = X_ids
    labels = labels.copy()
    labels[ID_COLUMN] = label_ids
    aligned = labels.set_index(ID_COLUMN).loc[X_ids, TARGET_COLUMN].to_numpy()
    y = _checked_target(pd.Series(aligned, index=X.index, name=TARGET_COLUMN), X.index)

    competition_path = folder / "X_test.csv"
    X_competition = None
    if competition_path.exists():
        X_competition = pd.read_csv(
            competition_path, dtype={ID_COLUMN: "string"}, low_memory=False
        )
        competition_ids = _checked_ids(X_competition, "X_test")
        _require_raw_schema(X_competition)
        if TARGET_COLUMN in X_competition.columns:
            raise ValueError("X_test must not contain the target column.")
        shared_ids = int(competition_ids.isin(X_ids).sum())
        if shared_ids:
            raise ValueError(f"X_test shares {shared_ids} IDs with X_train.")
        X_competition = X_competition.copy()
        X_competition[ID_COLUMN] = competition_ids
    return X, y, X_competition


def _not_blank(series: pd.Series) -> np.ndarray:
    """Treat missing/blank fields as absent, but preserve numeric zero."""
    if is_numeric_dtype(series.dtype):
        return series.notna().to_numpy(dtype=bool)
    text = series.astype("string").str.strip()
    return (text.notna() & text.ne("").fillna(False)).to_numpy(dtype=bool)


def _numeric_slot_matrix(frame: pd.DataFrame, prefix: str) -> np.ndarray:
    arrays = [
        pd.to_numeric(frame[f"{prefix}{slot}"], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        for slot in range(1, SLOT_COUNT + 1)
    ]
    matrix = np.column_stack(arrays)
    matrix[~np.isfinite(matrix)] = np.nan
    return matrix


def _row_summaries(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(matrix)
    counts = valid.sum(axis=1)
    totals = np.nansum(matrix, axis=1)
    totals[counts == 0] = np.nan
    means = np.divide(
        totals,
        counts,
        out=np.full(len(matrix), np.nan, dtype=float),
        where=counts > 0,
    )
    maxima = np.max(np.where(valid, matrix, -np.inf), axis=1)
    maxima[counts == 0] = np.nan
    return counts, totals, means, maxima


def make_basket_features(X: pd.DataFrame) -> pd.DataFrame:
    """Build fixed, per-basket features without learning from other rows.

    A slot is occupied if any of its six fields is filled. Missing make/model
    values are counted *only inside occupied slots*; empty slots are not
    treated as missing product information. Zero prices remain zero. A sum
    with no observed prices/quantities is missing, not zero. ID, target,
    submission metadata, and other unrecognised columns are never included.
    """
    _require_raw_schema(X)
    masks: dict[str, np.ndarray] = {}
    for prefix in SLOT_PREFIXES:
        masks[prefix] = np.column_stack(
            [_not_blank(X[f"{prefix}{slot}"]) for slot in range(1, SLOT_COUNT + 1)]
        )
    occupied = np.logical_or.reduce(list(masks.values()))
    prices = _numeric_slot_matrix(X, "cash_price")
    quantities = _numeric_slot_matrix(X, "Nbr_of_prod_purchas")
    price_count, price_sum, price_mean, price_max = _row_summaries(prices)
    quantity_count, quantity_sum, _, quantity_max = _row_summaries(quantities)

    reported_items = pd.to_numeric(X["Nb_of_items"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    reported_items[~np.isfinite(reported_items)] = np.nan
    category = X["item1"].astype("string").str.strip()
    category = category.astype(object).where(category.notna() & category.ne(""), np.nan)

    return pd.DataFrame(
        {
            "reported_item_count": reported_items,
            "occupied_slots": occupied.sum(axis=1),
            "recorded_price_count": price_count,
            "missing_price_in_occupied_slots": (occupied & ~np.isfinite(prices)).sum(axis=1),
            "sum_recorded_slot_prices": price_sum,
            "mean_recorded_slot_prices": price_mean,
            "max_recorded_slot_price": price_max,
            "zero_recorded_price_count": (np.isfinite(prices) & (prices == 0)).sum(axis=1),
            "recorded_quantity_count": quantity_count,
            "missing_quantity_in_occupied_slots": (occupied & ~np.isfinite(quantities)).sum(axis=1),
            "sum_recorded_quantities": quantity_sum,
            "max_recorded_quantity": quantity_max,
            "missing_make_in_occupied_slots": (occupied & ~masks["make"]).sum(axis=1),
            "missing_model_in_occupied_slots": (occupied & ~masks["model"]).sum(axis=1),
            "first_item_category": category,
        },
        index=X.index,
    ).loc[:, MODEL_FEATURES]


def _check_split_inputs(X: pd.DataFrame, y: Sequence) -> pd.Series:
    _require_raw_schema(X)
    if not X.index.is_unique:
        raise ValueError("Feature row indexes must be unique before splitting.")
    target = _checked_target(y, X.index)
    if target.nunique() != 2:
        raise ValueError("Both target classes are required for a stratified split.")
    return target


def _splits_from_positions(X: pd.DataFrame, y: pd.Series, train, validation, holdout) -> DatasetSplits:
    return DatasetSplits(
        X_train=X.iloc[train].copy(),
        X_validation=X.iloc[validation].copy(),
        X_holdout=X.iloc[holdout].copy(),
        y_train=y.iloc[train].copy(),
        y_validation=y.iloc[validation].copy(),
        y_holdout=y.iloc[holdout].copy(),
    )


def split_labeled_data(X: pd.DataFrame, y: Sequence, random_state: int = 42) -> DatasetSplits:
    """Create stratified 60% training / 20% validation / 20% holdout splits."""
    target = _check_split_inputs(X, y)
    positions = np.arange(len(X))
    development, holdout = train_test_split(
        positions, test_size=0.20, stratify=target.to_numpy(), random_state=random_state
    )
    train, validation = train_test_split(
        development,
        test_size=0.25,
        stratify=target.iloc[development].to_numpy(),
        random_state=random_state,
    )
    return _splits_from_positions(X, target, train, validation, holdout)


def basket_hashes(X: pd.DataFrame) -> pd.Series:
    """Hash all 145 basket fields, excluding ID, target and row index.

    A basket group is not a customer identifier. Hashing is a practical
    approximation to exact basket equality (64-bit collisions are possible).
    """
    _require_raw_schema(X)
    return pd.util.hash_pandas_object(X.loc[:, RAW_BASKET_COLUMNS], index=False)


def _seeded_group_codes(groups: np.ndarray, random_state: int) -> np.ndarray:
    """Relabel each unique group with a reproducible, random-looking code.

    ``StratifiedGroupKFold`` uses group-code order to resolve some assignment
    ties.  We therefore randomize that order once, while keeping every row of
    a group attached to the same new code.  The splitter itself is then run
    with ``shuffle=False``: in scikit-learn 1.6.x, shuffling inside the
    splitter can separate its shuffled group-count array from the original
    group-code mapping.
    """
    _, group_codes = np.unique(groups, return_inverse=True)
    n_groups = int(group_codes.max()) + 1
    relabel = np.random.RandomState(random_state).permutation(n_groups)
    return relabel[group_codes]


def split_grouped_sensitivity(
    X: pd.DataFrame, y: Sequence, random_state: int = 42
) -> DatasetSplits:
    """Split by full-basket hash for a separate sensitivity analysis.

    Five stratified group folds are created: fold 0 is holdout, fold 1 is
    validation and folds 2-4 are training. Actual row shares and class rates
    can differ from 60/20/20. This avoids identical-basket overlap but does
    not establish separation by customer, time, or fraud network.
    """
    target = _check_split_inputs(X, y)
    if int(target.value_counts().min()) < 5:
        raise ValueError("The grouped split requires at least five rows in each class.")
    groups = basket_hashes(X).to_numpy()
    if pd.Series(groups).nunique() < 5:
        raise ValueError("The grouped split requires at least five distinct baskets.")
    split_groups = _seeded_group_codes(groups, random_state)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=False)
    folds = [test for _, test in splitter.split(X, target.to_numpy(), split_groups)]
    holdout = np.sort(folds[0])
    validation = np.sort(folds[1])
    train = np.sort(np.concatenate(folds[2:]))
    for label, positions in (("training", train), ("validation", validation), ("holdout", holdout)):
        if target.iloc[positions].nunique() != 2:
            raise ValueError(f"The grouped {label} split does not contain both target classes.")
    return _splits_from_positions(X, target, train, validation, holdout)


def basket_diagnostics(X: pd.DataFrame) -> dict[str, int]:
    """Return only aggregate data-quality and basket-duplication counts."""
    features = make_basket_features(X)
    reported = features["reported_item_count"].to_numpy(dtype=float)
    quantities = features["sum_recorded_quantities"].to_numpy(dtype=float)
    slots = features["occupied_slots"].to_numpy(dtype=float)
    comparable_quantities = np.isfinite(reported) & np.isfinite(quantities)
    comparable_slots = np.isfinite(reported)
    quantity_mismatch = comparable_quantities & ~np.isclose(reported, quantities)
    slot_mismatch = comparable_slots & ~np.isclose(reported, slots)
    hashes = basket_hashes(X)
    return {
        "n_rows": int(len(X)),
        "occupied_slots": int(features["occupied_slots"].sum()),
        "zero_recorded_price_values": int(features["zero_recorded_price_count"].sum()),
        "missing_price_in_occupied_slots": int(features["missing_price_in_occupied_slots"].sum()),
        "missing_quantity_in_occupied_slots": int(features["missing_quantity_in_occupied_slots"].sum()),
        "missing_make_in_occupied_slots": int(features["missing_make_in_occupied_slots"].sum()),
        "missing_model_in_occupied_slots": int(features["missing_model_in_occupied_slots"].sum()),
        "reported_vs_quantity_comparable_rows": int(comparable_quantities.sum()),
        "reported_vs_quantity_mismatch_rows": int(quantity_mismatch.sum()),
        "reported_vs_slots_comparable_rows": int(comparable_slots.sum()),
        "reported_vs_slots_mismatch_rows": int(slot_mismatch.sum()),
        "unique_basket_hashes": int(hashes.nunique()),
        "rows_with_duplicate_basket_hash": int(hashes.duplicated(keep=False).sum()),
        "duplicate_basket_hashes_after_first": int(hashes.duplicated().sum()),
    }


def basket_overlap_diagnostics(splits: DatasetSplits) -> dict[str, int | float]:
    """Count basket hashes shared across development and holdout splits."""
    train_hash = basket_hashes(splits.X_train)
    validation_hash = basket_hashes(splits.X_validation)
    holdout_hash = basket_hashes(splits.X_holdout)
    validation_seen = validation_hash.isin(train_hash)
    holdout_seen_train = holdout_hash.isin(train_hash)
    holdout_seen_development = holdout_hash.isin(pd.concat([train_hash, validation_hash]))
    return {
        "n_train": int(len(train_hash)),
        "n_validation": int(len(validation_hash)),
        "n_holdout": int(len(holdout_hash)),
        "validation_seen_in_train": int(validation_seen.sum()),
        "validation_seen_in_train_fraction": float(validation_seen.mean()),
        "holdout_seen_in_train": int(holdout_seen_train.sum()),
        "holdout_seen_in_train_fraction": float(holdout_seen_train.mean()),
        "holdout_seen_in_train_or_validation": int(holdout_seen_development.sum()),
        "holdout_seen_in_train_or_validation_fraction": float(holdout_seen_development.mean()),
    }


def _make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=25, sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, list(NUMERIC_FEATURES)),
            ("category", categorical, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def _positive_probability(model: Pipeline, engineered: pd.DataFrame) -> np.ndarray:
    positions = np.flatnonzero(np.asarray(model.classes_) == 1)
    if len(positions) != 1:
        raise ValueError("The fitted model does not contain the positive class 1.")
    return np.asarray(model.predict_proba(engineered)[:, positions[0]], dtype=float)


def predict_risk_scores(model: Pipeline, raw_X: pd.DataFrame) -> np.ndarray:
    """Return row-ordered model scores; no claim of calibrated probability."""
    return _positive_probability(model, make_basket_features(raw_X))


def evaluate_scores(
    y_true: Sequence,
    scores: Sequence,
    review_fractions: Sequence[float] = (0.01, 0.05),
) -> dict:
    """Evaluate ranking and exact review budgets without using labels to rank.

    The top ``ceil(n * fraction)`` scores are selected. Equal scores are
    resolved by the input's original row order, not by ground-truth labels;
    tie counts are reported because another tie-break can change top-k
    precision and recall. Average precision follows the challenge's specified
    sklearn implementation, rather than trapezoidal PR-curve integration.
    """
    y = _checked_target(y_true).to_numpy(dtype=int)
    if np.unique(y).size != 2:
        raise ValueError("Both target classes are required for AP and ROC evaluation.")
    score = np.asarray(scores, dtype=float)
    if score.ndim != 1 or len(score) != len(y):
        raise ValueError("Scores must be a one-dimensional array aligned with the target.")
    if not np.isfinite(score).all():
        raise ValueError("Scores must all be finite.")
    order = np.argsort(-score, kind="stable")
    positives = int(y.sum())
    records = []
    for fraction in review_fractions:
        fraction = float(fraction)
        if not np.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("Each review fraction must be greater than 0 and at most 1.")
        count = max(1, min(len(y), ceil(len(y) * fraction)))
        chosen = order[:count]
        cutoff = float(score[chosen[-1]])
        tied = score == cutoff
        equal_selected = int(tied[chosen].sum())
        equal_total = int(tied.sum())
        captured = int(y[chosen].sum())
        records.append(
            {
                "review_fraction_requested": fraction,
                "n_reviewed": count,
                "review_fraction_actual": count / len(y),
                "true_positives": captured,
                "false_alerts": count - captured,
                "missed_positives": positives - captured,
                "precision_at_k": captured / count,
                "recall_at_k": captured / positives,
                "cutoff_score": cutoff,
                "n_equal_at_cutoff": equal_total,
                "n_equal_selected": equal_selected,
                "n_equal_not_selected": equal_total - equal_selected,
            }
        )
    return {
        "n_cases": len(y),
        "n_positives": positives,
        "positive_rate": positives / len(y),
        "average_precision": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "top_k": pd.DataFrame.from_records(records),
    }


def fit_and_select_models(splits: DatasetSplits, random_state: int = 42) -> ModelSelection:
    """Fit baseline, logistic and boosted trees; select by validation AP only.

    Numeric imputation/scaling and categorical vocabulary are fitted inside
    each pipeline using training data only. Class-weighted model outputs are
    risk-ranking scores and should not be called calibrated probabilities.
    No holdout data is used by this function.
    """
    y_train = _checked_target(splits.y_train, splits.X_train.index)
    y_validation = _checked_target(splits.y_validation, splits.X_validation.index)
    if y_train.nunique() != 2 or y_validation.nunique() != 2:
        raise ValueError("Both target classes must appear in training and validation.")
    X_train = make_basket_features(splits.X_train)
    X_validation = make_basket_features(splits.X_validation)
    estimators = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=800, random_state=random_state
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=80,
            class_weight="balanced",
            early_stopping=False,
            random_state=random_state,
        ),
    }
    models: dict[str, Pipeline] = {}
    rows = []
    for name, estimator in estimators.items():
        model = Pipeline([("preprocess", _make_preprocessor()), ("model", estimator)])
        model.fit(X_train, y_train)
        validation_scores = _positive_probability(model, X_validation)
        metrics = evaluate_scores(y_validation, validation_scores)
        rows.append(
            {
                "model": name,
                "average_precision": metrics["average_precision"],
                "roc_auc": metrics["roc_auc"],
                "positive_rate": metrics["positive_rate"],
            }
        )
        models[name] = model
    results = pd.DataFrame(rows)
    # idxmax resolves an exact tie using this fixed, simplest-first order.
    selected_name = str(results.loc[results["average_precision"].idxmax(), "model"])
    return ModelSelection(selected_name, models[selected_name], models, results)


def evaluate_holdout(selection: ModelSelection, splits: DatasetSplits) -> dict:
    """Evaluate the already-selected model on the local holdout only."""
    y_holdout = _checked_target(splits.y_holdout, splits.X_holdout.index)
    scores = predict_risk_scores(selection.selected_model, splits.X_holdout)
    metrics = evaluate_scores(y_holdout, scores)
    return {"model_name": selection.selected_name, **metrics}
