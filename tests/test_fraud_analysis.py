"""Small synthetic tests; these never read or modify the challenge files."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.fraud_analysis import (
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    RAW_BASKET_COLUMNS,
    SLOT_COUNT,
    SLOT_PREFIXES,
    basket_diagnostics,
    basket_hashes,
    basket_overlap_diagnostics,
    evaluate_holdout,
    evaluate_scores,
    fit_and_select_models,
    load_challenge_data,
    make_basket_features,
    predict_risk_scores,
    split_grouped_sensitivity,
    split_labeled_data,
)


def make_input(n: int = 200) -> tuple[pd.DataFrame, pd.Series]:
    """Create unique, labelled baskets with one occupied slot each."""
    values = {"ID": [f"case-{i}" for i in range(n)]}
    for prefix in SLOT_PREFIXES:
        for slot in range(1, SLOT_COUNT + 1):
            values[f"{prefix}{slot}"] = [None] * n
    values["item1"] = ["category-a" if i % 3 == 0 else "category-b" for i in range(n)]
    values["cash_price1"] = [float(i + 1) for i in range(n)]
    values["make1"] = ["maker"] * n
    values["model1"] = ["model"] * n
    values["goods_code1"] = ["code"] * n
    values["Nbr_of_prod_purchas1"] = [1] * n
    values["Nb_of_items"] = [1] * n
    X = pd.DataFrame(values)
    y = pd.Series([int(i % 5 == 0) for i in range(n)], name="fraud_flag")
    return X, y


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.folder = Path(self.temp.name)
        self.X, self.y = make_input(20)
        self.X.to_csv(self.folder / "X_train.csv", index=False)
        # The labels deliberately appear in reverse order, and contain the
        # challenge's extra index field. Neither position nor index is a key.
        labels = pd.DataFrame(
            {"index": np.arange(len(self.y)), "ID": self.X["ID"], "fraud_flag": self.y}
        ).iloc[::-1]
        labels.to_csv(self.folder / "y_train.csv", index=False)

    def tearDown(self):
        self.temp.cleanup()

    def test_aligns_on_id_and_treats_competition_test_as_optional(self):
        X, y, competition = load_challenge_data(self.folder)
        self.assertIsNone(competition)
        self.assertEqual(X.shape, self.X.shape)
        np.testing.assert_array_equal(y.to_numpy(), self.y.to_numpy())
        self.assertEqual(y.name, "fraud_flag")

        X_test = self.X.iloc[:3].copy()
        X_test["ID"] = ["official-1", "official-2", "official-3"]
        X_test.to_csv(self.folder / "X_test.csv", index=False)
        _, _, competition = load_challenge_data(self.folder)
        self.assertEqual(len(competition), 3)
        self.assertNotIn("fraud_flag", competition.columns)

    def test_duplicate_and_unmatched_ids_are_rejected(self):
        labels = pd.read_csv(self.folder / "y_train.csv")
        labels.loc[0, "ID"] = labels.loc[1, "ID"]
        labels.to_csv(self.folder / "y_train.csv", index=False)
        with self.assertRaisesRegex(ValueError, "duplicate IDs"):
            load_challenge_data(self.folder)

        labels.loc[0, "ID"] = "unknown-id"
        labels.to_csv(self.folder / "y_train.csv", index=False)
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            load_challenge_data(self.folder)

    def test_missing_ids_and_unintended_target_in_features_are_rejected(self):
        modified = self.X.copy()
        modified.loc[0, "ID"] = None
        modified.to_csv(self.folder / "X_train.csv", index=False)
        with self.assertRaisesRegex(ValueError, "missing IDs"):
            load_challenge_data(self.folder)

        modified = self.X.copy()
        modified["fraud_flag"] = self.y
        modified.to_csv(self.folder / "X_train.csv", index=False)
        with self.assertRaisesRegex(ValueError, "must not contain the target"):
            load_challenge_data(self.folder)

    def test_invalid_targets_and_overlapping_official_ids_are_rejected(self):
        labels = pd.read_csv(self.folder / "y_train.csv")
        labels.loc[0, "fraud_flag"] = 2
        labels.to_csv(self.folder / "y_train.csv", index=False)
        with self.assertRaisesRegex(ValueError, "binary"):
            load_challenge_data(self.folder)

        labels.loc[0, "fraud_flag"] = 0
        labels.to_csv(self.folder / "y_train.csv", index=False)
        self.X.iloc[:2].to_csv(self.folder / "X_test.csv", index=False)
        with self.assertRaisesRegex(ValueError, "shares .* IDs"):
            load_challenge_data(self.folder)


class BasketTests(unittest.TestCase):
    def test_occupied_slots_missingness_zero_and_counts_are_distinct(self):
        X, y = make_input(3)
        X.loc[0, "cash_price1"] = 0
        X.loc[0, "item2"] = "second item"
        X.loc[0, "cash_price2"] = 10
        X.loc[0, "Nbr_of_prod_purchas2"] = 1
        X.loc[0, "Nb_of_items"] = 5
        X.loc[0, "item3"] = "  "  # Blank text is not an occupied slot.
        X["fraud_flag"] = y  # Extra input cannot become a feature.
        features = make_basket_features(X)
        self.assertEqual(tuple(features.columns), MODEL_FEATURES)
        self.assertNotIn("ID", features.columns)
        self.assertNotIn("fraud_flag", features.columns)
        self.assertEqual(features.loc[0, "occupied_slots"], 2)
        self.assertEqual(features.loc[0, "reported_item_count"], 5)
        self.assertEqual(features.loc[0, "sum_recorded_quantities"], 2)
        self.assertEqual(features.loc[0, "sum_recorded_slot_prices"], 10)
        self.assertEqual(features.loc[0, "zero_recorded_price_count"], 1)
        self.assertEqual(features.loc[0, "missing_make_in_occupied_slots"], 1)
        self.assertEqual(features.loc[0, "missing_model_in_occupied_slots"], 1)
        self.assertEqual(features.loc[0, "missing_price_in_occupied_slots"], 0)

        # A wholly empty basket has no recorded prices, not a zero price.
        X.loc[1, list(RAW_BASKET_COLUMNS)] = None
        empty = make_basket_features(X.iloc[[1]])
        self.assertEqual(empty.iloc[0]["occupied_slots"], 0)
        self.assertTrue(pd.isna(empty.iloc[0]["sum_recorded_slot_prices"]))
        self.assertEqual(empty.iloc[0]["missing_make_in_occupied_slots"], 0)

    def test_aggregate_diagnostics_do_not_remove_identical_baskets(self):
        X, _ = make_input(10)
        X.loc[1, list(RAW_BASKET_COLUMNS)] = X.loc[0, list(RAW_BASKET_COLUMNS)].to_numpy()
        X.loc[0, "cash_price1"] = 0
        X.loc[1, "cash_price1"] = 0
        summary = basket_diagnostics(X)
        self.assertEqual(summary["n_rows"], 10)
        self.assertEqual(summary["unique_basket_hashes"], 9)
        self.assertEqual(summary["rows_with_duplicate_basket_hash"], 2)
        self.assertEqual(summary["duplicate_basket_hashes_after_first"], 1)
        self.assertEqual(summary["zero_recorded_price_values"], 2)


class SplitAndMetricTests(unittest.TestCase):
    def test_random_split_is_stratified_and_disjoint(self):
        X, y = make_input()
        splits = split_labeled_data(X, y)
        self.assertEqual((len(splits.X_train), len(splits.X_validation), len(splits.X_holdout)), (120, 40, 40))
        for part in (splits.y_train, splits.y_validation, splits.y_holdout):
            self.assertAlmostEqual(part.mean(), 0.2)
        self.assertTrue(set(splits.X_train.index).isdisjoint(splits.X_validation.index))
        self.assertTrue(set(splits.X_train.index).isdisjoint(splits.X_holdout.index))
        self.assertTrue(set(splits.X_validation.index).isdisjoint(splits.X_holdout.index))
        with self.assertRaisesRegex(ValueError, "indexes are not aligned"):
            split_labeled_data(X, y.iloc[::-1])

    def test_grouped_sensitivity_keeps_identical_baskets_in_one_split(self):
        X, y = make_input(250)
        for i in range(25):
            X.loc[200 + i, list(RAW_BASKET_COLUMNS)] = X.loc[i, list(RAW_BASKET_COLUMNS)].to_numpy()
        self.assertEqual(int(basket_hashes(X).duplicated().sum()), 25)
        splits = split_grouped_sensitivity(X, y)
        train = set(basket_hashes(splits.X_train))
        validation = set(basket_hashes(splits.X_validation))
        holdout = set(basket_hashes(splits.X_holdout))
        self.assertTrue(train.isdisjoint(validation))
        self.assertTrue(train.isdisjoint(holdout))
        self.assertTrue(validation.isdisjoint(holdout))
        diagnostics = basket_overlap_diagnostics(splits)
        self.assertEqual(diagnostics["validation_seen_in_train"], 0)
        self.assertEqual(diagnostics["holdout_seen_in_train_or_validation"], 0)

    def test_grouped_sensitivity_is_repeatable_for_uneven_pure_class_groups(self):
        """Each partition keeps both classes despite highly uneven groups.

        This layout exposed the scikit-learn 1.6.x ``shuffle=True`` issue:
        five large all-fraud baskets and fifteen smaller non-fraud baskets
        could leave one fold with no fraud cases.  Relabelling before an
        unshuffled grouped split keeps group counts and memberships aligned.
        """
        group_sizes = [20] * 5 + [5] * 15
        group_labels = [1] * 5 + [0] * 15
        X, _ = make_input(sum(group_sizes))
        labels: list[int] = []
        start = 0
        for group_number, (size, label) in enumerate(zip(group_sizes, group_labels)):
            rows = list(range(start, start + size))
            prefix = "fraud" if label else "clear"
            X.loc[rows, "item1"] = f"{prefix}-{group_number}"
            X.loc[rows, "cash_price1"] = float(1000 + group_number)
            X.loc[rows, "goods_code1"] = f"{prefix}-code-{group_number}"
            labels.extend([label] * size)
            start += size
        y = pd.Series(labels, index=X.index, name="fraud_flag")

        first = split_grouped_sensitivity(X, y, random_state=42)
        second = split_grouped_sensitivity(X, y, random_state=42)

        for first_part, second_part in (
            (first.X_train, second.X_train),
            (first.X_validation, second.X_validation),
            (first.X_holdout, second.X_holdout),
        ):
            self.assertListEqual(first_part.index.tolist(), second_part.index.tolist())
        for part in (first.y_train, first.y_validation, first.y_holdout):
            self.assertEqual(part.nunique(), 2)

        train_hashes = set(basket_hashes(first.X_train))
        validation_hashes = set(basket_hashes(first.X_validation))
        holdout_hashes = set(basket_hashes(first.X_holdout))
        self.assertTrue(train_hashes.isdisjoint(validation_hashes))
        self.assertTrue(train_hashes.isdisjoint(holdout_hashes))
        self.assertTrue(validation_hashes.isdisjoint(holdout_hashes))

    def test_top_k_ties_keep_original_order_and_expose_ambiguity(self):
        y = [1, 0, 1, 1, 0, 0, 0, 0, 1, 0]
        scores = [0.9, 0.8, 0.8, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
        result = evaluate_scores(y, scores, review_fractions=(0.3,))
        row = result["top_k"].iloc[0]
        self.assertEqual(row["n_reviewed"], 3)
        self.assertEqual(row["true_positives"], 2)
        self.assertEqual(row["false_alerts"], 1)
        self.assertAlmostEqual(row["precision_at_k"], 2 / 3)
        self.assertAlmostEqual(row["recall_at_k"], 0.5)
        self.assertEqual(row["n_equal_at_cutoff"], 3)
        self.assertEqual(row["n_equal_selected"], 2)
        self.assertEqual(row["n_equal_not_selected"], 1)
        with self.assertRaisesRegex(ValueError, "review fraction"):
            evaluate_scores(y, scores, review_fractions=(0,))

    def test_constant_score_baseline_ap_equals_prevalence(self):
        y = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0]
        result = evaluate_scores(y, [0.2] * len(y))
        self.assertAlmostEqual(result["average_precision"], 0.2)
        self.assertAlmostEqual(result["roc_auc"], 0.5)
        self.assertEqual(result["top_k"].iloc[0]["n_equal_not_selected"], 9)
        with self.assertRaisesRegex(ValueError, "Both target classes"):
            evaluate_scores([0, 0], [0.1, 0.2])


class ModelTests(unittest.TestCase):
    def test_training_and_selection_do_not_use_holdout(self):
        X, y = make_input(200)
        splits = split_labeled_data(X, y)
        selection = fit_and_select_models(splits)
        self.assertEqual(set(selection.models), {"dummy", "logistic_regression", "hist_gradient_boosting"})
        self.assertIn(selection.selected_name, selection.models)
        self.assertEqual(len(selection.validation_results), 3)
        baseline = selection.validation_results.set_index("model").loc["dummy"]
        self.assertAlmostEqual(baseline["average_precision"], splits.y_validation.mean())

        # Even changing holdout labels to a single class cannot alter selection.
        changed = replace(splits, y_holdout=splits.y_holdout * 0)
        again = fit_and_select_models(changed)
        pd.testing.assert_frame_equal(selection.validation_results, again.validation_results)
        self.assertEqual(selection.selected_name, again.selected_name)

        holdout = evaluate_holdout(selection, splits)
        self.assertEqual(holdout["n_cases"], len(splits.X_holdout))
        self.assertEqual(holdout["model_name"], selection.selected_name)
        self.assertEqual(len(predict_risk_scores(selection.selected_model, splits.X_holdout)), len(splits.X_holdout))

    def test_preprocessing_fits_only_training_features_without_id_or_target(self):
        X, y = make_input(200)
        splits = split_labeled_data(X, y)
        # An extreme validation-only value must not affect training imputation.
        changed_validation = splits.X_validation.copy()
        changed_validation.loc[:, "cash_price1"] = 1e12
        modified = replace(splits, X_validation=changed_validation)
        selection = fit_and_select_models(modified)
        for model in selection.models.values():
            self.assertNotIn("ID", model.feature_names_in_)
            self.assertNotIn("fraud_flag", model.feature_names_in_)
            self.assertEqual(tuple(model.feature_names_in_), MODEL_FEATURES)
            transformer = model.named_steps["preprocess"].named_transformers_["numeric"]
            fitted_median = transformer.named_steps["imputer"].statistics_[
                NUMERIC_FEATURES.index("sum_recorded_slot_prices")
            ]
            expected = make_basket_features(splits.X_train)["sum_recorded_slot_prices"].median()
            self.assertEqual(fitted_median, expected)


if __name__ == "__main__":
    unittest.main()
