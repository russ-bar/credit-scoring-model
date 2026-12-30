import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from src.preprocessing import CappingTransformer, build_preprocessor


def test_fit_learns_caps_for_selected_cols():

    training_data = pd.DataFrame(
        {"x": [1, 2, 3, 4], "y": [0, 0.5, 3, 5], "z": [-1, 0, 2, 3]}
    )

    transformer = CappingTransformer(cols=["x", "y"], percentile=0.5)
    transformer.fit(training_data)

    # median x: (2 + 3) / 2 = 2.5
    # median y: (0.5 + 3) / 2 = 1.75
    assert transformer.caps_ == pytest.approx({"x": 2.5, "y": 1.75})


def test_transform_caps_values_above_thresholds_in_selected_cols():

    training_data = pd.DataFrame(
        {"x": [1, 2, 3, 4], "y": [0, 0.5, 3, 5], "z": [-1, 0, 2, 3]}
    )

    expected = pd.DataFrame(
        {"x": [1, 2, 2.5, 2.5], "y": [0, 0.5, 1.75, 1.75], "z": [-1, 0, 2, 3]}
    )

    transformer = CappingTransformer(cols=["x", "y"], percentile=0.5)
    transformer.fit(training_data)
    result = transformer.transform(training_data)

    pd.testing.assert_frame_equal(result, expected)


def test_transform_uses_caps_from_fit_on_new_data():

    training_data = pd.DataFrame(
        {"x": [1, 2, 3, 4], "y": [0, 0.5, 3, 5], "z": [-1, 0, 2, 3]}
    )

    new_data = pd.DataFrame(
        {"x": [1, 2, 8, 10], "y": [2, 3.5, 7, 15], "z": [0, -2, 1, 4]}
    )

    # caps from training data: x = 2.5, y = 1.75
    expected = pd.DataFrame(
        {"x": [1, 2, 2.5, 2.5], "y": [1.75, 1.75, 1.75, 1.75], "z": [0, -2, 1, 4]}
    )

    transformer = CappingTransformer(cols=["x", "y"], percentile=0.5)
    transformer.fit(training_data)
    result = transformer.transform(new_data)

    pd.testing.assert_frame_equal(result, expected)


def test_transform_does_not_change_nan():

    training_data = pd.DataFrame(
        {"x": [1, 2, 3, 4], "y": [0, 0.5, 3, 5], "z": [-1, 0, 2, 3]}
    )

    new_data = pd.DataFrame(
        {"x": [np.nan, 2, 8, 10], "y": [2, np.nan, 7, 15], "z": [0, -2, 1, 4]}
    )

    expected = pd.DataFrame(
        {
            "x": [np.nan, 2, 2.5, 2.5],
            "y": [1.75, np.nan, 1.75, 1.75],
            "z": [0, -2, 1, 4],
        }
    )

    transformer = CappingTransformer(cols=["x", "y"], percentile=0.5)
    transformer.fit(training_data)
    result = transformer.transform(new_data)

    pd.testing.assert_frame_equal(result, expected)


def test_fit_skips_nan_in_caps_calculation():

    training_data = pd.DataFrame(
        {"x": [1, 2, np.nan, 4], "y": [np.nan, 0.5, 3, 5], "z": [-1, 0, 2, 3]}
    )

    transformer = CappingTransformer(cols=["x", "y"], percentile=0.5)
    transformer.fit(training_data)

    # median x without NaN from [1, 2, 4] = 2
    # median y without NaN from [0.5, 3, 5] = 3
    assert transformer.caps_ == pytest.approx({"x": 2, "y": 3})


def test_transform_does_not_modify_input_data():

    training_data = pd.DataFrame(
        {"x": [1, 2, 3, 4], "y": [0, 0.5, 3, 5], "z": [-1, 0, 2, 3]}
    )

    new_data = pd.DataFrame(
        {"x": [1, 2, 8, 10], "y": [2, 3.5, 7, 15], "z": [0, -2, 1, 4]}
    )

    transformer = CappingTransformer(cols=["x", "y"], percentile=0.5)
    transformer.fit(training_data)

    new_data_before = new_data.copy()

    transformer.transform(new_data)

    pd.testing.assert_frame_equal(new_data, new_data_before)


def test_transform_before_fit_raises_not_fitted_error():
    data = pd.DataFrame({"x": [1, 2, 3, 4], "y": [0, 0.5, 3, 5], "z": [-1, 0, 2, 3]})
    transformer = CappingTransformer(cols=["x", "y"], percentile=0.5)

    with pytest.raises(NotFittedError):
        transformer.transform(data)


def test_build_preprocessor_caps_imputes_and_keeps_col_names():

    training_data = pd.DataFrame(
        {"x": [1, 2, 3, 4, np.nan], "y": [0, np.nan, 3, 5, 10], "z": [-1, 0, 2, 3, 1]}
    )

    preprocessor = build_preprocessor(
        cols_to_cap=["x"], numeric_cols=["x", "y"], percentile=0.5
    ).set_output(transform="pandas")

    result = preprocessor.fit_transform(training_data)

    # cap (median) for x = (2 + 3) / 2 = 2.5
    # after capping x = [1, 2, 2.5, 2.5, np.nan]
    # median for imputing x = (2 + 2.5) / 2 = 2.25
    # median for imputing y = (3 + 5) / 2 = 4
    expected = pd.DataFrame(
        {
            "x": [1, 2, 2.5, 2.5, 2.25],
            "y": [0.0, 4.0, 3.0, 5.0, 10.0],
            "z": [-1, 0, 2, 3, 1],
        }
    )

    pd.testing.assert_frame_equal(result, expected)
