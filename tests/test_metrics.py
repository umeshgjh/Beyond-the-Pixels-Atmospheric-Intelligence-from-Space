"""Masked MCRMSE: missing labels are handled independently per target."""

import numpy as np
import pandas as pd
import pytest

from obscura.baselines import TrainMeanModel
from obscura.metrics import masked_rmse_per_target, mcrmse, score_frame

nan = np.nan


def test_hand_computed_example_with_independent_masks():
    y_true = np.array([
        [1.0, nan, 0.0],
        [nan, 2.0, 0.0],
        [3.0, 4.0, nan],
    ])
    y_pred = np.array([
        [0.0, 100.0, 1.0],   # col 1 error here must be ignored (label missing)
        [999.0, 0.0, 1.0],   # col 0 error here must be ignored
        [3.0, 4.0, -50.0],   # col 2 error here must be ignored
    ])
    rmse, n = masked_rmse_per_target(y_true, y_pred)
    np.testing.assert_array_equal(n, [2, 2, 2])
    np.testing.assert_allclose(rmse, [np.sqrt(1 / 2), np.sqrt(4 / 2), 1.0])
    assert mcrmse(y_true, y_pred) == pytest.approx((np.sqrt(0.5) + np.sqrt(2) + 1) / 3)


def test_missing_in_one_target_does_not_drop_row_from_others():
    rng = np.random.default_rng(0)
    y_true = rng.normal(size=(50, 2))
    y_pred = rng.normal(size=(50, 2))
    full, _ = masked_rmse_per_target(y_true, y_pred)
    y_true_masked = y_true.copy()
    y_true_masked[:25, 0] = nan  # hide half of target 0 only
    masked, n = masked_rmse_per_target(y_true_masked, y_pred)
    assert n.tolist() == [25, 50]
    assert masked[1] == pytest.approx(full[1])  # target 1 is untouched
    assert masked[0] == pytest.approx(np.sqrt(np.mean((y_true[25:, 0] - y_pred[25:, 0]) ** 2)))


def test_equals_rmse_on_labelled_subset():
    rng = np.random.default_rng(1)
    y_true = rng.normal(size=(200, 5))
    y_true[rng.random((200, 5)) < 0.4] = nan
    y_pred = rng.normal(size=(200, 5))
    rmse, _ = masked_rmse_per_target(y_true, y_pred)
    for j in range(5):
        m = ~np.isnan(y_true[:, j])
        assert rmse[j] == pytest.approx(np.sqrt(np.mean((y_true[m, j] - y_pred[m, j]) ** 2)))


def test_values_at_missing_positions_are_irrelevant():
    rng = np.random.default_rng(2)
    y_true = rng.normal(size=(30, 3))
    y_true[rng.random((30, 3)) < 0.5] = nan
    p1 = rng.normal(size=(30, 3))
    p2 = p1.copy()
    p2[np.isnan(y_true)] = 1e6
    assert mcrmse(y_true, p1) == pytest.approx(mcrmse(y_true, p2))


def test_perfect_prediction_scores_zero():
    y = np.array([[1.0, nan], [nan, 2.0], [3.0, 4.0]])
    assert mcrmse(y, np.nan_to_num(y)) == 0.0


def test_fully_missing_target():
    y_true = np.array([[1.0, nan], [2.0, nan]])
    y_pred = np.array([[1.0, 0.0], [3.0, 0.0]])
    rmse, n = masked_rmse_per_target(y_true, y_pred)
    assert n.tolist() == [2, 0] and np.isnan(rmse[1])
    with pytest.raises(ValueError, match="no labelled rows"):
        mcrmse(y_true, y_pred)
    assert mcrmse(y_true, y_pred, allow_empty_targets=True) == pytest.approx(np.sqrt(0.5))


def test_rejects_nan_predictions_and_shape_mismatch():
    y = np.zeros((3, 2))
    with pytest.raises(ValueError, match="NaN"):
        mcrmse(y, np.array([[0, 0], [nan, 0], [0, 0]]))
    with pytest.raises(ValueError, match="shape"):
        mcrmse(y, np.zeros((3, 3)))


def test_score_frame_reports_counts():
    yt = pd.DataFrame({"a": [1.0, nan, 3.0], "b": [nan, nan, 1.0]})
    yp = pd.DataFrame({"a": [1.0, 0.0, 1.0], "b": [0.0, 0.0, 0.0]})
    s = score_frame(yt, yp, targets=["a", "b"])
    assert s["n_a"] == 2 and s["n_b"] == 1
    assert s["rmse_a"] == pytest.approx(np.sqrt(2)) and s["rmse_b"] == pytest.approx(1.0)
    assert s["mcrmse"] == pytest.approx((np.sqrt(2) + 1) / 2)


def test_train_mean_ignores_missing_per_target():
    Y = pd.DataFrame({"a": [1.0, nan, 3.0, nan], "b": [10.0, 20.0, 30.0, 40.0]})
    model = TrainMeanModel().fit(pd.DataFrame(index=Y.index), Y)
    np.testing.assert_allclose(model.mean_, [2.0, 25.0])
    pred = model.predict(pd.DataFrame(index=range(3)))
    assert pred.shape == (3, 2) and np.isfinite(pred).all()


def test_train_mean_rejects_fully_unlabelled_target():
    Y = pd.DataFrame({"a": [1.0, 2.0], "b": [nan, nan]})
    with pytest.raises(ValueError, match="no labelled rows"):
        TrainMeanModel().fit(pd.DataFrame(index=Y.index), Y)
