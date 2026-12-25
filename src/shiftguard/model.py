"""LightGBM scorer, trained on Train only."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from shiftguard import config


def train_model(
    features: pd.DataFrame,
    labels: np.ndarray,
    holdout: np.ndarray,
    categorical: list[str],
    params: dict | None = None,
) -> lgb.Booster:
    """Fit on the early part of Train; stop early on Train's own trailing holdout."""
    fit_set = lgb.Dataset(
        features[~holdout], labels[~holdout], categorical_feature=categorical, free_raw_data=True
    )
    stop_set = lgb.Dataset(features[holdout], labels[holdout], reference=fit_set)
    return lgb.train(
        config.LGBM_PARAMS | (params or {}),
        fit_set,
        num_boost_round=config.MAX_ROUNDS,
        valid_sets=[stop_set],
        valid_names=["train_holdout"],
        callbacks=[
            lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(100),
        ],
    )


def gain_importance(model: lgb.Booster) -> pd.DataFrame:
    gain = model.feature_importance("gain")
    table = pd.DataFrame({"feature": model.feature_name(), "gain": gain})
    table["gain_share"] = table["gain"] / max(gain.sum(), 1e-12)
    return table.sort_values("gain", ascending=False, ignore_index=True)
