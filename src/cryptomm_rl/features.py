"""Feature engineering: state aggregation for the tabular Q agent."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NUMERIC_FEATURES = [
    "spread", "vol_imbalance", "queue_depth_bid", "queue_depth_ask",
    "sigma_short", "last_trade_size",
]

# State discretization for the tabular Q agent
INVENTORY_BANDS = np.array([-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20])
VOL_BANDS_QUANTILES = np.array([0.0, 0.20, 0.40, 0.60, 0.80, 1.0])


def build_feature_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[("num", StandardScaler(), NUMERIC_FEATURES)],
        remainder="drop",
    )
    return Pipeline(steps=[("pre", pre)])


def discretize_inventory(q: float) -> int:
    """Map inventory q (BTC) to a band index in [0, 8]."""
    idx = int(np.searchsorted(INVENTORY_BANDS, q, side="right") - 1)
    return int(np.clip(idx, 0, len(INVENTORY_BANDS) - 1))


def discretize_vol(sigma: float, sigma_quantiles: np.ndarray) -> int:
    """Map sigma to a vol-bucket index in [0, 4] given the quantile thresholds."""
    idx = int(np.searchsorted(sigma_quantiles, sigma, side="right") - 1)
    return int(np.clip(idx, 0, len(sigma_quantiles) - 2))


def build_vol_quantiles(sigma_series: pd.Series) -> np.ndarray:
    """Compute quantile thresholds for sigma so we can discretize at inference."""
    return sigma_series.quantile(VOL_BANDS_QUANTILES).to_numpy()
