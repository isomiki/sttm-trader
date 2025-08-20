import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from core.lib.results import load_backtest_returns, store_processed_results

_RESULTS_YEARS = [2019, 2020, 2021]

logging.basicConfig(level=logging.INFO)


def _load_returns() -> dict[int, pd.Series]:
    returns_map: dict[int, pd.Series] = {}
    for y in _RESULTS_YEARS:
        r = load_backtest_returns(y)
        returns_map[y] = r

    return returns_map


def run_results_calculation(save_to_file: Optional[bool] = False):
    returns_map = _load_returns()
    all_returns = pd.concat(returns_map.values())

    mean: float = all_returns.mean()
    cumulative: float = (1 + all_returns).prod() - 1
    std: float = all_returns.std(ddof=1)
    n_weeks: int = len(all_returns)
    annualized_returns: float = (1 + mean) ** 52 - 1

    if n_weeks < 2 or std == 0:
        raise Exception("Not enough data to compute statistics")

    z_score = mean / (std / np.sqrt(n_weeks))
    p_value = 2 * (1 - norm.cdf(abs(z_score)))

    logging.info(f"Statistics for {_RESULTS_YEARS[0]}-{_RESULTS_YEARS[-1]}")
    logging.info(f"Num weeks: {n_weeks}")
    logging.info(f"Mean weekly return: {mean}")
    logging.info(f"Cumulative returns: {cumulative}")
    logging.info(f"Z-score: {z_score}")
    logging.info(f"P-value (two-sided): {p_value}")
    logging.info(f"Annualized returns: {annualized_returns}")

    if save_to_file:
        statistics_map = {
            "num_weeks": n_weeks,
            "mean": mean,
            "cumulative": cumulative,
            "std": std,
            "z": z_score,
            "p": p_value,
        }
        store_processed_results(statistics_map, _RESULTS_YEARS[0], _RESULTS_YEARS[-1])


if __name__ == "__main__":
    # args = _parse_args(sys.argv[1:])
    run_results_calculation(save_to_file=False)
