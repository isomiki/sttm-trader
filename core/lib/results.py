import gzip
import os.path
import pickle

import pandas as pd

from core.config import BACKTEST_RESULTS_DIR, AGGREGATED_RESULTS_DIR
from core.lib.utils import get_year_range_str


def store_backtest_returns(
        returns: pd.Series,
        weekly_top_tickers: pd.Series,
        test_year: int,
):
    dir_path = os.path.join(BACKTEST_RESULTS_DIR, str(test_year))
    os.makedirs(dir_path, exist_ok=True)
    file_path = os.path.join(dir_path, f"backtest_results.pkl.gz")

    with gzip.open(file_path, 'wb') as f:
        pickle.dump({
            'returns': returns,
            'weekly_top_tickers': weekly_top_tickers,
        }, f)


def load_backtest_returns(test_year: int) -> pd.Series:
    file_path = os.path.join(BACKTEST_RESULTS_DIR, str(test_year), f"backtest_results.pkl.gz")
    with gzip.open(file_path, 'rb') as f:
        data = pickle.load(f)

    returns = data['returns']
    # weekly_top_tickers = data['weekly_top_tickers']
    return returns


def store_processed_results(
        # weekly_data_map: pd.Series,
        statistics: dict,
        start_year: int,
        end_year: int,
):
    years_range_str = get_year_range_str(start_year, end_year)
    dir_path = os.path.join(AGGREGATED_RESULTS_DIR, years_range_str)
    os.makedirs(dir_path, exist_ok=True)
    pkl_file_path = os.path.join(dir_path, f"results.pkl.gz")
    with open(pkl_file_path, 'wb') as f:
        pickle.dump({
            # 'weekly_data_map': weekly_data_map,
            'statistics': statistics,
        }, f)

    # csv_file_path = os.path.join(dir_path, f"results.csv")
    # df = all_returns.reset_index()
    # df.columns = ["year", "week", "return"]

    # df.to_csv(csv_file_path, index=False)