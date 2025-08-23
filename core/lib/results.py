import logging
import os.path
from datetime import datetime

import numpy as np
import pandas as pd
from empyrical import annual_return
from scipy.stats import norm

from core.config import AGGREGATED_RESULTS_DIR
from core.config import BACKTEST_RESULTS_DIR


def store_backtest_results(
        data: pd.DataFrame,
        test_year: int,
):
    logging.info(f"Storing backtest results for {test_year}")
    dir_path = os.path.join(BACKTEST_RESULTS_DIR, str(test_year))
    os.makedirs(dir_path, exist_ok=True)
    file_path = os.path.join(dir_path, f"backtest_results.pkl.gz")
    # with gzip.open(file_path, 'wb') as f:
    #     pickle.dump({
    #         'returns': returns,
    #         'weekly_top_tickers': weekly_top_tickers,
    #     }, f)
    data.to_pickle(file_path)


def load_backtest_results(test_year: int) -> pd.DataFrame:
    file_path = os.path.join(BACKTEST_RESULTS_DIR, str(test_year), f"backtest_results.pkl.gz")
    data = pd.read_pickle(file_path)
    # with gzip.open(file_path, 'rb') as f:
    #     data = pickle.load(f)
    #
    # returns = data['returns']
    # weekly_top_tickers = data['weekly_top_tickers']
    return data


def calculate_results_stats(results: pd.DataFrame,
                            print_stats: bool,
                            ) -> dict:
    returns = results["return"]
    weekly_mean = returns.mean()
    cumulative_return = (1 + returns).prod() - 1
    annualized_return = annual_return(returns, period="weekly")
    std = returns.std(ddof=1)

    n_weeks = len(returns)
    if n_weeks < 2 or std == 0:
        raise Exception("Not enough data to compute statistics")

    z_score = weekly_mean / (std / np.sqrt(n_weeks))
    p_value = 2 * (1 - norm.cdf(abs(z_score)))

    if print_stats:
        logging.info(f"Num weeks: {n_weeks}")
        logging.info(f"Mean weekly return: {weekly_mean}")
        logging.info(f"Cumulative returns: {cumulative_return}")
        logging.info(f"Annualized return: {annualized_return:.2%}")
        logging.info(f"Standard deviation: {std}")
        logging.info(f"Z-score: {z_score}")
        logging.info(f"P-value (two-sided): {p_value}")

    return {
        "num_weeks": n_weeks,
        "mean_return": weekly_mean,
        "cumulative_return": cumulative_return,
        "std_return": std,
        "z_score": z_score,
        "p_value": p_value,
    }


def store_results_to_spreadsheet(
        results: pd.DataFrame,
        start_year: int,
        end_year: int,
):
    df_to_save = results.copy()
    df_to_save["tickers"] = df_to_save["tickers"].apply(lambda x: ",".join(x))
    df_to_save = df_to_save.reset_index()

    results_dir = AGGREGATED_RESULTS_DIR
    os.makedirs(results_dir, exist_ok=True)
    file_name_base = f"results_{start_year}_to_{end_year}"
    version_counter = 1
    output_file_path = os.path.join(results_dir, f"{file_name_base}_v{version_counter}.csv")
    while os.path.exists(output_file_path):
        version_counter += 1
        output_file_path = os.path.join(results_dir, f"{file_name_base}_v{version_counter}.csv")
    df_to_save.to_csv(output_file_path, index=False)
    logging.info(f"Results saved to {output_file_path}")
