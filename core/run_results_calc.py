import logging

import pandas as pd
from pandas import DataFrame

from core.lib.results import load_backtest_results, calculate_results_stats, store_results_to_spreadsheet

_RESULTS_YEARS = [2019, 2020, 2021, 2022, 2023, 2024]

logging.basicConfig(level=logging.INFO)


def _load_results() -> pd.DataFrame:
    data_list: list[DataFrame] = []
    for y in _RESULTS_YEARS:
        df = load_backtest_results(y)
        data_list.append(df)
    data = pd.concat(data_list)
    return data


def run_results_calculation():
    results = _load_results()
    calculate_results_stats(results, print_stats=True)
    store_results_to_spreadsheet(results, _RESULTS_YEARS[0], _RESULTS_YEARS[-1])


if __name__ == "__main__":
    # args = _parse_args(sys.argv[1:])
    run_results_calculation()
