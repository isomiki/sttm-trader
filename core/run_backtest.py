import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime

import numpy as np
import pandas as pd
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from scipy.special import expit
from scipy.stats import norm

from core.config import MARKET_SERIES_DIR
from core.lib.lda import load_lda_model
from core.lib.market_data import compute_weekly_returns, load_market_data_file
from core.lib.news_preprocessing import bulk_process_news, load_preprocessed_news, build_bows_with_inds
from core.lib.news_publisher import NewsPublisher
from core.lib.results import store_backtest_returns
from core.lib.sttm_lda import load_sttm_data
from core.lib.sttm_lda import load_topic_tonalities, compute_tonal_topic_stream
from core.lib.utils import ticker_from_file_name, iso_next_week, get_min_max_dates

# Specify which pretrained dataset to use (from which year range)
_TRAINED_DATASET_START_YEAR = 2016
_TRAINED_DATASET_END_YEAR = 2021
# Specify which market data to use for the test
_TEST_YEAR = 2022
_TEST_MIN_DATE, _TEST_MAX_DATE = get_min_max_dates(_TEST_YEAR, _TEST_YEAR)
_TEST_NEWS_PUBLISHER = NewsPublisher.KOMMERSANT

# Force logging to file (TODO: make separate func)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
logs_dir = "./logs"
log_path = os.path.join(logs_dir, f"backtest_{_TEST_YEAR}_{timestamp}.log")
os.makedirs(logs_dir, exist_ok=True)
# logging.basicConfig(level=logging.INFO)
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(
    filename=log_path,
    level=logging.DEBUG,
    filemode="a",
    format="%(asctime)s - %(levelname)s - %(message)s",
)


def _preprocess_test_news() -> tuple[
    Dictionary,
    list[list[tuple[int, int]]],
    list[list[int]],
    list[tuple[int, int]]
]:
    trained_dictionary, _, _, _ = load_preprocessed_news(
        _TEST_NEWS_PUBLISHER, _TRAINED_DATASET_START_YEAR, _TRAINED_DATASET_END_YEAR)

    test_docs: list[tuple[date, list[str]]] = bulk_process_news(_TEST_NEWS_PUBLISHER, _TEST_MIN_DATE, _TEST_MAX_DATE)

    test_docs_filtered: list[tuple[date, list[str]]] = []
    for d, tokens in test_docs:
        filtered_tokens = [t for t in tokens if t in trained_dictionary.token2id]
        test_docs_filtered.append((d, filtered_tokens))
    test_docs_filtered_sorted = sorted(test_docs_filtered, key=lambda x: x[0])

    bows, time_inds, weekly_keys = build_bows_with_inds(trained_dictionary, test_docs_filtered_sorted)

    return trained_dictionary, bows, time_inds, weekly_keys


def _load_trained_lda_model() -> LdaModel:
    lda_model = load_lda_model(_TEST_NEWS_PUBLISHER, _TRAINED_DATASET_START_YEAR, _TRAINED_DATASET_END_YEAR)
    if lda_model is None:
        raise Exception("No LDA model found.")
    return lda_model


def _load_trained_data(ticker: str) -> tuple[np.ndarray, float, float]:
    tonalities = load_topic_tonalities(ticker, _TRAINED_DATASET_START_YEAR, _TRAINED_DATASET_END_YEAR)
    _, sig_param_a, sig_param_b = load_sttm_data(ticker, _TRAINED_DATASET_START_YEAR, _TRAINED_DATASET_END_YEAR)
    return tonalities, sig_param_a, sig_param_b


def _load_test_weekly_returns(ticker: str) -> pd.Series:
    file_name = f"{ticker}.xlsx"
    market_series = load_market_data_file(file_name, _TEST_MIN_DATE, _TEST_MAX_DATE)
    return compute_weekly_returns(market_series)


# TODO: clean up
async def _run_sttm_backtest_v1():
    trained_tonalities_map: dict[str, np.ndarray] = {}
    trained_sttm_sigmoid_params_map: dict[str, tuple[float, float]] = {}
    returns_map: dict[str, pd.Series] = {}

    ticker_file_names = [f for f in os.listdir(MARKET_SERIES_DIR) if f.endswith(".xlsx")]
    tickers_list = [ticker_from_file_name(f) for f in ticker_file_names]

    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor() as executor:
        futures = []

        for ticker in tickers_list:
            futures.append(loop.run_in_executor(
                executor,
                lambda t=ticker: (
                    t,
                    _load_trained_data(t),
                    _load_test_weekly_returns(t)
                )
            ))

        for future in asyncio.as_completed(futures):
            key, trained_data, test_weekly_returns = await future
            trained_tonalities, sig_param_a, sig_param_b = trained_data
            trained_tonalities_map[key] = trained_tonalities
            trained_sttm_sigmoid_params_map[key] = (sig_param_a, sig_param_b)
            returns_map[key] = test_weekly_returns

    try:
        # TODO: optimize, run preprocessing only if data is missing
        _, test_bows, test_time_inds, test_weekly_keys = _preprocess_test_news()
        trained_lda_model = _load_trained_lda_model()
    except Exception as e:
        logging.info(f"Failed to load news data. {e}")
        return

    test_sttm_map: dict[str, pd.Series] = {}

    for t in tickers_list:
        trained_tonalities = trained_tonalities_map[t]
        logging.debug(f"Trained tonalities shape: {trained_tonalities.shape}")
        test_weekly_returns = returns_map[t]
        test_tts, _, aligned_keys = compute_tonal_topic_stream(trained_tonalities,
                                                               test_bows,
                                                               test_time_inds,
                                                               test_weekly_keys,
                                                               trained_lda_model,
                                                               test_weekly_returns)
        logging.debug(f"Test TTS shape for {t}: {test_tts.shape}")

        test_sttm_raw = test_tts.sum(axis=1)
        # sttm_norm = (sttm_raw - sttm_raw.mean()) / sttm_raw.std(ddof=0)
        test_sttm_series = pd.Series(
            test_sttm_raw,
            index=pd.MultiIndex.from_tuples(aligned_keys, names=["iso_year", "iso_week"])
        )

        sig_param_a, sig_param_b = trained_sttm_sigmoid_params_map[t]
        test_aligned_sttm = test_sttm_series.loc[aligned_keys]
        # predicted_probs = 1 / (1 + np.exp(-(sig_param_a * test_aligned_sttm + sig_param_b))) # This was unstable
        predicted_probs = expit(sig_param_a * test_aligned_sttm + sig_param_b)

        test_sttm_map[t] = predicted_probs

    def have_week_and_next(t: str, w: tuple[int, int]) -> bool:
        w_iso = iso_next_week(w)
        return (w in test_sttm_map[t].index) and (w_iso in returns_map[t].index)

    candidate_weeks = sorted({
        w_y
        for t in tickers_list
        for w_y in test_sttm_map[t].index
        if have_week_and_next(t, w_y)
    })

    portfolio_returns: list[float] = []
    weekly_top_tickers: list[list[str]] = []
    realized_week_index = []

    for w in candidate_weeks:
        week_scores = {
            t: test_sttm_map[t].loc[w]
            for t in tickers_list
            for w in test_sttm_map[t].index
        }
        if not week_scores:
            continue

        sorted_tickers = sorted(week_scores.keys(), key=lambda t: float(week_scores[t]), reverse=True)

        top_n = max(1, int(len(sorted_tickers) * 0.2))
        selected_tickers = sorted_tickers[:top_n]

        w_iso = iso_next_week(w)
        next_week_returns = [
            returns_map[t].loc[w_iso]
            for t in selected_tickers
            if w_iso in returns_map[t].index
        ]

        if next_week_returns:
            portfolio_returns.append(float(np.mean(next_week_returns)))
            weekly_top_tickers.append(selected_tickers)
            realized_week_index.append(w)

    portfolio_returns_series = pd.Series(
        portfolio_returns,
        index=pd.MultiIndex.from_tuples(realized_week_index, name=["year", "week"]),
    )

    weekly_top_tickers_series = pd.Series(
        weekly_top_tickers,
        index=pd.MultiIndex.from_tuples(realized_week_index, name=["year", "week"]),
    )

    # logging.info(f"All portfolio returns: {portfolio_returns_series}")
    logging.info(f"Mean weekly return: {portfolio_returns_series.mean()}")
    logging.info(f"Cumulative return: {(1 + portfolio_returns_series).prod() - 1}")

    store_backtest_returns(portfolio_returns_series, weekly_top_tickers_series, _TEST_YEAR)

    mean_return = float(portfolio_returns_series.mean())
    std_return = float(portfolio_returns_series.std(ddof=1))
    n_weeks = int(portfolio_returns_series.shape[0])
    if n_weeks >= 2 and std_return > 0:
        z_score = mean_return / (std_return / np.sqrt(n_weeks))
        p_value = 2 * (1 - norm.cdf(abs(z_score)))
    else:
        z_score, p_value = np.nan, np.nan

    logging.info(f"Z-score: {z_score}")
    logging.info(f"P-value (two-sided): {p_value}")


if __name__ == "__main__":
    asyncio.run(_run_sttm_backtest_v1())
