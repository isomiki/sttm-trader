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
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio

from core.config import MARKET_SERIES_DIR
from core.lib.lda import load_lda_model
from core.lib.market_data import compute_weekly_returns, load_market_data_file
from core.lib.news_preprocessing import bulk_process_news, load_preprocessed_news, build_bows_with_inds, \
    load_preprocessed_news_docs, store_preprocessed_news_docs
from core.lib.news_publisher import NewsPublisher
from core.lib.results import calculate_results_stats
from core.lib.results import store_backtest_results
from core.lib.sttm_lda import load_sttm_data
from core.lib.sttm_lda import load_topic_tonalities, compute_tonal_topic_stream
from core.lib.utils import ticker_from_file_name, iso_next_week, get_min_max_dates

# Specify which pretrained dataset to use (from which year range)
_TRAINED_DATASET_START_YEAR = 2016
_TRAINED_DATASET_END_YEAR = 2020
# Specify which market data to use for the test
_TEST_YEAR = 2021
_TEST_MIN_DATE, _TEST_MAX_DATE = get_min_max_dates(_TEST_YEAR, _TEST_YEAR)
_TEST_NEWS_PUBLISHER = NewsPublisher.KOMMERSANT

_LOG_TO_FILE = False


def _setup_log_to_file():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logs_dir = "./logs"
    log_path = os.path.join(logs_dir, f"backtest_{_TEST_YEAR}_{timestamp}.log")
    os.makedirs(logs_dir, exist_ok=True)
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        filename=log_path,
        level=logging.DEBUG,
        filemode="a",
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


if _LOG_TO_FILE:
    logging.info("Logging to file.")
    _setup_log_to_file()
else:
    logging.basicConfig(level=logging.INFO)


def _load_test_news_data() -> tuple[
    Dictionary,
    list[list[tuple[int, int]]],
    list[list[int]],
    list[tuple[int, int]]
]:
    logging.info("Loading trained dictionary ...")
    trained_dictionary, _, _, _ = load_preprocessed_news(
        _TEST_NEWS_PUBLISHER, _TRAINED_DATASET_START_YEAR, _TRAINED_DATASET_END_YEAR)

    logging.info("Loading test news data ...")
    test_docs: list[tuple[date, list[str]]] = load_preprocessed_news_docs(_TEST_NEWS_PUBLISHER, _TEST_YEAR)
    if not test_docs or len(test_docs) == 0:
        test_docs = bulk_process_news(_TEST_NEWS_PUBLISHER, _TEST_MIN_DATE, _TEST_MAX_DATE)
        store_preprocessed_news_docs(_TEST_NEWS_PUBLISHER, test_docs)

    if not test_docs or len(test_docs) == 0:
        raise Exception("No news data found for the test year. Please add required news data to storage.")

    logging.info("Filtering test news data ...")
    test_docs_filtered: list[tuple[date, list[str]]] = []
    for d, tokens in test_docs:
        filtered_tokens = [t for t in tokens if t in trained_dictionary.token2id]
        test_docs_filtered.append((d, filtered_tokens))
    test_docs_filtered_sorted = sorted(test_docs_filtered, key=lambda x: x[0])

    logging.info("Building bows and time indices for test news data ...")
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


def _have_week_and_next(
        test_sttm_map: dict[str, pd.Series],
        test_returns_map: dict[str, pd.Series],
        t: str,
        w: tuple[int, int],
) -> bool:
    w_iso = iso_next_week(w)
    return (w in test_sttm_map[t].index) and (w_iso in test_returns_map[t].index)


def _compute_sttm_indices(
        tickers_list: list[str],
        trained_tonalities_map: dict[str, np.ndarray],
        test_returns_map: dict[str, pd.Series],
        test_bows: list[list[tuple[int, int]]],
        test_time_inds: list[list[int]],
        test_weekly_keys: list[tuple[int, int]],
        trained_lda_model: LdaModel,
        trained_sttm_sigmoid_params_map: dict[str, tuple[float, float]],
) -> dict[str, pd.Series]:
    logging.info(f"Computing STTM index for test data for {len(tickers_list)} stocks in {_TEST_YEAR} ...")
    test_sttm_map: dict[str, pd.Series] = {}

    for t in tqdm(tickers_list):
        trained_tonalities = trained_tonalities_map[t]
        # logging.debug(f"Trained tonalities shape: {trained_tonalities.shape}")
        test_weekly_returns = test_returns_map[t]
        test_tts, _, aligned_keys = compute_tonal_topic_stream(trained_tonalities,
                                                               test_bows,
                                                               test_time_inds,
                                                               test_weekly_keys,
                                                               trained_lda_model,
                                                               test_weekly_returns)
        # logging.debug(f"Test TTS shape for {t}: {test_tts.shape}")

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

    return test_sttm_map


async def _load_training_data_and_market_series(
        tickers_list: list[str],
):
    trained_tonalities_map: dict[str, np.ndarray] = {}
    trained_sttm_sigmoid_params_map: dict[str, tuple[float, float]] = {}
    test_returns_map: dict[str, pd.Series] = {}

    loop = asyncio.get_running_loop()
    logging.info(
        f"Loading trained data ({_TRAINED_DATASET_START_YEAR}-{_TRAINED_DATASET_END_YEAR}) and test market data for {len(tickers_list)} stocks...")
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

        for future in tqdm_asyncio.as_completed(futures, total=len(futures)):
            key, trained_data, test_weekly_returns = await future
            trained_tonalities, sig_param_a, sig_param_b = trained_data
            trained_tonalities_map[key] = trained_tonalities
            trained_sttm_sigmoid_params_map[key] = (sig_param_a, sig_param_b)
            test_returns_map[key] = test_weekly_returns

    return trained_tonalities_map, trained_sttm_sigmoid_params_map, test_returns_map


async def _load_data(tickers_list: list[str]) -> tuple[
    list[tuple[int, int]],
    dict[str, pd.Series],
    dict[str, pd.Series]
]:
    trained_tonalities_map, trained_sttm_sigmoid_params_map, test_returns_map = await _load_training_data_and_market_series(
        tickers_list)

    logging.info(f"Loading news data for the test period...")
    _, test_bows, test_time_inds, test_weekly_keys = _load_test_news_data()
    trained_lda_model = _load_trained_lda_model()
    test_sttm_map = _compute_sttm_indices(tickers_list,
                                          trained_tonalities_map,
                                          test_returns_map,
                                          test_bows,
                                          test_time_inds,
                                          test_weekly_keys,
                                          trained_lda_model,
                                          trained_sttm_sigmoid_params_map)

    candidate_weeks = sorted({
        w_y
        for t in tickers_list
        for w_y in test_sttm_map[t].index
        if _have_week_and_next(test_sttm_map, test_returns_map, t, w_y)
    })

    return candidate_weeks, test_sttm_map, test_returns_map


def _compute_returns(
        candidate_weeks: list[tuple[int, int]],
        tickers_list: list[str],
        test_sttm_map: dict[str, pd.Series],
        returns_map: dict[str, pd.Series],
) -> pd.DataFrame:
    weekly_data: list[dict[str, object]] = []
    logging.info(f"Computing portfolio returns for {len(candidate_weeks)} valid weeks in {_TEST_YEAR} ...")
    for w in tqdm(candidate_weeks):
        week_scores = {
            t: test_sttm_map[t].loc[w]
            for t in tickers_list
            if w in test_sttm_map[t].index
        }
        if not week_scores:
            continue

        sorted_tickers = sorted(week_scores.keys(), key=lambda t: float(week_scores[t]), reverse=True)

        top_n = max(1, int(len(sorted_tickers) * 0.2))
        selected_tickers = sorted_tickers[:top_n]
        print(f"Week {w}: {selected_tickers}")

        w_iso = iso_next_week(w)
        next_week_returns = [
            returns_map[t].loc[w_iso]
            for t in selected_tickers
            if w_iso in returns_map[t].index
        ]

        if next_week_returns:
            portfolio_return = float(np.mean(next_week_returns))
            weekly_data.append({
                "year": w_iso[0],
                "week": w_iso[1],
                "tickers": selected_tickers,
                "return": portfolio_return,
            })

    weekly_data_df = pd.DataFrame(weekly_data).set_index(["year", "week"])

    return weekly_data_df


async def _run_sttm_backtest_v1():
    ticker_file_names = [f for f in os.listdir(MARKET_SERIES_DIR) if f.endswith(".xlsx")]
    tickers_list = [ticker_from_file_name(f) for f in ticker_file_names]

    candidate_weeks, test_sttm_map, test_returns_map = await _load_data(tickers_list)

    weekly_data_df = _compute_returns(candidate_weeks, tickers_list, test_sttm_map, test_returns_map)

    store_backtest_results(weekly_data_df, _TEST_YEAR)

    calculate_results_stats(weekly_data_df, print_stats=True)


if __name__ == "__main__":
    asyncio.run(_run_sttm_backtest_v1())
