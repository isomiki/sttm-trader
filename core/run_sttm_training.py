import asyncio
import logging
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from matplotlib import pyplot as plt
from tqdm.asyncio import tqdm

from core.config import NEWS_PUBLISHER, MARKET_SERIES_DIR
from core.config import TRAINING_START_YEAR, TRAINING_END_YEAR
from core.lib.granger_test import get_granger_casuality
from core.lib.lda import load_lda_model
from core.lib.market_data import compute_weekly_returns, load_market_data_file
from core.lib.news_preprocessing import load_preprocessed_news
from core.lib.sttm import get_topics_tonality
from core.lib.sttm_lda import store_sttm_data, fit_sigmoid_from_train
from core.lib.sttm_lda import store_tonal_topic_stream
from core.lib.sttm_lda import store_topic_tonalities, compute_tonal_topic_stream
from core.lib.utils import ticker_from_file_name, get_min_max_dates

# Force logging to file
# timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
# logs_dir = "./logs"
# log_path = os.path.join(logs_dir, f"tts_sttm_computation_{timestamp}.log")
# os.makedirs(logs_dir, exist_ok=True)
# # logging.basicConfig(level=logging.INFO)
# for handler in logging.root.handlers[:]:
#     logging.root.removeHandler(handler)
# logging.basicConfig(
#     filename=log_path,
#     level=logging.DEBUG,
#     filemode="a",
#     format="%(asctime)s - %(levelname)s - %(message)s",
# )
logging.basicConfig(level=logging.DEBUG)


def _load_news_data() -> tuple[
    Dictionary,
    list[list[tuple[int, int]]],
    list[list[int]],
    list[tuple[int, int]],
    LdaModel,
]:
    logging.info("Loading news data ...")
    dictionary, bows, time_inds, weekly_keys = load_preprocessed_news(NEWS_PUBLISHER,
                                                                      TRAINING_START_YEAR,
                                                                      TRAINING_END_YEAR)
    lda_model = load_lda_model(NEWS_PUBLISHER, TRAINING_START_YEAR, TRAINING_END_YEAR)
    if lda_model is None:
        raise Exception("No LDA model found.")
    return dictionary, bows, time_inds, weekly_keys, lda_model


def _load_market_data(file_name: str) -> pd.Series:
    logging.info(f"Loading market data from {file_name} ...")
    training_min_date, training_max_date = get_min_max_dates(TRAINING_START_YEAR, TRAINING_END_YEAR)
    market_series = load_market_data_file(file_name, training_min_date, training_max_date)
    return compute_weekly_returns(market_series)


def _compute_tonalities_for_ticker(
        dictionary: Dictionary,
        bows: list[list[tuple[int, int]]],
        time_inds: list[list[int]],
        weekly_keys: list[tuple[int, int]],
        lda_model: LdaModel,
        weekly_returns: pd.Series,
) -> tuple[
    np.ndarray,
    list[tuple[int, int]],
    pd.Series,
]:
    weekly_key_tuples = [tuple(k) for k in weekly_keys]
    weekly_return_keys = set(weekly_returns.index.to_list())
    aligned_keys = sorted(set(weekly_key_tuples) & weekly_return_keys)
    aligned_returns = pd.Series([weekly_returns[k] for k in aligned_keys], index=aligned_keys)
    logging.info(f"Aligned returns shape: {aligned_returns.shape}")
    logging.info(f"Aligned returns first value: {aligned_returns.iloc[0]}")
    aligned_time_inds = [time_inds[weekly_key_tuples.index(k)] for k in aligned_keys]

    params = {'prob_masses': np.array([0.3 for _ in range(lda_model.num_topics)]), 'p_value': 0.05}

    logging.info("Building topic tonality and significant words ...")
    tonality, significant_words, words = get_topics_tonality(bows,
                                                             dictionary,
                                                             aligned_time_inds,
                                                             lda_model,
                                                             aligned_returns,
                                                             params)

    logging.debug(f"Tonality len: {len(tonality)}")
    logging.debug(f"Tonality shape: {tonality.shape}")
    logging.debug(f"Tonality first row: {tonality[0]}")
    logging.debug(f"Significant words len: {len(significant_words)}")
    logging.debug(f"Words len: {len(words)}")

    return tonality, aligned_keys, aligned_returns


def _plot(sttm_index):
    fig, ax1 = plt.subplots()
    # ax2 = ax1.twinx()

    ax1.plot(sttm_index, label='STTM Index', color='blue')
    # ax2.plot(aligned_returns, label='Returns', color='red')
    # ax1.plot(rescaled_returns, label='Rescaled Returns', color='red')

    ax1.set_ylabel('STTM Index')
    # ax2.set_ylabel('Returns')

    fig.legend(loc="upper right")
    plt.show()


def _granger(aligned_returns: pd.Series, tonal_topic_stream: np.ndarray):
    logging.info("Computing granger causality tests ...")
    valid_topic_indices = []
    for i in range(tonal_topic_stream.shape[1]):
        diff = np.diff(tonal_topic_stream[:, i])
        if np.std(diff) > 1e-8:
            valid_topic_indices.append(i)
        else:
            logging.info(f"Topic {i} differenced is constant; excluding.")

    filtered_matrix = tonal_topic_stream[:, valid_topic_indices]

    coef2, coef, opt_lag = get_granger_casuality(
        time_series=aligned_returns,
        time_series_matrix=filtered_matrix,
        params={
            'stat_test': 'ssr_chi2test',
            'maxlag': 5,
            'stationary': True,
            'ad_fuller_p_value_level': 0.05
        }
    )

    for i, (pval, stat, lag) in enumerate(zip(coef, coef2, opt_lag)):
        logging.info(f"Topic {i}: p-value={pval:.4f}, test-stat={stat:.4f}, optimal lag={int(lag)}")


async def _process_ticker(
        file_name: str,
        dictionary: Dictionary,
        bows: list[list[tuple[int, int]]],
        time_inds: list[list[int]],
        weekly_keys: list[tuple[int, int]],
        lda_model: LdaModel,
) -> Optional[tuple[np.ndarray, float, float]]:
    ticker = ticker_from_file_name(file_name)

    try:
        weekly_returns_for_ticker = _load_market_data(file_name)
    except Exception as e:
        tqdm.write(f"Skipping {file_name} due to error: {e}")
        return None

    # Tonalities
    try:
        topic_tonalities, aligned_keys, aligned_returns = _compute_tonalities_for_ticker(dictionary,
                                                                                     bows,
                                                                                     time_inds,
                                                                                     weekly_keys,
                                                                                     lda_model,
                                                                                     weekly_returns_for_ticker)
    except Exception as e:
        tqdm.write(f"Skipping {file_name} due to error: e")
        return None

    store_topic_tonalities(ticker, topic_tonalities, TRAINING_START_YEAR, TRAINING_END_YEAR)

    # TTS
    tts, weekly_key_tuples, aligned_keys_tts = compute_tonal_topic_stream(topic_tonalities,
                                                                          bows,
                                                                          time_inds,
                                                                          weekly_keys,
                                                                          lda_model,
                                                                          weekly_returns_for_ticker)
    store_tonal_topic_stream(ticker, tts, TRAINING_START_YEAR, TRAINING_END_YEAR)

    # STTM
    logging.info("Computing STTM index ...")
    sttm_raw = tts.sum(axis=1)
    assert len(sttm_raw) == len(aligned_keys)
    sttm_series = pd.Series(
        sttm_raw,
        index=pd.MultiIndex.from_tuples(aligned_keys, names=["year", "week"])
    )
    aligned_keys = sttm_series.index.intersection(weekly_returns_for_ticker.index)
    aligned_sttm = sttm_series.loc[aligned_keys].to_numpy()
    aligned_returns_labels = (aligned_returns.to_numpy() > 0).astype(int)
    sig_param_a, sig_param_b = fit_sigmoid_from_train(aligned_sttm, aligned_returns_labels)
    logging.debug(f"sig_a={sig_param_a}, sig_b={sig_param_b}")

    store_sttm_data(ticker, sttm_raw, sig_param_a, sig_param_b, TRAINING_START_YEAR, TRAINING_END_YEAR)

    # _plot(sttm_index)
    # _granger(aligned_returns, tonal_topic_stream)

    return aligned_sttm, sig_param_a, sig_param_b


async def run_sttm_training(
        in_memory: bool = False,
        dictionary: Dictionary = None,
        bows: list[list[tuple[int, int]]] = None,
        time_inds: list[list[int]] = None,
        weekly_keys: list[tuple[int, int]] = None,
        lda_model: Optional[LdaModel] = None,
        ticker_filter: Optional[str] = None,
):
    if not in_memory:
        try:
            dictionary, bows, time_inds, weekly_keys, lda_model = _load_news_data()
        except Exception as e:
            logging.info(f"Failed to load news data. {e}")
            return

    assert dictionary is not None
    assert bows is not None
    assert time_inds is not None
    assert weekly_keys is not None
    assert lda_model is not None

    files = [f for f in os.listdir(MARKET_SERIES_DIR) if f.endswith(".xlsx")]

    if ticker_filter:
        files = [f for f in files if f.startswith(ticker_filter)]

    tasks = []

    for ticker_file_name in files:
        tasks.append(
            _process_ticker(
                ticker_file_name,
                dictionary,
                bows,
                time_inds,
                weekly_keys,
                lda_model,
            )
        )

    await tqdm.gather(*tasks)


if __name__ == "__main__":
    ticker_arg = sys.argv[1] if len(sys.argv) > 1 else None
    asyncio.run(run_sttm_training(ticker_filter=ticker_arg))
