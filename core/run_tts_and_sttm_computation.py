import asyncio
import logging
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from matplotlib import pyplot as plt
from tqdm.asyncio import tqdm

from core.config import NEWS_PUBLISHER, TRAINING_MIN_DATE, \
    TRAINING_MAX_DATE, MARKET_SERIES_DIR
from core.lib.lda import load_lda_model
from core.lib.market_data import compute_weekly_returns, load_market_data_file
from core.lib.news_preprocessing import load_preprocessed_data
from core.lib.sttm_lda import compute_weekly_topic_vectors, normalize_sttm, store_tonal_topic_stream, store_sttm_index
from core.lib.unused.granger_test import get_granger_casuality
from core.lib.unused.sttm import get_topics_tonality, get_topic_stream

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
logs_dir = "./logs"
log_path = os.path.join(logs_dir, f"tts_sttm_computation_{timestamp}.log")
os.makedirs(logs_dir, exist_ok=True)
# logging.basicConfig(level=logging.INFO)
# Force log to file
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(
    filename=log_path,
    level=logging.INFO,
    filemode="a",
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def _load_news_data() -> tuple[
    Dictionary,
    list[list[tuple[int, int]]],
    list[list[int]],
    list[tuple[int, int]],
    LdaModel,
]:
    logging.info("Loading news data ...")
    lda_model = load_lda_model(NEWS_PUBLISHER, TRAINING_MIN_DATE.year, TRAINING_MAX_DATE.year)
    if lda_model is None:
        raise Exception("No LDA model found.")
    dictionary, bow, time_inds, weekly_keys = load_preprocessed_data(NEWS_PUBLISHER,
                                                                     TRAINING_MIN_DATE.year,
                                                                     TRAINING_MAX_DATE.year)
    return dictionary, bow, time_inds, weekly_keys, lda_model


def _load_market_data(file_name: str) -> pd.Series:
    logging.info(f"Loading market data from {file_name} ...")
    market_series = load_market_data_file(file_name, TRAINING_MIN_DATE, TRAINING_MAX_DATE)
    weekly_returns = compute_weekly_returns(market_series)
    return weekly_returns


def _compute_tonal_topic_stream(
        dictionary: Dictionary,
        bows: list[list[tuple[int, int]]],
        time_inds: list[list[int]],
        weekly_keys: list[tuple[int, int]],
        lda_model: LdaModel,
        weekly_returns: pd.Series
) -> tuple[np.ndarray, list[tuple[int, int]], pd.Series]:
    """
    Compute the TTS matrix for one market.
    """
    weekly_key_tuples = [tuple(k) for k in weekly_keys]
    weekly_return_keys = set(weekly_returns.index.to_list())
    aligned_keys = sorted(set(weekly_key_tuples) & weekly_return_keys)
    aligned_returns = pd.Series([weekly_returns[k] for k in aligned_keys])
    logging.info(f"Aligned returns shape: {aligned_returns.shape}")
    logging.info(f"Aligned returns first value: {aligned_returns[0]}")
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
    logging.debug(f"Significant words len: {len(significant_words)}")
    logging.debug(f"Words len: {len(words)}")

    logging.info("Building topic stream ...")
    doc_topics_matrix = compute_weekly_topic_vectors(bows, lda_model)
    topic_stream = get_topic_stream(doc_topics_matrix, aligned_time_inds)
    logging.debug(f"Topic stream shape: {topic_stream.shape}")
    logging.debug(f"Topic stream first row: {topic_stream[0]}")

    logging.info("Calculating tonal topic stream ...")
    tonal_topic_stream = topic_stream * tonality
    logging.debug(f"Tonal topic stream shape: {tonal_topic_stream.shape}")
    logging.debug(f"Tonal topic stream first row: {tonal_topic_stream[0]}")

    # Debugging: find problematic constant columns
    # constant_cols = [i for i in range(tonal_topic_stream.shape[0])
    #                  if np.all(tonal_topic_stream[i, :] == tonal_topic_stream[i, 0])]
    # logging.debug(f"Constant columns: {constant_cols}")
    # for i in constant_cols:
    #     logging.debug(f"Column {i} constant value: {tonal_topic_stream[i, 0]}")

    return tonal_topic_stream, aligned_keys, aligned_returns


def _plot(sttm_index, aligned_returns):
    # min_idx, max_idx = sttm_index.min(), sttm_index.max()
    # rescaled_returns = (aligned_returns - aligned_returns.min()) / (aligned_returns.max() - aligned_returns.min())
    # rescaled_returns = rescaled_returns * (max_idx - min_idx) + min_idx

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
    # Identify constant differenced columns
    valid_topic_indices = []
    for i in range(tonal_topic_stream.shape[1]):
        diff = np.diff(tonal_topic_stream[:, i])
        if np.std(diff) > 1e-8:
            valid_topic_indices.append(i)
        else:
            logging.info(f"Topic {i} differenced is constant; excluding.")

    # Filter matrix
    filtered_matrix = tonal_topic_stream[:, valid_topic_indices]

    # Then run Granger causality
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


def _compute_sttm(
        tonal_topic_stream: np.ndarray,
        aligned_returns: pd.Series
) -> np.ndarray:
    logging.info("Computing STTM index ...")
    sttm_index = tonal_topic_stream.sum(axis=1)
    logging.debug(f"STTM index shape: {sttm_index.shape}")
    logging.debug(f"STTM index first value: {sttm_index[0]}")

    normalized_sttm = normalize_sttm(sttm_index, aligned_returns)
    logging.info(
        f"Normalized STTM index: min={normalized_sttm.min()}, max={normalized_sttm.max()}, mean={normalized_sttm.mean()}, std={normalized_sttm.std()}"
    )

    return normalized_sttm


async def _process_ticker(
        file_name: str,
        dictionary: Dictionary,
        bows: list[list[tuple[int, int]]],
        time_inds: list[list[int]],
        weekly_keys: list[tuple[int, int]],
        lda_model: LdaModel
):
    ticker = file_name.split(".")[0]

    # TTS
    try:
        weekly_returns_for_ticker = _load_market_data(file_name)
    except Exception as e:
        tqdm.write(f"Skipping {file_name} due to error: {e}")
        return

    tonal_topic_stream, aligned_keys, aligned_returns = _compute_tonal_topic_stream(dictionary,
                                                                                    bows,
                                                                                    time_inds,
                                                                                    weekly_keys,
                                                                                    lda_model,
                                                                                    weekly_returns_for_ticker)
    store_tonal_topic_stream(ticker, tonal_topic_stream, TRAINING_MIN_DATE.year, TRAINING_MAX_DATE.year)

    # STTM
    sttm_index = _compute_sttm(tonal_topic_stream, aligned_returns)
    store_sttm_index(ticker, sttm_index, aligned_returns, aligned_keys, TRAINING_MIN_DATE.year, TRAINING_MAX_DATE.year)
    assert len(sttm_index) == len(aligned_returns)

    # _plot(sttm_index, aligned_returns)

    _granger(aligned_returns, tonal_topic_stream)


async def _compute_tts_and_sttm(ticker_filter: str):
    """
    Computes a topic stream and correlates it with market data to build an STTM index.
    """
    try:
        dictionary, bows, time_inds, weekly_keys, lda_model = _load_news_data()
    except Exception as e:
        logging.info(f"Failed to load data. {e}")
        return

    files = [f for f in os.listdir(MARKET_SERIES_DIR) if f.endswith(".xlsx")]

    if ticker_filter:
        files = [f for f in files if f.startswith(ticker_filter)]

    tasks = [
        _process_ticker(ticker_file_name, dictionary, bows, time_inds, weekly_keys, lda_model)
        for ticker_file_name in files
    ]

    await tqdm.gather(*tasks)


if __name__ == "__main__":
    ticker_arg = sys.argv[1] if len(sys.argv) > 1 else None
    asyncio.run(_compute_tts_and_sttm(ticker_arg))
