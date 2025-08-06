import logging
import os

import numpy as np
import pandas as pd
from gensim import models
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from matplotlib import pyplot as plt

from core.config import LDA_MODELS_DIR, TRAINING_YEARS, NEWS_PUBLISHER, TICKER, TRAINING_MIN_DATE, \
    TRAINING_MAX_DATE
from core.lib.market_data import load_market_data_excel
from core.lib.unused.granger_test import get_granger_casuality
from core.lib.utils import get_year_range_str
from core.lib.market_data import compute_weekly_returns
from core.lib.news_preprocessing import load_preprocessed_data
from core.lib.unused.sttm import get_topics_tonality, get_topic_stream
from core.lib.sttm_lda import compute_weekly_topic_vectors, normalize_sttm

logging.basicConfig(level=logging.INFO)


def _load_data() -> tuple[
    Dictionary,
    list[list[tuple[int, int]]],
    list[list[int]],
    list[tuple[int, int]],
    LdaModel,
    pd.Series
]:
    years_range = get_year_range_str(TRAINING_YEARS)
    model_path = os.path.join(LDA_MODELS_DIR, NEWS_PUBLISHER.value, f"lda_{years_range}.model")
    lda_model = models.LdaModel.load(model_path)
    # weekly_bows = load_weekly_bows()
    dictionary, bow, time_inds, weekly_keys = load_preprocessed_data(NEWS_PUBLISHER, TRAINING_YEARS)
    market_series = load_market_data_excel(TICKER, TRAINING_MIN_DATE, TRAINING_MAX_DATE)
    weekly_returns = compute_weekly_returns(market_series)
    return dictionary, bow, time_inds, weekly_keys, lda_model, weekly_returns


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

def _compute_sttm_lda():
    """
    Computes a topic stream and correlates it with market data to build an STTM index.
    """
    logging.info("Loading data ...")
    dictionary, bows, time_inds, weekly_keys, lda_model, weekly_returns = _load_data()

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

    logging.info("Computing STTM index ...")
    sttm_index = tonal_topic_stream.sum(axis=1)
    # sttm_index = (sttm_index - np.mean(sttm_index)) / np.std(sttm_index)
    # logging.debug(f"STTM index shape: {sttm_index.shape}")
    # logging.debug(f"STTM index first value: {sttm_index[0]}")

    # Normalize STTM values
    normalized_sttm = normalize_sttm(sttm_index, aligned_returns)
    logging.info(
        f"Normalized STTM index: min={normalized_sttm.min()}, max={normalized_sttm.max()}, mean={normalized_sttm.mean()}, std={normalized_sttm.std()}"
    )

    # constant_cols = [i for i in range(tonal_topic_stream.shape[0])
    #                  if np.all(tonal_topic_stream[i, :] == tonal_topic_stream[i, 0])]
    # logging.info(f"Constant columns: {constant_cols}")
    # for i in constant_cols:
    #     logging.info(f"Column {i} constant value: {tonal_topic_stream[i, 0]}")

    _granger(aligned_returns, tonal_topic_stream)

    # Draw plot
    # _plot(sttm_index, aligned_returns)

    # Check integrity
    assert len(sttm_index) == len(aligned_returns)


    # returns_weeks = set(weekly_returns.index)
    # time_weeks = set(time_inds)
    # missing_in_returns = time_weeks - returns_weeks
    # print("In time_inds but not in returns:", missing_in_returns)

    # print(f"time inds: {time_inds[:4]}")

    # d_matrix = get_d_matrix(bows, lda_model, dictionary)
    # topic_id = None  # TODO ?
    # word_stream, top_words = get_word_stream(d_matrix, lda_model, topic_id)
    # corr_p_matrix = get_words_significance(market_data_daily, word_stream)
    # logging.info("Building topic tonality and significant words ...")
    # params = {'prob_masses': np.array([0.3 for _ in range(lda_model.num_topics)]), 'p_value': 0.05}
    # tonality, significant_words, words = get_topics_tonality(bows,
    #                                                          dictionary,
    #                                                          time_inds,
    #                                                          lda_model,
    #                                                          weekly_returns,
    #                                                          params)

    # v0.1 (old)
    # logging.info("Calculating topic stream ...")
    # weekly_returns = compute_weekly_returns(market_data_daily)
    # weekly_topic_vectors = compute_weekly_topic_vectors(weekly_bows, lda_model)
    # weekly_topic_saliances, returns, aligned_index = align_weekly_topics_and_returns(weekly_topic_vectors, weekly_returns)
    # logging.info("Calculating correlations ...")
    # correlations = compute_topic_return_correlations(weekly_topic_saliances, returns)
    # logging.info("Storing STTM correlations vector ...")
    # store_sttm_correlation_vector(correlations, TICKER)
    # logging.info(f"Storing STTM index for {TICKER} ...")
    # sttm_index = weekly_topic_saliances @ correlations
    # store_sttm_index(sttm_index, aligned_index, TICKER)

    # test_corpus = [dictionary.doc2bow(doc) for _, doc in documents_test] # dictionary used to be corpora.Dictionary(token_lists)
    # test_topic_dists = [lda_model[doc] for doc in test_corpus]  # list of (topic_id, probability) for each doc
    # print(f"Built test topic distributions: {test_topic_dists is not None}")


_compute_sttm_lda()
