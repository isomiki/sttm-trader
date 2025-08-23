import gzip
import logging
import os
import pickle

import numpy as np
import pandas as pd
from gensim.models import LdaModel
from scipy.optimize import curve_fit
from scipy.special import expit
from scipy.stats import pearsonr
from tqdm import tqdm

from core.config import STTM_INDICES_DIR, TTS_DIR, TOPIC_TONALITIES_DIR
from core.lib.sttm import get_topic_stream
from core.lib.utils import get_year_range_str


def compute_weekly_topic_vectors_old(
        weekly_bows: dict[tuple[int, int], list[list[tuple[int, int]]]],
        topic_model: LdaModel,
) -> pd.DataFrame:
    records = []

    for (year, week), bows in tqdm(weekly_bows.items()):
        doc_topic_vectors = np.zeros((len(bows), topic_model.num_topics))
        for i, doc_bow in enumerate(bows):
            doc_topics = topic_model.get_document_topics(doc_bow, minimum_probability=0)
            doc_topic_vectors[i] = [prob for _, prob in doc_topics]
        weekly_vector = np.mean(doc_topic_vectors, axis=0)
        records.append(((year, week), weekly_vector))

    index, data = zip(*records)
    df = pd.DataFrame(data, index=pd.MultiIndex.from_tuples(index, names=["year", "week"]))
    df.columns = [f"topic_{i}" for i in range(topic_model.num_topics)]
    return df


def compute_weekly_topic_vectors(
        bows: list[list[tuple[int, int]]],
        topic_model: LdaModel,
) -> np.ndarray:
    doc_topic_matrix = np.zeros((len(bows), topic_model.num_topics))
    for i in range(len(bows)):
        doc_topics = topic_model.get_document_topics(bows[i], minimum_probability=0)
        doc_topic_matrix[i] = [prob for _, prob in sorted(doc_topics, key=lambda x: x[0])]
    return doc_topic_matrix


def align_weekly_topics_and_returns(
        topic_vectors: pd.DataFrame,
        returns: pd.Series,
) -> tuple[np.ndarray, np.ndarray, pd.MultiIndex]:
    if returns.name is None:
        returns.name = "market_return"
    common_index = topic_vectors.index.intersection(returns.index)
    if len(common_index) < min(len(topic_vectors), len(returns)):
        logging.warning(
            f"Overlap reduced from topics={len(topic_vectors)}, returns={len(returns)} "
            f"to common={len(common_index)}"
        )
    aligned = topic_vectors.loc[common_index].join(returns.loc[common_index])
    topic_matrix = aligned.drop(columns=returns.name).to_numpy()
    market_returns = aligned[returns.name].to_numpy()
    return topic_matrix, market_returns, common_index


def store_topic_tonalities(
        ticker: str,
        tonality: np.ndarray,
        start_year: int,
        end_year: int,
):
    years_range_str = get_year_range_str(start_year, end_year)
    dir_path = os.path.join(TOPIC_TONALITIES_DIR, years_range_str)
    os.makedirs(dir_path, exist_ok=True)
    file_path = os.path.join(dir_path, f"topic_tonalities_{ticker}.npy")
    np.save(file_path, tonality)


def load_topic_tonalities(
        ticker: str,
        start_year: int,
        end_year: int,
) -> np.ndarray:
    years_range_str = get_year_range_str(start_year, end_year)
    file_path = os.path.join(TOPIC_TONALITIES_DIR, years_range_str, f"topic_tonalities_{ticker}.npy")
    return np.load(file_path)


def compute_tonal_topic_stream(
        tonalities: np.ndarray,
        bows: list[list[tuple[int, int]]],
        time_inds: list[list[int]],
        weekly_keys: list[tuple[int, int]],
        lda_model: LdaModel,
        weekly_returns: pd.Series,
) -> tuple[np.ndarray, list[tuple[int, int]], list[tuple[int, int]]]:
    weekly_key_tuples = [tuple(k) for k in weekly_keys]
    weekly_return_keys = set(weekly_returns.index.to_list())
    aligned_keys = sorted(set(weekly_key_tuples) & weekly_return_keys)
    aligned_time_inds = [time_inds[weekly_key_tuples.index(k)] for k in aligned_keys]

    doc_topics_matrix = compute_weekly_topic_vectors(bows, lda_model)
    topic_stream = get_topic_stream(doc_topics_matrix, aligned_time_inds)
    tonal_topic_stream = topic_stream * tonalities

    return tonal_topic_stream, weekly_key_tuples, aligned_keys


def store_tonal_topic_stream(
        ticker: str,
        tonal_topic_stream: np.ndarray,
        start_year: int,
        end_year: int,
):
    years_range_str = get_year_range_str(start_year, end_year)
    dir_path = os.path.join(TTS_DIR, years_range_str)
    os.makedirs(dir_path, exist_ok=True)
    file_path = os.path.join(dir_path, f"tts_{ticker}.npy")
    np.save(file_path, tonal_topic_stream)


def load_tonal_topic_stream(
        ticker: str,
        start_year: int,
        end_year: int,
) -> np.ndarray:
    years_range_str = get_year_range_str(start_year, end_year)
    file_path = os.path.join(TTS_DIR, years_range_str, f"tts_{ticker}.npy")
    return np.load(file_path)


def compute_topic_return_correlations(
        topic_matrix: np.ndarray,
        returns: np.ndarray,
) -> np.ndarray:
    correlations = np.array([pearsonr(topic_matrix[:, i], returns)[0] for i in range(topic_matrix.shape[1])])
    return correlations


def sigmoid(x, a, b):
    z = a * x + b

    # return np.where(
    #     z >= 0,
    #     1 / (1 + np.exp(-z)),
    #     np.exp(z) / (1 + np.exp(z))
    # )

    return expit(a * x + b)


def fit_sigmoid_from_train_old(sttm_raw: np.ndarray):
    x = np.sort(sttm_raw)
    y = np.linspace(0, 1, len(x))
    params, _ = curve_fit(sigmoid, x, y, maxfev=10000)
    return params


def fit_sigmoid_from_train(sttm_raw: np.ndarray, returns: np.ndarray):
    if set(np.unique(returns)) == {-1, 1}:
        y = (returns + 1) / 2
    else:
        y = returns

    p0 = [1.0, 0.0]

    popt, _ = curve_fit(sigmoid, sttm_raw, y, p0=p0, maxfev=10000)
    a, b = popt
    return a, b


def normalize_sttm_old(raw_sttm: np.ndarray, returns: pd.Series) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    X = raw_sttm.reshape(-1, 1)
    y = (returns.values > 0).astype(int)

    clf = LogisticRegression()
    clf.fit(X, y)

    return clf.predict_proba(X)[:, 1]


def store_sttm_data(
        ticker: str,
        sttm_index: pd.Series,
        sig_param_a: float,
        sig_param_b: float,
        start_year: int,
        end_year: int,
):
    years_range_str = get_year_range_str(start_year, end_year)
    dir_path = os.path.join(STTM_INDICES_DIR, years_range_str)
    os.makedirs(dir_path, exist_ok=True)
    file_path = os.path.join(dir_path, f"sttm_index_{ticker}.pkl.gz")
    with gzip.open(file_path, 'wb') as f:
        pickle.dump({
            'sttm_index': sttm_index,
            'sig_param_a': sig_param_a,
            'sig_param_b': sig_param_b,
        }, f)


def load_sttm_data(
        ticker: str,
        start_year: int,
        end_year: int,
) -> tuple[
    pd.Series,
    float,
    float
]:
    years_range_str = get_year_range_str(start_year, end_year)
    file_path = os.path.join(STTM_INDICES_DIR, years_range_str, f"sttm_index_{ticker}.pkl.gz")

    with gzip.open(file_path, 'rb') as f:
        data = pickle.load(f)

    sttm_index = data['sttm_index']
    a = data['sig_param_a']
    b = data['sig_param_b']

    return sttm_index, a, b
