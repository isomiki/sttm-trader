import gzip
import logging
import os
import pickle
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import LdaModel
from scipy.stats import pearsonr
from tqdm import tqdm

from core.config import WEEKLY_BOWS_DIR, NEWS_PUBLISHER, STTM_INDICES_DIR, TRAINING_YEARS, TTS_DIR
from core.lib.utils import get_year_range_str

logging.basicConfig(level=logging.DEBUG)


def store_weekly_bows(corpus_with_dates: list[tuple[date, list[tuple[int, int]]]]):
    """
    Saves BoW documents grouped by ISO week as STTM .txt files.
    One file per week: each line is a document with "word_id:count" entries.
    """
    dir_path = os.path.join(WEEKLY_BOWS_DIR, NEWS_PUBLISHER.value)
    os.makedirs(dir_path, exist_ok=True)
    weeks = defaultdict(list)

    for d, bow in corpus_with_dates:
        year, week, _ = d.isocalendar()
        weeks[(year, week)].append(bow)

    for (year, week), docs in sorted(weeks.items()):
        file_path = os.path.join(dir_path, f"{year}_{week:02d}.txt")
        logging.info(f"Writing {len(docs)} documents to {file_path}")
        with open(file_path, "w") as f:
            for doc in docs:
                line = " ".join(f"{word_id}:{count}" for word_id, count in doc)
                f.write(line + "\n")


def load_weekly_bows() -> dict[tuple[int, int], list[list[tuple[int, int]]]]:
    # maps (year, week) to list of BoW (one for each article in that week)
    weekly_bows: dict[tuple[int, int], list[list[tuple[int, int]]]] = {}
    path = Path(WEEKLY_BOWS_DIR) / NEWS_PUBLISHER.value
    for file in sorted(path.glob("*.txt")):
        stem = file.stem
        year, week = map(int, stem.split("_"))

        docs: list[list[tuple[int, int]]] = []
        with file.open("r") as f:
            for line in f:
                bow = [(int(w.split(":")[0]), int(w.split(":")[1])) for w in line.strip().split()]
                docs.append(bow)

        weekly_bows[(year, week)] = docs

    return weekly_bows


def compute_weekly_topic_vectors_old(
        weekly_bows: dict[tuple[int, int], list[list[tuple[int, int]]]],
        topic_model: LdaModel
) -> pd.DataFrame:
    """
    Computes a K-dimensional topic vector for each week by averaging
    topic distributions of all documents in that week.

    Returns:
        DataFrame indexed by (year, week), with columns topic_0, ..., topic_K
    """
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
        topic_model: LdaModel
) -> np.ndarray:
    doc_topic_matrix = np.zeros((len(bows), topic_model.num_topics))
    for i in range(len(bows)):
        doc_topics = topic_model.get_document_topics(bows[i], minimum_probability=0)
        doc_topic_matrix[i] = [prob for _, prob in sorted(doc_topics, key=lambda x: x[0])]
    return doc_topic_matrix


def align_weekly_topics_and_returns(
        topic_vectors: pd.DataFrame,
        returns: pd.Series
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


def compute_topic_return_correlations(
        topic_matrix: np.ndarray,
        returns: np.ndarray
) -> np.ndarray:
    """
    Compute Pearson correlation between each topic time series and the market returns.
    topic_matrix: shape (num_weeks, num_topics)
    returns: shape (num_weeks,)
    Returns:
        correlations: np.ndarray shape (num_topics,)
    """
    correlations = np.array([pearsonr(topic_matrix[:, i], returns)[0] for i in range(topic_matrix.shape[1])])
    return correlations


def store_sttm_correlation_vector(correlations: np.ndarray, ticker: str):
    output_path = os.path.join(STTM_INDICES_DIR, f"sttm_correlations_{ticker}.csv")
    df = pd.DataFrame({'correlation': correlations})
    df.to_csv(output_path, index_label='topic')


def load_sttm_correlation_vector(ticker: str) -> np.ndarray:
    path = os.path.join(STTM_INDICES_DIR, f"sttm_correlations_{ticker}.csv")
    return pd.read_csv(path, index_col='topic')['correlation'].values


def store_sttm_index(
        ticker: str,
        sttm_index: np.ndarray,
        aligned_returns: pd.Series,
        aligned_keys: list[tuple[int, int]],
        start_year: int,
        end_year: int,
):
    # TODO: will probably have to make this yyyy-ww as it expands
    years_range_str = get_year_range_str(start_year, end_year)
    dir_path = os.path.join(STTM_INDICES_DIR, years_range_str)
    os.makedirs(dir_path, exist_ok=True)
    file_path = os.path.join(dir_path, f"sttm_index_{ticker}.pkl.gz")
    with gzip.open(file_path, 'wb') as f:
        pickle.dump({
            'sttm_index': sttm_index,
            'aligned_returns': aligned_returns,
            'aligned_keys': aligned_keys,
        }, f)


def load_sttm_index(
        ticker: str,
        start_year: int,
        end_year: int
) -> tuple[
    np.ndarray, pd.Series, list[tuple[int, int]]
]:
    years_range_str = get_year_range_str(start_year, end_year)
    file_path = os.path.join(STTM_INDICES_DIR, f"sttm_index_{ticker}_{years_range_str}.pkl.gz")

    with gzip.open(file_path, 'rb') as f:
        data = pickle.load(f)

    sttm_index = data['sttm_index']
    aligned_returns = data['aligned_returns']
    aligned_keys = data['aligned_keys']

    return sttm_index, aligned_returns, aligned_keys


def normalize_sttm(raw_sttm: np.ndarray, returns: pd.Series) -> np.ndarray:
    """
    Normalize STTM index using a logistic regression fitted to the direction of returns.
    Returns values in [0, 1], interpreted as probability of upward market movement.
    """
    from sklearn.linear_model import LogisticRegression

    X = raw_sttm.reshape(-1, 1)
    y = (returns.values > 0).astype(int)

    clf = LogisticRegression()
    clf.fit(X, y)

    return clf.predict_proba(X)[:, 1]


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
        end_year: int
) -> np.ndarray:
    years_range_str = get_year_range_str(start_year, end_year)
    file_path = os.path.join(TTS_DIR, years_range_str, f"tts_{ticker}.npy")
    return np.load(file_path)
