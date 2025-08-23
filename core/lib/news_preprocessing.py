import json
import logging
import os
import pickle
import re
import string
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, cast

from gensim.corpora import Dictionary
from nltk.corpus import stopwords
from pymystem3 import Mystem
from tqdm import tqdm

from core.config import MYSTEM_PATH, RAW_NEWS_DIR, PREPROCESSED_NEWS_DIR
from core.lib.news_publisher import NewsPublisher
from core.lib.utils import get_year_range_str
from core.lib.utils import iso_week_bounds

logging.basicConfig(level=logging.DEBUG)

russian_stopwords = set(stopwords.words("russian"))
punctuation = set(string.punctuation)


def extract_date_from_path(file_path: str) -> str or None:
    date_str = Path(file_path).parent.name
    try:
        datetime.strptime(date_str, "%Y-%m-%d")
        return date_str
    except ValueError:
        return None


def read_file_lines(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    return [line.rstrip('\n') for line in lines if line.strip()]


def parse_article(lines) -> str:
    return " ".join(line.strip() for line in lines if line.strip())


def parse_kommersant_article(lines) -> str:
    if len(lines) < 2:
        return ""

    return " ".join(line.strip() for line in lines[1:] if line.strip())


def lemmatize_text_mystem(text: str) -> list:
    os.environ.update({'MYSTEM_BIN': MYSTEM_PATH})
    mystem = Mystem()
    lemmas = mystem.lemmatize(text=text)
    return lemmas


def normalize_and_filter_tokens(tokens: list[str]) -> list[str]:
    pattern = re.compile(r'^[а-яё]+$')

    return [
        t for t in (token.strip() for token in tokens)
        if pattern.match(t) and t not in russian_stopwords and t not in punctuation
    ]


def preprocess_news_file(
        file_path: str,
        news_publisher: Optional[NewsPublisher],
) -> tuple[str, list[str]] or None:
    date_str = extract_date_from_path(file_path)
    if date_str is None:
        return None

    lines = read_file_lines(file_path)
    if news_publisher is NewsPublisher.KOMMERSANT:
        article_text = parse_kommersant_article(lines)
    else:
        article_text = parse_article(lines)

    if article_text is None:
        return None

    lemmas = lemmatize_text_mystem(article_text)
    normalized_tokens = normalize_and_filter_tokens(lemmas)

    return date_str, normalized_tokens


def filter_docs(
        documents: list[tuple[date, list[str]]],
) -> tuple[
    Dictionary,
    list[tuple[date, list[str]]],
]:
    token_lists = [tokens for _, tokens in documents]
    dictionary = Dictionary(token_lists)
    dictionary.filter_extremes(no_below=5, no_above=0.5)

    filtered_docs = [
        (d, [t for t in tokens if t in dictionary.token2id])
        for d, tokens in documents
        if any(t in dictionary.token2id for t in tokens)
    ]

    return dictionary, filtered_docs


def build_bows_with_inds(
        dictionary: Dictionary,
        filtered_docs: list[tuple[date, list[str]]],
) -> tuple[
    list[list[tuple[int, int]]],
    list[list[int]],
    list[tuple[int, int]]
]:
    bows: list[list[tuple[int, int]]] = []
    time_inds: list[list[int]] = []
    date_to_docs = defaultdict(list)
    weekly_keys = []
    for d, tokens in filtered_docs:
        year, week, _ = d.isocalendar()
        bow = dictionary.doc2bow(tokens)
        date_to_docs[(year, week)].append(bow)
    for year_week in sorted(date_to_docs):
        docs = date_to_docs[year_week]
        time_inds.append(list(range(len(bows), len(bows) + len(docs))))
        bows.extend(docs)
        weekly_keys.append(year_week)

    return bows, time_inds, weekly_keys


def bulk_process_news(
        news_publisher: NewsPublisher,
        min_date: Optional[date] = None,
        max_date: Optional[date] = None,
) -> list[tuple[date, list[str]]]:
    logging.info(f"Processing {news_publisher.value} news from {min_date} to {max_date}")
    publisher_dir_name = news_publisher.value
    base_dir = os.path.join(RAW_NEWS_DIR, publisher_dir_name)
    all_docs: list[tuple[date, list[str]]] = []

    filtered_dirs = []
    for date_dir in os.listdir(base_dir):
        try:
            d = datetime.strptime(date_dir, "%Y-%m-%d").date()
        except ValueError:
            continue

        if (min_date is not None and d < min_date) or (max_date is not None and d > max_date):
            continue

        filtered_dirs.append(date_dir)

    for date_dir in tqdm(filtered_dirs):
        date_path = os.path.join(base_dir, date_dir)
        if not os.path.isdir(date_path):
            continue
        files = [f for f in os.listdir(date_path) if f.endswith('.txt')]

        with ThreadPoolExecutor() as executor:
            futures = {executor.submit(preprocess_news_file, os.path.join(date_path, f), news_publisher): f for f in
                       files}
            for future in as_completed(futures):
                article_data = future.result()
                if article_data is None:
                    continue
                date_str, tokens = article_data
                d = datetime.strptime(date_str, "%Y-%m-%d").date()
                if (min_date is None or min_date <= d) and (max_date is None or d <= max_date):
                    all_docs.append((d, tokens))

    return all_docs


def store_preprocessed_news(
        news_publisher: NewsPublisher,
        docs: list[tuple[date, list[str]]],
        dictionary: Dictionary,
        bows: list[list[tuple[int, int]]],
        time_inds: list[list[int]],
        weekly_keys: list[tuple[int, int]],
        start_year: int,
        end_year: int,
) -> str:
    years_range_str = get_year_range_str(start_year, end_year)
    base_dir = os.path.join(PREPROCESSED_NEWS_DIR, news_publisher.value)
    docs_dir = os.path.join(base_dir, "docs")
    years_range_dir = os.path.join(base_dir, years_range_str)
    os.makedirs(docs_dir, exist_ok=True)
    os.makedirs(years_range_dir, exist_ok=True)

    store_preprocessed_news_docs(news_publisher, docs)

    dictionary_path = os.path.join(years_range_dir, f"dictionary.gensim")
    dictionary.save(dictionary_path)

    bows_path = os.path.join(years_range_dir, f"bows.pkl")
    with open(bows_path, "wb") as f:
        pickle.dump(bows, f)

    time_inds_path = os.path.join(years_range_dir, f"time_inds.json")
    with open(time_inds_path, "w") as f:
        json.dump(time_inds, f)

    weekly_keys_path = os.path.join(years_range_dir, f"weekly_keys.json")
    with open(weekly_keys_path, "w") as f:
        json.dump(weekly_keys, f)

    return base_dir


def load_preprocessed_news(
        news_publisher: NewsPublisher,
        start_year: int,
        end_year: int,
) -> tuple[
    Dictionary,
    list[list[tuple[int, int]]],
    list[list[int]],
    list[tuple[int, int]],
]:
    years_range_str = get_year_range_str(start_year, end_year)
    base_dir = os.path.join(PREPROCESSED_NEWS_DIR, news_publisher.value)
    years_dir = os.path.join(base_dir, years_range_str)
    dictionary_path = os.path.join(years_dir, f"dictionary.gensim")
    bows_path = os.path.join(years_dir, f"bows.pkl")
    time_inds_path = os.path.join(years_dir, f"time_inds.json")
    weekly_keys_path = os.path.join(years_dir, f"weekly_keys.json")

    dictionary = cast(Dictionary, Dictionary.load(dictionary_path))
    if not isinstance(dictionary, Dictionary):
        raise ValueError("dictionary is not a gensim Dictionary")

    bows: list[list[tuple[int, int]]] = []
    with open(bows_path, "rb") as f:
        bows = pickle.load(f)
        if not isinstance(bows, list):
            raise ValueError("bows is not a list")

    time_inds: list[list[int]] = []
    with open(time_inds_path, "r") as f:
        time_inds = json.load(f)
        if not isinstance(time_inds, list):
            raise ValueError("time_inds is not a list")

    weekly_keys: list[tuple[int, int]] = []
    with open(weekly_keys_path, "r") as f:
        weekly_keys = json.load(f)
        if not isinstance(weekly_keys, list):
            raise ValueError("weekly_keys is not a list")

    return dictionary, bows, time_inds, weekly_keys


def store_preprocessed_news_docs(
        news_publisher: NewsPublisher,
        docs: list[tuple[date, list[str]]],
):
    docs_dir = os.path.join(PREPROCESSED_NEWS_DIR, news_publisher.value, "docs")
    os.makedirs(docs_dir, exist_ok=True)
    for d, tokens in docs:
        date_str = d.strftime("%Y-%m-%d")
        doc_path = os.path.join(docs_dir, f"{date_str}.pkl")
        with open(doc_path, "wb") as f:
            pickle.dump(tokens, f)


def load_preprocessed_news_docs(
        news_publisher: NewsPublisher,
        year: int,
) -> list[tuple[date, list[str]]] or None:
    docs_dir = os.path.join(PREPROCESSED_NEWS_DIR, news_publisher.value, "docs")

    # Short circuit if no dir for given year
    has_year = any(name.startswith(str(year)) and os.path.isfile(os.path.join(docs_dir, name))
                   for name in os.listdir(docs_dir))
    if not has_year:
        logging.warning(f"No docs found for {news_publisher.value} in {year}")
        return None

    start_date, end_date = iso_week_bounds(year, year)
    docs: list[tuple[date, list[str]]] = []

    date_itr = start_date
    while date_itr <= end_date:
        date_str = date_itr.strftime("%Y-%m-%d")
        file_for_date = os.path.join(docs_dir, f"{date_str}.pkl")
        try:
            with open(file_for_date, "rb") as f:
                tokens = pickle.load(f)
                docs.append((date_itr, tokens))
        except FileNotFoundError:
            logging.warning(f"Failed to load doc for {date_str} (missing or corrupted file).")
        finally:
            date_itr += timedelta(days=1)

    return docs
