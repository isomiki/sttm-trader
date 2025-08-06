import logging
import os
from datetime import datetime, date
from pathlib import Path
from typing import Optional

import pandas as pd

from core.config import PREPROCESSED_NEWS_DIR
from core.lib.news_publisher import NewsPublisher

logging.basicConfig(level=logging.DEBUG)


def store_tokens(publisher_dir_name: str, preprocessed_docs: dict[int, list[tuple[str, str, str]]]):
    output_dir = os.path.join(PREPROCESSED_NEWS_DIR, publisher_dir_name)
    os.makedirs(output_dir, exist_ok=True)

    if preprocessed_docs is None:
        logging.error(">>> Provided yearly data is empty. Not storing.")
        return

    for year, data in preprocessed_docs.items():
        df = pd.DataFrame(data, columns=['date', 'text', 'preproc'])
        output_path = os.path.join(output_dir, f"{year}.csv")
        df.to_csv(output_path, index=False)

# TODO replace with new func that reads daily .pkl files
def load_news_tokens(
        news_publisher,
        years: list[int],
        min_date: Optional[date] = None,
        max_date: Optional[date] = None,
) -> list[tuple[date, list[str]]]:
    if not years:
        raise ValueError("training_years must be specified")

    documents: list[tuple[date, list[str]]] = []
    for y in years:
        # Merge document lists to form a single list of tuples
        tokens = load_news_tokens_for_year(news_publisher, y, min_date, max_date)
        documents.extend(tokens)
    return documents


def load_news_tokens_for_year(
        publisher: NewsPublisher,
        year: int,
        min_date: Optional[date] = None,
        max_date: Optional[date] = None,
) -> list[tuple[date, list[str]]]:
    """
    Build vocabulary of tokens - list of tuples with (date, tokens) - from news for a given year.
    """
    base_dir = Path(PREPROCESSED_NEWS_DIR)
    file_path = base_dir / publisher.value / f"{year}.csv"

    documents: list[tuple[date, list[str]]] = []

    if not file_path.exists():
        logging.error(">>> File not found: %s", file_path)
        return []
    df = pd.read_csv(file_path)
    for row in df.itertuples(index=False):
        date_str = row[0]
        date_obj = datetime.strptime(date_str, "%Y-%m-%d").date()
        if min_date and date_obj < min_date:
            continue
        if max_date and max_date < date_obj:
            continue
        tokens = row[2].strip().split()
        if tokens:
            documents.append((date_obj, tokens))

    return documents
