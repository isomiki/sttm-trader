import logging
from datetime import date

import nltk
from gensim.corpora import Dictionary

from core.config import TRAINING_START_YEAR, TRAINING_END_YEAR
from core.config import NEWS_PUBLISHER
from core.lib.news_preprocessing import bulk_process_news, store_preprocessed_news, build_bows_with_inds, filter_docs
from core.lib.utils import get_min_max_dates

logging.basicConfig(level=logging.DEBUG)


def run_news_preprocessing() -> tuple[
    list[tuple[date, list[str]]],
    Dictionary,
    list[list[tuple[int, int]]],
    list[list[int]],
    list[tuple[int, int]]
]:
    nltk.download('stopwords')

    logging.info(f"Processing {NEWS_PUBLISHER.value}")
    training_min_date, training_max_date = get_min_max_dates(TRAINING_START_YEAR, TRAINING_END_YEAR)
    preproc_docs = bulk_process_news(NEWS_PUBLISHER, training_min_date, training_max_date)
    dictionary, filtered_docs = filter_docs(preproc_docs)
    bows, time_inds, weekly_keys = build_bows_with_inds(dictionary, filtered_docs)
    logging.debug("Weekly news keys:")
    logging.debug(weekly_keys)

    store_preprocessed_news(NEWS_PUBLISHER,
                            preproc_docs,
                            dictionary,
                            bows,
                            time_inds,
                            weekly_keys,
                            TRAINING_START_YEAR,
                            TRAINING_END_YEAR)
    logging.info(
        f"Done preprocessing {NEWS_PUBLISHER.value} news data.")

    return preproc_docs, dictionary, bows, time_inds, weekly_keys


if __name__ == "__main__":
    run_news_preprocessing()
