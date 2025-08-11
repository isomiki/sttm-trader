import logging

import nltk

from core.config import NEWS_PUBLISHER
from core.config import TRAINING_MIN_DATE, TRAINING_MAX_DATE
from core.lib.news_preprocessing import process_news_publisher_dir, store_preprocessed_data

logging.basicConfig(level=logging.DEBUG)


def _preprocess_news():
    """
    For each date directory in the news publisher directory, preprocess the articles and store output data.
    """
    # Download stopwords if not already downloaded
    nltk.download('stopwords')

    logging.info(f"Processing {NEWS_PUBLISHER.value}")
    preproc_docs, dictionary, bows, time_inds, weekly_keys = process_news_publisher_dir(NEWS_PUBLISHER,
                                                                                        TRAINING_MIN_DATE,
                                                                                        TRAINING_MAX_DATE)
    print("\n\n")
    logging.debug("Weekly news keys:")
    logging.debug(weekly_keys)

    # Done
    store_preprocessed_data(NEWS_PUBLISHER,
                            preproc_docs,
                            dictionary,
                            bows,
                            time_inds,
                            weekly_keys,
                            TRAINING_MIN_DATE.year,
                            TRAINING_MAX_DATE.year)
    logging.info(
        f"Done preprocessing {NEWS_PUBLISHER.value} news data.")


_preprocess_news()
