import logging

from core.config import NEWS_PUBLISHER, TRAINING_MIN_DATE, TRAINING_MAX_DATE
from core.lib.lda import train_lda_model, store_lda_model
from core.lib.news_preprocessing import load_preprocessed_data

logging.basicConfig(level=logging.DEBUG)


def _build_lda_model():
    dictionary, bows = load_preprocessed_data(NEWS_PUBLISHER, TRAINING_MIN_DATE.year, TRAINING_MAX_DATE.year)[:2]
    lda_model = train_lda_model(bows, dictionary, num_topics=20, passes=10)
    store_lda_model(lda_model, NEWS_PUBLISHER)
    logging.info("Done building LDA model.")


_build_lda_model()
