import logging

from gensim.corpora import Dictionary
from gensim.models import LdaModel

from core.config import NEWS_PUBLISHER, TRAINING_END_YEAR, TRAINING_START_YEAR
from core.lib.lda import train_lda_model, store_lda_model
from core.lib.news_preprocessing import load_preprocessed_news

logging.basicConfig(level=logging.DEBUG)


def run_lda_modeling(
        in_memory=False,
        dictionary: Dictionary = None,
        bows: list[list[tuple[int, int]]] = None,
) -> LdaModel:
    if not in_memory:
        dictionary, bows = load_preprocessed_news(NEWS_PUBLISHER, TRAINING_START_YEAR, TRAINING_END_YEAR)[:2]
    assert dictionary is not None and bows is not None
    lda_model = train_lda_model(bows, dictionary, num_topics=20, passes=10)
    store_lda_model(lda_model, NEWS_PUBLISHER)
    logging.info("Done building LDA model.")
    return lda_model


if __name__ == "__main__":
    run_lda_modeling()
