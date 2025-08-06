import logging

from core.config import NEWS_PUBLISHER, TRAINING_YEARS
from core.lib.lda import train_lda_model, store_model
from core.lib.news_preprocessing import load_preprocessed_data

logging.basicConfig(level=logging.DEBUG)


def _build_lda_model_for_sttm():
    dictionary, bows = load_preprocessed_data(NEWS_PUBLISHER, TRAINING_YEARS)[:2]
    lda_model = train_lda_model(bows, dictionary, num_topics=20, passes=10)
    output_path = store_model(lda_model, NEWS_PUBLISHER, TRAINING_YEARS)
    logging.info(f"Done: stored LDA model in {output_path}")
    # logging.info("Topics:")
    # lda_model.print_topics()


_build_lda_model_for_sttm()
