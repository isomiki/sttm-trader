import logging
import os

from gensim import models

from core.config import LDA_MODELS_DIR
from core.lib.utils import get_year_range_str

logging.basicConfig(level=logging.DEBUG)


# Unused, but left here in case it's needed
# def store_dictionary_and_corpus(dictionary, corpus_with_dates, news_publisher, training_years):
#     dictionary_dir = os.path.join("./data/dictionaries", news_publisher.value)
#     os.makedirs(dictionary_dir, exist_ok=True)
#     year_range_str = get_year_range_str(training_years)
#     dictionary.save(f"./data/dictionaries/{news_publisher.value}/{year_range_str}.dict")
#     corpora.MmCorpus.serialize(f"./data/corpora/{year_range_str}.mm", corpus_with_dates)


def store_model(model, news_publisher, training_years) -> str:
    output_dir = os.path.join(LDA_MODELS_DIR, news_publisher.value)
    os.makedirs(output_dir, exist_ok=True)
    year_range_str = get_year_range_str(training_years)
    output_path = os.path.join(output_dir, f"lda_{year_range_str}.model")
    model.save(output_path)

    return output_path


def train_lda_model(corpus, dictionary, num_topics=20, passes=10):
    """
    Train LDA model using Gensim.
    """
    lda = models.LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        passes=passes,
        random_state=42
    )
    return lda
