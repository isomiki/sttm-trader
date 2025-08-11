import logging
import os
from typing import Optional

from gensim.models import LdaModel

from core.config import LDA_MODELS_DIR, TRAINING_MIN_DATE, TRAINING_MAX_DATE
from core.lib.news_publisher import NewsPublisher
from core.lib.utils import get_year_range_str

logging.basicConfig(level=logging.DEBUG)


# Unused, but left here in case it's needed
# def store_dictionary_and_corpus(dictionary, corpus_with_dates, news_publisher, training_years):
#     dictionary_dir = os.path.join("./data/dictionaries", news_publisher.value)
#     os.makedirs(dictionary_dir, exist_ok=True)
#     year_range_str = get_year_range_str(training_years)
#     dictionary.save(f"./data/dictionaries/{news_publisher.value}/{year_range_str}.dict")
#     corpora.MmCorpus.serialize(f"./data/corpora/{year_range_str}.mm", corpus_with_dates)


def train_lda_model(corpus, dictionary, num_topics=20, passes=10):
    """
    Train LDA model using Gensim.
    """
    lda = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        passes=passes,
        random_state=42
    )
    return lda


def store_lda_model(lda_model: LdaModel, news_publisher: NewsPublisher) -> str:
    year_range_str = get_year_range_str(TRAINING_MIN_DATE.year, TRAINING_MAX_DATE.year)
    output_dir = os.path.join(LDA_MODELS_DIR, news_publisher.value, year_range_str)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"lda_{year_range_str}.model")
    lda_model.save(output_path)
    logging.info(f"Stored LDA model in {output_path}")

    return output_path


def load_lda_model(
        news_publisher: NewsPublisher,
        start_year: int,
        end_year: int,
) -> Optional[LdaModel]:
    years_range_str = get_year_range_str(start_year, end_year)
    model_path = os.path.join(LDA_MODELS_DIR, news_publisher.value, years_range_str, f"lda_{years_range_str}.model")
    return LdaModel.load(model_path)
