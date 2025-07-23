import os
from datetime import date
from typing import Optional

from gensim import models

from core.config import LDA_MODELS_PATH_PARENT, TRAINING_MIN_DATE
from core.lib.news_data_manager import load_news_tokens_for_year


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
        new_tokens = load_news_tokens_for_year(news_publisher, y, min_date, max_date)
        documents.extend(new_tokens)
    return documents


def get_year_range_str(training_years: list[int]) -> str:
    year_range = str(training_years[0])
    if len(training_years) >= 2:
        year_range += f"_to_{training_years[-1]}"
    return year_range


# Unused, but left here in case it's needed
# def store_dictionary_and_corpus(dictionary, corpus_with_dates, news_publisher, training_years):
#     dictionary_dir = os.path.join("./data/dictionaries", news_publisher.value)
#     os.makedirs(dictionary_dir, exist_ok=True)
#     year_range_str = get_year_range_str(training_years)
#     dictionary.save(f"./data/dictionaries/{news_publisher.value}/{year_range_str}.dict")
#     corpora.MmCorpus.serialize(f"./data/corpora/{year_range_str}.mm", corpus_with_dates)


def store_model(model, news_publisher, training_years):
    output_dir = os.path.join(LDA_MODELS_PATH_PARENT, news_publisher.value)
    os.makedirs(output_dir, exist_ok=True)
    year_range_str = get_year_range_str(training_years)
    output_path = os.path.join(output_dir, f"lda_{year_range_str}.model")
    model.save(output_path)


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
