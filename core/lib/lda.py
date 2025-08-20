import logging
import os
from typing import Optional

from gensim.models import LdaModel

from core.config import LDA_MODELS_DIR
from core.config import TRAINING_START_YEAR, TRAINING_END_YEAR
from core.lib.news_publisher import NewsPublisher
from core.lib.utils import get_year_range_str

logging.basicConfig(level=logging.DEBUG)


def train_lda_model(corpus, dictionary, num_topics=20, passes=10):
    lda = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        passes=passes,
        random_state=42
    )
    return lda


def store_lda_model(
        lda_model: LdaModel,
        news_publisher: NewsPublisher,

) -> str:
    year_range_str = get_year_range_str(TRAINING_START_YEAR, TRAINING_END_YEAR)
    output_dir = os.path.join(LDA_MODELS_DIR, news_publisher.value, year_range_str)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"lda.model")
    lda_model.save(output_path)
    logging.info(f"Stored LDA model in {output_path}")

    return output_path


def load_lda_model(
        news_publisher: NewsPublisher,
        start_year: int,
        end_year: int,
) -> Optional[LdaModel]:
    years_range_str = get_year_range_str(start_year, end_year)
    model_path = os.path.join(LDA_MODELS_DIR, news_publisher.value, years_range_str, f"lda.model")
    return LdaModel.load(model_path)
