from datetime import date

from core.lib.news_publisher import NewsPublisher

NEWS_PUBLISHER = NewsPublisher.KOMMERSANT
TICKER="LKOH"
TRAINING_YEARS = [2021, 2022, 2023] # TODO replace with min and max date (below)
# Adjust to match the exact date range which the news data covers.
TRAINING_MIN_DATE = date(2016, 1, 4)
TRAINING_MAX_DATE = date(2023, 12, 29)
# Data paths
RAW_NEWS_DIR = "./data/raw/news"
MARKET_SERIES_DIR = "./data/raw/market_series"
PREPROCESSED_NEWS_DIR = "./data/preprocessed_news"
MYSTEM_PATH = "./core/lib/mystem"
LDA_MODELS_DIR = "./data/models/lda"
WEEKLY_BOWS_DIR = "./data/sttm_weekly_bows"
TTS_DIR = "./data/tts"
STTM_INDICES_DIR = "./data/sttm_indices"

TEST_YEAR = TRAINING_YEARS[-1] + 1 if True else None
