from core.lib.news_publisher import NewsPublisher

# News publisher to train on.
NEWS_PUBLISHER = NewsPublisher.KOMMERSANT

# Range of years to use for training (inclusive).
TRAINING_START_YEAR = 2016
TRAINING_END_YEAR = 2021

# Data paths, both input and output.
RAW_NEWS_DIR = "./data/raw/news"
MARKET_SERIES_DIR = "./data/raw/market_series"
PREPROCESSED_NEWS_DIR = "./data/preprocessed_news"
MYSTEM_PATH = "./core/lib/mystem"
LDA_MODELS_DIR = "./data/models/lda"
TOPIC_TONALITIES_DIR = "./data/topic_tonalities"
TTS_DIR = "./data/tts"
STTM_INDICES_DIR = "./data/sttm_indices"
BACKTEST_RESULTS_DIR = "./data/backtest_results"
AGGREGATED_RESULTS_DIR = "./data/aggregated_results"
