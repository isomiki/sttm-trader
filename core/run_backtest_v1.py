import os
from collections import defaultdict
from datetime import date

import numpy as np
from gensim import models

from core.config import LDA_MODELS_PATH_PARENT, NEWS_PUBLISHER, TRAINING_YEARS
from core.lib.market_data import load_market_data_excel
from core.lib.sttm_lda import compute_weekly_topic_vectors, load_sttm_correlation_vector
from core.lib.topic_modeling.lda import load_news_tokens, get_year_range_str
from core.lib.topic_modeling.topic_modeling import build_bows_with_dates

_BACKTEST_YEAR = 2024
_BACKTEST_TICKER = "RTSI"


def _load_data():
    years_range = get_year_range_str(TRAINING_YEARS)
    model_path = os.path.join(LDA_MODELS_PATH_PARENT, NEWS_PUBLISHER.value, f"lda_{years_range}.model")
    lda_model = models.LdaModel.load(model_path)
    documents = load_news_tokens(NEWS_PUBLISHER, [_BACKTEST_YEAR])
    sttm_correlation_vector = load_sttm_correlation_vector(_BACKTEST_TICKER)
    market_data = load_market_data_excel(
        _BACKTEST_TICKER,
        date(_BACKTEST_YEAR, 1, 1),
        date(_BACKTEST_YEAR, 12, 31)
    )
    return lda_model, documents, sttm_correlation_vector, market_data


def _get_weekly_bows(documents: list[tuple[date, list[str]]]) -> dict[tuple[int, int], list[list[tuple[int, int]]]]:
    _, bows_with_dates = build_bows_with_dates(documents)
    weekly_bows = defaultdict(list)
    for doc_date, bows in bows_with_dates:
        year, week, _ = doc_date.isocalendar()
        if year != _BACKTEST_YEAR:
            continue
        weekly_bows[(year, week)].append(bows)

    sorted_weekly_bows = sorted(weekly_bows.items())
    return dict(sorted_weekly_bows)


def _run_sttm_backtest_v1(
        lda_model,
        weekly_bows_for_year,  # Dict[(year, week)] -> List[BoW]
        sttm_correlation_vector,  # 1D np.array
        market_data_for_year  # DataFrame with DateTimeIndex and ['close'] column
):
    # 1. Generate weekly topic vectors
    weekly_topic_vectors = compute_weekly_topic_vectors(weekly_bows_for_year, lda_model)

    # 2. Compute STTM index as projection
    sttm_values = weekly_topic_vectors @ sttm_correlation_vector  # shape: (n_weeks,)

    # 3. Generate trading positions
    positions = np.sign(sttm_values)

    # 4. Prepare market data: weekly returns
    market_data_for_year = market_data_for_year.copy()
    market_data_for_year["date"] = market_data_for_year.index
    market_data_for_year["week"] = market_data_for_year["date"].dt.isocalendar().week
    market_data_for_year["year"] = market_data_for_year["date"].dt.isocalendar().year
    weekly_close = market_data_for_year.groupby(["year", "week"])["close"].last()
    weekly_returns = weekly_close.pct_change().shift(-1).dropna().values  # forward-looking

    # 5. Strategy returns (aligned)
    strategy_returns = positions[:-1] * weekly_returns

    # 6. Accumulate equity
    equity_curve = np.cumprod(1 + strategy_returns)

    return {
        "sttm_values": sttm_values,
        "positions": positions,
        "weekly_returns": weekly_returns,
        "strategy_returns": strategy_returns,
        "equity_curve": equity_curve
    }


def _write_results(results):
    file_name = "sttm_v0_1" + "_" + _BACKTEST_TICKER + "_" + str(_BACKTEST_YEAR)
    output_path = os.path.join("./data/results", file_name + ".txt")
    with open(output_path, 'w') as f:
        for key, value in results.items():
            f.write(f"{key}:\n")
            f.write(str(value))
            f.write("\n\n")

def _run():
    lda_model, documents, sttm_correlation_vector, market_data = _load_data()
    weekly_bows = _get_weekly_bows(documents)
    result = _run_sttm_backtest_v1(lda_model, weekly_bows, sttm_correlation_vector, market_data)
    _write_results(result)
    print("DONE")


_run()
