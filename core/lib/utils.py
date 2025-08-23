from datetime import date, timedelta

import numpy as np
import pandas as pd

from core.lib.market_data import load_market_data_file


def get_week_date_range(year: int, week: int):
    start_date = date.fromisocalendar(year, week, 1)
    end_date = date.fromisocalendar(year, week, 7)
    return start_date, end_date


def get_year_range_str(start_year: int, end_year: int) -> str:
    year_range = str(start_year)
    if end_year > start_year:
        year_range += f"_to_{end_year}"
    return year_range


def ticker_from_file_name(file_name: str) -> str:
    return file_name.split(".")[0]


def sigmoid(x, a, b, c, d):
    return a / (1 + np.exp(-b * (x - c))) + d


def iso_next_week(w: tuple[int, int]) -> tuple[int, int]:
    """Given (iso_year, iso_week) return the next (iso_year, iso_week)."""
    y, wk = w
    # Monday of that ISO week
    d = date.fromisocalendar(y, wk, 1)
    d_next = d + timedelta(days=7)
    y2, wk2, _ = d_next.isocalendar()
    return y2, wk2


def get_min_max_dates(start_year: int, end_year: int) -> tuple[date, date]:
    start_date = pd.Timestamp(start_year, 1, 1)
    end_date = pd.Timestamp(end_year, 12, 31)

    # Note: this uses only 1 ticker, but that's acceptable even if others have missing days around start/end.
    market_data = load_market_data_file("MOEX.xlsx", start_date, end_date)

    if market_data.empty:
        raise Exception(f"No data found for {start_date} to {end_date}")

    # TODO: minor improvement - first market week is not used, we can align with first news week instead.
    first_date_in_market = market_data.index[0].date()
    last_date_in_market = market_data.index[-1].date()

    first_iso_date_in_start_year, last_iso_date_in_end_year = iso_week_bounds(start_year, end_year)

    min_date = max(first_iso_date_in_start_year, first_date_in_market)
    max_date = min(last_iso_date_in_end_year, last_date_in_market)

    return min_date, max_date


def iso_week_bounds(start_year: int, end_year: int) -> tuple[date, date]:
    start_date = pd.Timestamp(start_year, 1, 1)
    end_date = pd.Timestamp(end_year, 12, 31)

    current = start_date
    while current.isocalendar()[0] != start_year:
        current += timedelta(days=1)
    first_date_in_start_year = current

    current = end_date
    while current.isocalendar()[0] != end_year:
        current -= timedelta(days=1)
    last_date_in_end_year = current

    return first_date_in_start_year.date(), last_date_in_end_year.date()
