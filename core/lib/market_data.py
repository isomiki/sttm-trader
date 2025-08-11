import os
from datetime import date

import pandas as pd

from core.config import MARKET_SERIES_DIR


def load_market_data(ticker: str, start_date: date, end_date: date) -> pd.DataFrame:
    file_name = f"{ticker}.xlsx"
    return load_market_data_file(file_name, start_date, end_date)


def load_market_data_file(file_name: str, start_date: date, end_date: date) -> pd.DataFrame:
    file_path = os.path.join(MARKET_SERIES_DIR, file_name)
    df = pd.read_excel(file_path, parse_dates=["Date"], date_format="%d.%m.%Y", engine="openpyxl")
    df.columns = [col.strip().lower() for col in df.columns]
    # _index = cast(pd.DatetimeIndex, df.index)

    # Convert numeric columns except 'volume'
    for col in df.columns:
        if col != "volume" and col != "date":
            df[col] = (
                df[col].astype(str)
                .str.replace('.', '', regex=False)
                .str.replace(',', '.', regex=False)
                .astype(float)
            )

    df = df.set_index("date").sort_index()

    _index = df.index
    start_date = pd.Timestamp(start_date)
    end_date = pd.Timestamp(end_date)
    df = df.loc[(_index >= start_date) & (_index <= end_date)]

    return df


def compute_weekly_returns(df: pd.DataFrame) -> pd.Series:
    if df.index.name != 'date':
        raise ValueError("Expected index to be 'date'")

    df = df.copy()
    iso_cal = df.index.isocalendar()
    df['year'] = iso_cal['year']
    df['week'] = iso_cal['week']

    grouped = df.groupby(['year', 'week'])
    ohlc = grouped.agg(first_open=('open', 'first'), last_close=('close', 'last'))

    # returns = np.sign(ohlc['last_close'] - ohlc['first_open'])
    returns = (ohlc['last_close'] - ohlc['first_open']) / ohlc['first_open']
    returns.index.name = None

    return returns
