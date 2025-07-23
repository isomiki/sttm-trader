import os
from datetime import date

import numpy as np
import pandas as pd

from core.config import MARKET_SERIES_PATH_PARENT


def load_market_data_excel(ticker: str, start_date: date, end_date: date) -> pd.DataFrame:
    file_name = f"{ticker}.xlsx"
    file_path = os.path.join(MARKET_SERIES_PATH_PARENT, file_name)
    df = pd.read_excel(file_path, parse_dates=["Date"])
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
    df = df.copy()

    if df.index.name != 'date':
        raise ValueError("Expected index to be 'date'")

    df['ISO_Year'] = df.index.isocalendar().year
    df['ISO_Week'] = df.index.isocalendar().week

    grouped = df.groupby(['ISO_Year', 'ISO_Week'])
    weekly_open = grouped[['open']].apply(lambda x: x.loc[x.index.min()]['open'])
    weekly_close = grouped[['close']].apply(lambda x: x.loc[x.index.max()]['close'])

    # returns = np.log(weekly_close / weekly_open)
    returns = np.sign(weekly_close - weekly_open)
    returns.index.names = ['year', 'week']

    return returns
