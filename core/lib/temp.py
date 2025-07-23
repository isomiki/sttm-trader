import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple


def iso_year_week_to_date_range(year: int, week: int) -> Tuple[datetime, datetime]:
    # ISO weeks start with Monday
    # Find the Monday of the given ISO year-week
    # ISO calendar: isocalendar() returns (year, week, weekday)
    # The first ISO week is the one with the year's first Thursday

    # January 4th is always in week 1 per ISO
    jan4 = datetime(year, 1, 4)
    start_of_week = jan4 + timedelta(days=(week - 1) * 7)
    # Move back to Monday of that week
    start_of_week -= timedelta(days=start_of_week.isoweekday() - 1)
    end_of_week = start_of_week + timedelta(days=6)
    return start_of_week, end_of_week


def load_market_data_xlsx(file_path: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
    # Load market data from XLSX, filter to date range [start_date, end_date]
    df = pd.read_excel(file_path, parse_dates=['Date'])
    df = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)]
    # Sort by date for time series continuity
    df = df.sort_values('Date').reset_index(drop=True)
    return df


def aggregate_weekly_market_returns(df: pd.DataFrame) -> pd.DataFrame:
    # Aggregate daily OHLCV to weekly returns aligned to ISO weeks
    # Return weekly DataFrame indexed by ISO year-week: columns include 'return'

    df['ISO_Year'] = df['Date'].dt.isocalendar().year
    df['ISO_Week'] = df['Date'].dt.isocalendar().week

    # Use adjusted close or close price for returns - assuming 'Close' column
    weekly = df.groupby(['ISO_Year', 'ISO_Week']).agg(
        open=('Open', 'first'),
        close=('Close', 'last'),
        volume=('Volume', 'sum'),
    ).reset_index()

    # Compute weekly returns as (close/open) - 1
    weekly['return'] = (weekly['close'] / weekly['open']) - 1
    return weekly


def align_topic_and_market_data(
        topic_df: pd.DataFrame,
        market_weekly_df: pd.DataFrame,
        year_col='year',
        week_col='week'
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # topic_df has columns: [year_col, week_col, topic_vector...]
    # market_weekly_df has columns: ['ISO_Year', 'ISO_Week', 'return', ...]
    # Align on (year, week), inner join, output matching arrays

    merged = topic_df.merge(
        market_weekly_df,
        left_on=[year_col, week_col],
        right_on=['ISO_Year', 'ISO_Week'],
        how='inner'
    )
    # Extract aligned topic vectors and returns
    topic_vectors = merged.loc[:,
                    merged.columns.difference([year_col, week_col, 'ISO_Year', 'ISO_Week', 'return'])].to_numpy()
    returns = merged['return'].to_numpy()
    return topic_vectors, returns

# Example usage:
# for each (year, week) in your dataset:
#   start_date, end_date = iso_year_week_to_date_range(year, week)
#   df_week = load_market_data_xlsx(f"market_{year}_{week}.xlsx", start_date, end_date)
#   weekly_market = aggregate_weekly_market_returns(df_week)
#   topic_vectors_aligned, returns_aligned = align_topic_and_market_data(topic_df, weekly_market)

# For organizing temporal batching and retraining cycles:
# - Store topic and market data indexed by (year, week).
# - Use a sliding window or expanding window over weeks for model retraining.
# - Encapsulate loading, alignment, and feature extraction per batch in reusable functions.
# - Use consistent date index to prevent temporal leakage during training and evaluation.

# This foundation supports calculation of correlations and STTM index construction downstream.
