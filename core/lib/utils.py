from datetime import date


def get_week_date_range(year: int, week: int):
    start_date = date.fromisocalendar(year, week, 1)
    end_date = date.fromisocalendar(year, week, 7)
    return start_date, end_date


def get_year_range_str(years: list[int]) -> str:
    year_range = str(years[0])
    if len(years) >= 2:
        year_range += f"_to_{years[-1]}"
    return year_range
