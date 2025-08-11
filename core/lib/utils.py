from datetime import date


def get_week_date_range(year: int, week: int):
    start_date = date.fromisocalendar(year, week, 1)
    end_date = date.fromisocalendar(year, week, 7)
    return start_date, end_date


def get_year_range_str(start_year: int, end_year: int) -> str:
    year_range = str(start_year)
    if end_year > start_year:
        year_range += f"_to_{end_year}"
    return year_range
