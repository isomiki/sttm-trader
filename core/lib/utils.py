from datetime import date


def get_week_date_range(year: int, week: int):
    start_date = date.fromisocalendar(year, week, 1)
    end_date = date.fromisocalendar(year, week, 7)
    return start_date, end_date
