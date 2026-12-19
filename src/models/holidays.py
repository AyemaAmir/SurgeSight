"""US federal holidays by week. Planned care stops around them, so beds empty and refill. The calendar is known
years ahead, so using the holiday of the week being forecast is not looking into the future."""

from datetime import timedelta

from pandas.tseries.holiday import USFederalHolidayCalendar
from pyspark.sql import functions as F


def holiday_weeks(first="2019-12-01", last="2026-01-01"):    # the data starts on 29 December 2019
    """{Sunday that starts the week: number of the holiday in it}. Weeks without one are left out."""
    days = USFederalHolidayCalendar().holidays(first, last, return_name=True)
    number = {name: i for i, name in enumerate(sorted(set(days)), 1)}
    weeks = {}
    for day, name in days.items():
        weeks.setdefault((day - timedelta(days=(day.dayofweek + 1) % 7)).date(), number[name])
    return weeks


def holiday_in(week_column):
    """Spark column: the holiday number of that week, or 0."""
    pairs = [F.lit(x) for week, number in holiday_weeks().items() for x in (str(week), number)]
    return F.coalesce(F.create_map(*pairs)[week_column.cast("string")], F.lit(0))
