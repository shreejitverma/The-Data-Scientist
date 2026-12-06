"""Numbers quoted in 07-Dates-Times-and-Time-Zones.md.

Run from this folder: python dates_times_and_time_zones.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

NY = "America/New_York"


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def example_1_parsing() -> None:
    """Explicit formats, mixed formats, dayfirst surprises, epochs and Excel serials."""
    s = pd.to_datetime(pd.Series(["2024-03-04", "2024-12-25"]))
    print(f"ex1 default resolution={s.dtype} year 2300 ok={pd.Timestamp('2300-01-01').year}")
    assert str(s.dtype) == "datetime64[us]"  # pandas 3 infers microseconds, not nanoseconds
    assert str(pd.to_datetime(["1600-01-01"]).dtype) == "datetime64[us]"  # no overflow

    mixed = ["2024-01-05", "05/01/2024", "Jan 5 2024"]
    assert raises(lambda: pd.to_datetime(mixed))  # format inferred from the first element
    month_first = pd.to_datetime(mixed, format="mixed")
    day_first = pd.to_datetime(mixed, format="mixed", dayfirst=True)
    print(f"ex1 mixed, month-first={[d.date().isoformat() for d in month_first]}")
    print(f"ex1 mixed, dayfirst=True={[d.date().isoformat() for d in day_first]}")
    assert [d.strftime("%m-%d") for d in month_first] == ["01-05", "05-01", "01-05"]
    # dayfirst=True even flips the ISO string: 2024-01-05 becomes May 1.
    assert [d.strftime("%m-%d") for d in day_first] == ["05-01", "01-05", "01-05"]

    epoch_ms = 1_700_000_000_000
    right = pd.to_datetime(epoch_ms, unit="ms")
    wrong = pd.to_datetime(epoch_ms, unit="s")
    too_small = pd.to_datetime(epoch_ms // 1000, unit="ms")
    print(f"ex1 epoch as ms={right} as s={wrong} (seconds read as ms={too_small})")
    assert right == pd.Timestamp("2023-11-14 22:13:20")
    assert wrong.year == 55840 and too_small == pd.Timestamp("1970-01-20 16:13:20")

    excel = pd.to_datetime(45292, unit="D", origin="1899-12-30")
    assert excel == pd.Timestamp("2024-01-01")


def example_2_time_zones() -> None:
    naive = pd.Timestamp("2024-07-01 09:00")
    local = naive.tz_localize(NY)  # attach a zone: same wall clock, now a real instant
    utc = local.tz_convert("UTC")  # same instant, different wall clock
    print(f"ex2 localize={local} convert={utc} same instant={local == utc}")
    assert utc.hour == 13 and local == utc
    assert raises(lambda: naive < utc, TypeError)  # naive vs aware never compares

    # The same wall-clock time in winter and summer is a different UTC offset.
    winter = pd.Timestamp("2024-01-15 09:00").tz_localize(NY).tz_convert("UTC")
    assert (winter.hour, utc.hour) == (14, 13)
    # "EST" is a fixed UTC-5 zone with no DST: wrong for New York in July.
    assert str(pd.Timestamp("2024-07-01", tz="EST")).endswith("-05:00")


def example_3_dst() -> None:
    """Spring-forward gaps, fall-back overlaps, 23- and 25-hour days."""
    gap = pd.Timestamp("2024-03-10 02:30")
    overlap = pd.Timestamp("2024-11-03 01:30")
    assert raises(lambda: gap.tz_localize(NY), ValueError)  # nonexistent local time
    assert raises(lambda: overlap.tz_localize(NY), ValueError)  # ambiguous local time
    shifted = gap.tz_localize(NY, nonexistent="shift_forward")
    first = overlap.tz_localize(NY, ambiguous=True)  # True = the DST (earlier) occurrence
    second = overlap.tz_localize(NY, ambiguous=False)
    print(f"ex3 gap shift_forward={shifted}; overlap first={first} second={second}")
    assert str(shifted) == "2024-03-10 03:00:00-04:00"
    assert (second - first) == pd.Timedelta(hours=1)

    days = pd.date_range("2024-03-09", "2024-03-12", freq="D", tz=NY)
    spring = np.asarray((days[1:] - days[:-1]) / pd.Timedelta(hours=1))
    days = pd.date_range("2024-11-02", "2024-11-05", freq="D", tz=NY)
    fall = np.asarray((days[1:] - days[:-1]) / pd.Timedelta(hours=1))
    print(f"ex3 day lengths in hours: spring {spring.tolist()} fall {fall.tolist()}")
    assert spring.tolist() == [24.0, 23.0, 24.0] and fall.tolist() == [24.0, 25.0, 24.0]

    t = pd.Timestamp("2024-03-09 12:00", tz=NY)
    absolute = t + pd.Timedelta(days=1)  # exactly 24 elapsed hours
    calendar = t + pd.DateOffset(days=1)  # same wall-clock time tomorrow
    print(f"ex3 +Timedelta(1 day)={absolute} +DateOffset(days=1)={calendar}")
    assert absolute.hour == 13 and calendar.hour == 12

    # Hourly events in local time: a naive hourly count double-counts the repeated hour.
    hours = pd.date_range("2024-11-03 00:00", periods=5, freq="h", tz=NY)
    wall = hours.tz_localize(None)
    print(f"ex3 fall-back hours local={[h.strftime('%H:%M') for h in wall]}")
    assert wall.duplicated().sum() == 1  # 01:00 appears twice on the wall clock


def example_4_calendar_arithmetic() -> None:
    jan31 = pd.Timestamp("2024-01-31")
    assert jan31 + pd.DateOffset(months=1) == pd.Timestamp("2024-02-29")  # clipped, leap year
    assert jan31 + pd.DateOffset(months=1) + pd.DateOffset(months=1) == pd.Timestamp("2024-03-29")
    assert jan31 + pd.DateOffset(months=2) == pd.Timestamp("2024-03-31")  # not associative
    assert pd.Timestamp("2024-01-15") + pd.offsets.MonthEnd(1) == pd.Timestamp("2024-01-31")
    assert jan31 + pd.offsets.MonthEnd(1) == pd.Timestamp("2024-02-29")  # rolls to the next end

    p = pd.Period("2024-01", freq="M")
    print(f"ex4 period {p} next={p + 1} spans {p.start_time} to {p.end_time}")
    assert str(p + 1) == "2024-02" and p.end_time == pd.Timestamp("2024-01-31 23:59:59.999999")
    fiscal = pd.Timestamp("2024-08-15").to_period("Q-JUN")
    print(f"ex4 2024-08-15 in a fiscal year ending June is {fiscal}")
    assert str(fiscal) == "2025Q1"

    iso = pd.Timestamp("2024-12-30").isocalendar()
    print(f"ex4 2024-12-30 ISO week={iso} %U={pd.Timestamp('2024-12-30').strftime('%U')}")
    assert (iso.year, iso.week) == (2025, 1)
    assert tuple(pd.Timestamp("2021-01-01").isocalendar())[:2] == (2020, 53)


def example_5_business_days() -> None:
    bday_us = CustomBusinessDay(calendar=USFederalHolidayCalendar())
    weekdays = len(pd.bdate_range("2024-11-01", "2024-11-30"))
    business = len(pd.date_range("2024-11-01", "2024-11-30", freq=bday_us))
    np_count = int(np.busday_count("2024-11-01", "2024-12-01"))
    due = pd.Timestamp("2024-11-27") + 2 * bday_us
    print(f"ex5 Nov 2024 weekdays={weekdays} federal business days={business} due date={due}")
    assert weekdays == np_count == 21 and business == 19  # Veterans Day and Thanksgiving
    assert due == pd.Timestamp("2024-12-02")

    # Days-between counts: calendar days versus business days for an SLA.
    opened, closed = pd.Timestamp("2024-11-22"), pd.Timestamp("2024-12-02")
    cal = (closed - opened).days
    biz = int(np.busday_count(opened.date(), closed.date(), holidays=["2024-11-28"]))
    print(f"ex5 ticket open {cal} calendar days, {biz} business days")
    assert (cal, biz) == (10, 5)


if __name__ == "__main__":
    example_1_parsing()
    example_2_time_zones()
    example_3_dst()
    example_4_calendar_arithmetic()
    example_5_business_days()
