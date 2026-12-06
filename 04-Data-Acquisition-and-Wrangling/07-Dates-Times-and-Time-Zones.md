---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [reading-and-writing-data-files, pandas-data-model-indexing-and-selection]
est_hours: 3
sources: [McKinney - Python for Data Analysis 3rd ed ch 11, ISO 8601-1 2019 - Date and time representations, RFC 3339 - Date and Time on the Internet - Timestamps 2002, IANA Time Zone Database, https://pandas.pydata.org/docs/user_guide/timeseries.html, https://docs.python.org/3/library/zoneinfo.html]
---

# Dates, Times and Time Zones

Time looks like a number but behaves like a political institution: months have different lengths, days can last 23 or 25 hours, and the same wall-clock reading can happen twice or not at all.
Most date bugs are silent, and they surface months later as a daily metric that dips every March.

## TL;DR

- Parse with an explicit format; ambiguous strings such as `05/01/2024` parse without error in either order, and `dayfirst=True` with mixed formats even turns ISO `2024-01-05` into May 1.
- Store and compute instants in UTC, convert to local time only for display and for local-calendar features; `tz_localize` attaches a zone to a naive time, `tz_convert` moves an aware time to another zone.
- Daylight saving time creates nonexistent local times (2:30 a.m. on spring-forward day), ambiguous ones (1:30 a.m. on fall-back day), and 23- and 25-hour days.
- `Timedelta(days=1)` adds 24 elapsed hours; `DateOffset(days=1)` adds one calendar day; they disagree across DST.
- A `Timestamp` is an instant, a `Period` is a span (a month, a fiscal quarter); month arithmetic clips (January 31 plus one month is February 29 in 2024) and is not associative.
- Business-day logic needs a holiday calendar: November 2024 has 21 weekdays but 19 US federal business days.

## Learning objectives

- Parse dates, epochs and Excel serials correctly and detect when parsing went wrong.
- Distinguish naive and aware timestamps, and localize versus convert.
- Handle daylight-saving gaps and overlaps explicitly.
- Choose between `Timedelta`, `DateOffset`, `Period` and calendar offsets for date arithmetic.
- Count and shift business days with a holiday calendar.

## Core concepts

### The pandas time types

| Type | What it is | Example | Arithmetic |
| :--- | :--- | :--- | :--- |
| `Timestamp` / `datetime64` | An instant (naive or with a zone) | `2024-03-04 09:00` | Subtracting gives a `Timedelta` |
| `Timedelta` / `timedelta64` | An exact elapsed duration | `1 days 02:00:00` | Physical time: 24 hours per day |
| `DateOffset` and offsets (`MonthEnd`, `BDay`) | A calendar rule | `+1 month`, `next month end` | Calendar time: respects month length, DST, holidays |
| `Period` | A span of time with a frequency | `2024-01` (month), `2025Q1` (fiscal quarter) | `+1` moves to the next span |

pandas 3 infers microsecond resolution (`datetime64[us]`) from strings and Python datetimes instead of always using nanoseconds, so dates far from 1970, such as year 2300 or 1600, no longer overflow.
The nanosecond range (1677 to 2262) still applies if you request `datetime64[ns]` explicitly.

### Parsing

Date strings come in many formats, and the most dangerous are the ones that parse in more than one way.

| Input | Risk | Remedy |
| :--- | :--- | :--- |
| `03/04/2024` | US month-first or European day-first: both valid | `format="%m/%d/%Y"` or `"%d/%m/%Y"`; check a value with day above 12 |
| A column with several formats | pandas infers the format from the first value and raises on the rest | Fix upstream; else `format="mixed"` and verify |
| `format="mixed", dayfirst=True` | The flag applies to every element, ISO strings included | Split the column by pattern and parse each part with its own format |
| `1700000000000` | Epoch milliseconds read as seconds land in year 55,840 | Check magnitude: 10 digits is seconds, 13 milliseconds, 16 microseconds |
| `45292` | Excel serial day number | `pd.to_datetime(x, unit="D", origin="1899-12-30")` |
| `2024-03-04T09:00:00+01:00` | ISO 8601 / RFC 3339 with an offset | Parses to an aware timestamp; this is the format to emit |

> [!tip] Intuition
> A successful parse proves only that the string was a date, not that it was the right date.
> Validate parsed dates against something you know: min and max in a plausible window, weekday patterns, no events before the company existed.

When writing dates, use ISO 8601 with an explicit offset or `Z` for UTC (`2024-03-04T08:00:00Z`): it sorts lexically, it is unambiguous, and every tool reads it.

### Naive, aware, localize, convert

A **naive** timestamp has no zone: `2024-07-01 09:00` could be any of 24-plus instants.
An **aware** timestamp carries a zone or offset and denotes one instant.

- `tz_localize(zone)` declares what zone a naive wall-clock reading was in.
  It keeps the wall clock and fixes the instant.
- `tz_convert(zone)` re-expresses an aware instant in another zone.
  It keeps the instant and changes the wall clock.

Comparing naive with aware timestamps raises `TypeError`, which is a feature: it stops you mixing the two silently.

Use IANA zone names (`America/New_York`, `Europe/Berlin`), not abbreviations (`EST` is a fixed offset with no DST; `IST` means India, Ireland or Israel) and not fixed offsets, because offsets change with DST and with legislation.
The zone rules come from the IANA time-zone database, which Python reads through `zoneinfo`; see [TDE on datetime and zoneinfo](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/Python_Zero_to_Godhood/Chapter_35_The_Anatomy_of_Time_datetime_zoneinfo.md) for the standard-library mechanics.

```mermaid
flowchart LR
    A["Raw string or epoch"] --> B["Parse with explicit format<br/>(naive, or aware if it has an offset)"]
    B --> C{"Has offset or zone?"}
    C -- yes --> D["tz_convert('UTC')"]
    C -- "no: known source zone" --> E["tz_localize(source zone,<br/>ambiguous=..., nonexistent=...)"] --> D
    D --> F[("Store and join in UTC")]
    F --> G["tz_convert(user or business zone)<br/>for hour-of-day, day-of-week, daily totals, display"]
```

### Daylight saving time

In zones with DST the local clock jumps:

- **Spring forward**: in New York on 2024-03-10 the clock goes from 01:59:59 to 03:00:00.
  Local 02:30 does not exist; `tz_localize` raises unless told `nonexistent="shift_forward"`, `"shift_backward"`, `"NaT"` or a `Timedelta`.
- **Fall back**: on 2024-11-03 the clock goes from 01:59:59 back to 01:00:00.
  Local 01:30 happens twice; `tz_localize` raises unless told `ambiguous=True` (the first, DST occurrence), `False` (the second), `"NaT"`, or an array saying which.
- Those local days last 23 and 25 hours.
  A daily total in local time is low by 1/24 in March and high by 1/24 in November, which looks like a real effect on a dashboard.

| Question | Use |
| :--- | :--- |
| "Exactly 24 hours later" (a session timeout, a sensor cadence) | `ts + pd.Timedelta(days=1)` |
| "Same local time tomorrow" (a daily reminder, opening hours) | `ts + pd.DateOffset(days=1)` |
| "Events per local calendar day" | Convert to the local zone, then `dt.date` or `resample("D")` |
| "Hour-of-day feature for a model" | Local hour, from aware timestamps converted to the user's zone |

> [!warning] Daily aggregates over DST changes
> Resample in the zone whose days you mean, and remember that two of those days are not 24 hours long.
> For per-hour rates, divide by the actual number of hours in the day.

### Calendar arithmetic

Month arithmetic is a convention, not mathematics.
`DateOffset(months=1)` keeps the day of month and clips to the month's end when needed, so January 31 plus one month is February 29 (in 2024), and adding a month twice gives March 29 while adding two months gives March 31.
Anchored offsets (`MonthEnd`, `MonthBegin`, `QuarterEnd`, `BDay`) roll to the next anchor: `2024-01-15 + MonthEnd(1)` is January 31, and `2024-01-31 + MonthEnd(1)` is February 29.

A **Period** is the right type for "a month" or "a fiscal quarter".
`Period("2024-01", "M")` spans January 1 00:00 to January 31 23:59:59.999999, and `Q-JUN` quarters belong to fiscal years ending in June, so August 15, 2024 falls in `2025Q1`.
Convert periods with `to_timestamp(how="start")` or `how="end"`, and timestamps with `dt.to_period("M")`.

Week numbers have several definitions.
ISO 8601 weeks start on Monday, and week 1 is the week containing the year's first Thursday, so 2024-12-30 is in ISO week 1 of 2025 and 2021-01-01 in week 53 of 2020.
`strftime("%U")` (Sunday-start) and `"%W"` (Monday-start) count differently again.
Use `dt.isocalendar()` and carry the ISO year with the week.

### Business days and holidays

Weekday counts are not business-day counts.
`np.busday_count`, `pd.bdate_range` and `BDay` know weekends only; `CustomBusinessDay(calendar=USFederalHolidayCalendar())` or `np.busday_count(..., holidays=[...])` add holidays.
Real business calendars (exchange holidays, company shutdowns, regional holidays) must be maintained as data, and their history matters: a holiday added this year should not change last year's counts.

> [!info] Covered in depth elsewhere
> Resampling, lags, rolling windows and the rest of time-series preparation live in [Time-Series Data Fundamentals](../14-Time-Series-and-Forecasting/01-Time-Series-Data-Fundamentals.md); point-in-time correctness of features is in [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md).

## Worked examples

All numbers below are computed in [code/dates_times_and_time_zones.py](code/dates_times_and_time_zones.py).

### Example 1: four ways parsing goes wrong

- `pd.to_datetime(["2024-01-05", "05/01/2024", "Jan 5 2024"])` raises: the format is inferred from the first element.
- With `format="mixed"` the three become January 5, May 1 and January 5.
- With `format="mixed", dayfirst=True` they become May 1, January 5 and January 5: the ISO string was flipped too.
- The epoch value 1,700,000,000,000 is 2023-11-14 22:13:20 as milliseconds, year 55,840 as seconds, and 1,700,000,000 read as milliseconds is 1970-01-20 16:13:20.
- The Excel serial 45292 with origin 1899-12-30 is 2024-01-01.

### Example 2: localize versus convert

`Timestamp("2024-07-01 09:00").tz_localize("America/New_York")` is 09:00-04:00; converting it to UTC gives 13:00+00:00, and the two compare equal because they are the same instant.
The same 09:00 New York reading in January converts to 14:00 UTC, because winter time is UTC-5.
Comparing the naive original with either aware value raises `TypeError`.

### Example 3: daylight saving time in New York, 2024

- Localizing 2024-03-10 02:30 raises; with `nonexistent="shift_forward"` it becomes 03:00-04:00.
- Localizing 2024-11-03 01:30 raises; `ambiguous=True` gives 01:30-04:00 and `ambiguous=False` 01:30-05:00, one hour apart.
- Consecutive local midnights around the changes are 24, 23, 24 hours apart in March and 24, 25, 24 in November.
- From 2024-03-09 12:00, adding `Timedelta(days=1)` gives 13:00 the next day (24 elapsed hours) and adding `DateOffset(days=1)` gives 12:00 (one calendar day).
- Five hourly UTC-spaced timestamps starting at local midnight on November 3 show the local wall clock 00:00, 01:00, 01:00, 02:00, 03:00: grouping by naive local hour double-counts 01:00.

### Example 4: calendar arithmetic and periods

| Expression | Result |
| :--- | :--- |
| `2024-01-31 + DateOffset(months=1)` | 2024-02-29 |
| `... + DateOffset(months=1)` again | 2024-03-29 |
| `2024-01-31 + DateOffset(months=2)` | 2024-03-31 |
| `2024-01-15 + MonthEnd(1)` | 2024-01-31 |
| `2024-01-31 + MonthEnd(1)` | 2024-02-29 |
| `Period("2024-01", "M") + 1` | 2024-02 |
| `Timestamp("2024-08-15").to_period("Q-JUN")` | 2025Q1 |
| ISO week of 2024-12-30 | 2025, week 1 (while `%U` says 52) |
| ISO week of 2021-01-01 | 2020, week 53 |

### Example 5: business days

November 2024 has 21 weekdays (`bdate_range` and `np.busday_count` agree) but 19 US federal business days, because of Veterans Day (November 11) and Thanksgiving (November 28).
Two business days after Wednesday, November 27 is Monday, December 2.
A support ticket opened Friday, November 22 and closed Monday, December 2 was open 10 calendar days but 5 business days (counting the open day, excluding the close day and Thanksgiving): a service-level agreement must say which.

## Pitfalls

- **Parsing without a format.**
  Always pass `format=`; after parsing, check min, max and a sample against the raw strings.
- **Mixing naive and aware timestamps across tables.**
  Normalize every table to UTC at ingestion; join on UTC.
- **Using fixed offsets or abbreviations as zones.**
  `-05:00` is wrong half the year in New York; use IANA names.
- **Computing local features from UTC.**
  Hour-of-day and day-of-week features must be in the user's or store's local time, or "Monday morning" smears across two days.
- **Assuming every day has 24 hours.**
  Rates per hour and daily totals near DST changes need the true day length.
- **Using `Timedelta` for calendar logic, or `DateOffset` for elapsed time.**
  Decide whether you mean physical or calendar time.
- **Week numbers without the ISO year.**
  Week 1 of 2025 starts on 2024-12-30; key by `(iso_year, iso_week)`.
- **Hard-coding holidays.**
  Keep holiday calendars as versioned data, by region.
- **Epoch unit guesses.**
  Check digit counts and the resulting date range before trusting `unit=`.

## Flashcards

#flashcards/ds/wr

What is the difference between `tz_localize` and `tz_convert`?
?
`tz_localize` attaches a zone to a naive time, keeping the wall clock and fixing the instant; `tz_convert` changes the zone of an aware time, keeping the instant and changing the wall clock.

Why store timestamps in UTC?
?
UTC has no DST gaps or overlaps, so instants are unique, sortable and joinable; convert to local zones only for display and local-calendar features.

What happens to local 2:30 a.m. on a spring-forward day?
?
It does not exist; `tz_localize` raises unless you choose `nonexistent=` (shift forward, shift backward, NaT or a timedelta).

What happens to local 1:30 a.m. on a fall-back day?
?
It occurs twice; `tz_localize` raises unless you choose `ambiguous=` (True for the first, DST occurrence, False for the second).

How do `Timedelta(days=1)` and `DateOffset(days=1)` differ across a DST change?
?
`Timedelta` adds exactly 24 elapsed hours (the wall clock moves by an hour); `DateOffset` adds one calendar day (same wall-clock time).

What is January 31 plus one month in pandas, in 2024?
?
February 29: `DateOffset(months=1)` clips to the month end, so month arithmetic is not associative.

When should you use a Period instead of a Timestamp?
?
When the value is a span, such as a month, a quarter or a fiscal year, rather than an instant.

Why is `format="mixed", dayfirst=True` dangerous?
?
`dayfirst` applies to every element, so even ISO strings like `2024-01-05` are read as year-day-month and become May 1.

Which ISO week contains 2024-12-30?
?
Week 1 of ISO year 2025, because ISO week 1 is the week containing the year's first Thursday.

## Connections

- Before this: [Reading and Writing Data Files](01-Reading-and-Writing-Data-Files.md) and [pandas Data Model, Indexing and Selection](../03-Python-Data-Stack/03-pandas-Data-Model-Indexing-and-Selection.md).
- Next: [Time-Series Data Fundamentals](../14-Time-Series-and-Forecasting/01-Time-Series-Data-Fundamentals.md) for resampling and lags, and [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md) for calendar features.
- Related: [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) (point-in-time joins) and [Funnels, Cohorts and Retention Analysis](../16-Product-Analytics/02-Funnels-Cohorts-and-Retention-Analysis.md) (cohort periods).
- In The-Distinguished-Engineer: [datetime and zoneinfo internals](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/Python_Zero_to_Godhood/Chapter_35_The_Anatomy_of_Time_datetime_zoneinfo.md) and [time zones on the command line](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/19-Shell-and-Unix-Engineering/08-Coreutils-and-the-Userland/date-and-Time-Zones.md).
- Labs: [Working with Dates and Times in Python](../90-Archive/04-Data-Wrangling/Working-with-Dates-and-Times-in-Python), and the pandas notebooks on [to_datetime](../90-Archive/03-Python/Pandas/17_ts_to_date_time), [periods](../90-Archive/03-Python/Pandas/18_ts_period), [time zones](../90-Archive/03-Python/Pandas/19_ts_timezone) and [holidays](../90-Archive/03-Python/Pandas/16_ts_holidays).

## Further reading

- [pandas user guide: time series and date functionality](https://pandas.pydata.org/docs/user_guide/timeseries.html): offsets, periods, time zones and resampling.
- McKinney, *Python for Data Analysis*, 3rd edition, chapter 11: time series.
- [Python `zoneinfo` documentation](https://docs.python.org/3/library/zoneinfo.html) and the IANA Time Zone Database it reads.
- ISO 8601-1:2019, date and time representations, and RFC 3339 (2002), its internet profile for timestamps.
