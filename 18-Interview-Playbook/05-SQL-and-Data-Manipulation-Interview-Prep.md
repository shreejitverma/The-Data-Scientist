---
type: problem-set
level: core
track: [analyst, product, ml]
status: solid
prereqs: [sql-for-data-scientists, pandas-groupby-aggregation-and-window-operations, pandas-joins-merges-and-concatenation]
est_hours: 6
sources: [Molinaro and de Graaf - SQL Cookbook 2nd ed - O'Reilly 2020, Winand - SQL Performance Explained - 2012, McKinney - Python for Data Analysis 3rd ed - O'Reilly 2022, https://duckdb.org/docs/stable/sql/functions/window_functions, https://pandas.pydata.org/docs/user_guide/groupby.html]
---

# SQL and Data Manipulation Interview Prep

Most data-science loops include a live round where you query tables in SQL or wrangle a DataFrame in pandas, under time pressure, while talking.
These 17 problems are the patterns that come up again and again: top-N per group, running totals, date spines, retention, streaks, funnels, deduplication, sessionization, and the NULL and fan-out traps that quietly produce wrong answers.

## TL;DR

- Most interview SQL is five tools: `GROUP BY`, joins, CTEs, window functions (`ROW_NUMBER`, `DENSE_RANK`, `LAG`, `SUM() OVER`) and `CASE WHEN`; learn them until you write them without thinking.
- Before writing, say the grain of the output ("one row per category and product") and the grain of each input; most wrong answers are grain mistakes.
- Rolling windows over rows are not rolling windows over days: without a date spine, a 7-row average on a sparse series overstated the true 7-day average by 60 percent (1.143 versus 0.714).
- Joining a fact table to a one-to-many table before summing fans out: revenue for two orders read 311.90 instead of 179.58.
- `NOT IN` against a list that contains a NULL returns no rows at all; use `NOT EXISTS` or an anti-join.
- Practice each pattern in both SQL and pandas: interviewers increasingly accept either, and the translation reveals what each step does.

## Problems

Every query and its pandas equivalent run in [code/sql_and_data_manipulation_interview_prep.py](code/sql_and_data_manipulation_interview_prep.py) on DuckDB, and the two answers are asserted equal.
The main tables are synthetic: `users` (300 users who signed up in January 2026, with a country), `products` (30 products in three categories) and `orders` (1,447 orders through February 2026; 10 users never ordered).
Small problem-specific tables are defined inline.
DuckDB syntax is close to PostgreSQL; portability notes are given where dialects differ.

### Problem 1: top N per group

Return the two highest-revenue products in each category.

> [!success]- Solution
> Aggregate to the product grain, rank within category, filter on the rank.
> ```sql
> WITH revenue AS (
>     SELECT p.category, o.product_id, SUM(o.amount) AS revenue
>     FROM orders o JOIN products p USING (product_id)
>     GROUP BY p.category, o.product_id
> )
> SELECT category, product_id, revenue
> FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY category ORDER BY revenue DESC) AS rn
>       FROM revenue)
> WHERE rn <= 2;
> ```
> ```python
> rev = (orders.merge(products, on="product_id")
>        .groupby(["category", "product_id"], as_index=False)["amount"].sum())
> rev.sort_values("amount", ascending=False).groupby("category").head(2)
> ```
> Top products: books 7 (7,674.48), games 11 (8,219.40), home 26 (5,732.09).
> Say how you treat ties: `ROW_NUMBER` breaks them arbitrarily, `RANK` and `DENSE_RANK` keep them.

### Problem 2: the second-highest salary

Salaries are 120, 150, 150, 110, 130, 90.
Return the second-highest distinct salary.

> [!success]- Solution
> ```sql
> SELECT DISTINCT salary
> FROM (SELECT salary, DENSE_RANK() OVER (ORDER BY salary DESC) AS r FROM emp)
> WHERE r = 2;
> ```
> ```python
> emp["salary"].drop_duplicates().nlargest(2).iloc[-1]
> ```
> The answer is 130.
> Taking the second row after sorting gives 150, because of the tie; `DENSE_RANK` is the tool for "N-th distinct value".
> Also ask what to return when there is no second value (NULL).

### Problem 3: running total

Daily revenue and its cumulative total.

> [!success]- Solution
> ```sql
> SELECT order_date, daily, SUM(daily) OVER (ORDER BY order_date) AS running
> FROM (SELECT order_date, SUM(amount) AS daily FROM orders GROUP BY order_date);
> ```
> ```python
> daily = orders.groupby("order_date", as_index=False)["amount"].sum()
> daily["running"] = daily["amount"].cumsum()
> ```
> The data have orders on 58 of the 59 days in January and February, and the final running total equals total revenue, 118,677.10.
> The default window frame with `ORDER BY` is `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`, which groups ties on the ordering key; aggregate to one row per date first.

### Problem 4: a 7-day rolling average with missing days

Daily buyers in Germany and their trailing 7-day average.

> [!success]- Solution
> Days with no orders have no rows, so a window over "the last 7 rows" can span far more than 7 days.
> Build a date spine and left-join onto it:
> ```sql
> WITH spine AS (
>     SELECT CAST(range AS DATE) AS day
>     FROM range(DATE '2026-01-01', DATE '2026-03-01', INTERVAL 1 DAY)
> ), daily AS (
>     SELECT order_date AS day, COUNT(DISTINCT user_id) AS buyers
>     FROM orders JOIN users USING (user_id) WHERE country = 'DE' GROUP BY 1
> )
> SELECT spine.day, COALESCE(buyers, 0) AS buyers,
>        AVG(COALESCE(buyers, 0)) OVER (ORDER BY spine.day
>            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS buyers_7d
> FROM spine LEFT JOIN daily USING (day);
> ```
> ```python
> idx = pd.date_range("2026-01-01", "2026-02-28", freq="D")
> buyers = daily.reindex(idx, fill_value=0)
> buyers.rolling(7, min_periods=1).mean()
> ```
> German buyers are missing on 4 of 59 days.
> On 11 January, the first day the rows-only window holds a full 7 rows, the spine gives 0.714 buyers a day and the rows-only window gives 1.143, 1.6 times as much.
> Those 7 rows reach back 11 calendar days to 1 January and average only the days that had orders.
> A time window on the sparse series is no substitute: `daily.rolling("7D").mean()` also averages only the days with rows and gives 1.0 on 11 January.
> `daily.rolling("7D").sum() / 7` matches the spine on every order day from 7 January, but it returns only the 55 days that have rows.
> PostgreSQL uses `generate_series` for the spine; BigQuery uses `GENERATE_DATE_ARRAY`.

### Problem 5: month-over-month growth

> [!success]- Solution
> ```sql
> SELECT month, revenue, revenue / LAG(revenue) OVER (ORDER BY month) - 1 AS mom
> FROM (SELECT DATE_TRUNC('month', order_date) AS month, SUM(amount) AS revenue
>       FROM orders GROUP BY 1);
> ```
> ```python
> m = orders.groupby(orders["order_date"].dt.to_period("M"))["amount"].sum()
> m.pct_change()
> ```
> Revenue was 41,797 in January and 76,880 in February, $+83.9$ percent.
> Two traps: integer division in some dialects (cast to a decimal), and months with no rows (use a month spine, as in Problem 4).

### Problem 6: week-2 retention by signup cohort

For each weekly signup cohort, the share of users who ordered 7 to 13 days after signing up.

> [!success]- Solution
> Start from users (so non-buyers count), left-join orders, flag per user, then average per cohort.
> ```sql
> WITH flags AS (
>     SELECT u.user_id, u.signup_date,
>            MAX(CASE WHEN o.order_date BETWEEN u.signup_date + INTERVAL 7 DAY
>                                           AND u.signup_date + INTERVAL 13 DAY
>                     THEN 1 ELSE 0 END) AS week2
>     FROM users u LEFT JOIN orders o USING (user_id)
>     GROUP BY u.user_id, u.signup_date
> )
> SELECT DATE_TRUNC('week', signup_date) AS cohort, COUNT(*) AS users, AVG(week2) AS week2_rate
> FROM flags GROUP BY 1;
> ```
> ```python
> m = users.merge(orders, on="user_id", how="left")
> m["week2"] = (m["order_date"] - m["signup_date"]).dt.days.between(7, 13).astype(int)
> per_user = m.groupby(["user_id", "signup_date"], as_index=False)["week2"].max()
> per_user.groupby(per_user["signup_date"].dt.to_period("W-SUN"))["week2"].mean()
> ```
> There are 5 weekly cohorts and the overall week-2 purchase rate is 0.540.
> The classic bug is an inner join, which drops users who never ordered and inflates retention.
> Cohort analysis in depth: [Funnels, Cohorts and Retention Analysis](../16-Product-Analytics/02-Funnels-Cohorts-and-Retention-Analysis.md).

### Problem 7: longest streak of consecutive days

User 1 logged in on 1, 2, 3, 5, 6, 7 and 8 March; user 2 on 3, 4, 4, 5 and 9 March.
Find each user's longest streak.

> [!success]- Solution
> Gaps and islands: within a run of consecutive days, `day - row_number` is constant, so it labels the island.
> ```sql
> WITH d AS (SELECT DISTINCT user_id, day FROM logins),
> g AS (SELECT user_id, day,
>              CAST(day AS DATE) - CAST(ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY day)
>                                       AS INTEGER) AS grp
>       FROM d)
> SELECT user_id, MAX(n) AS longest_streak
> FROM (SELECT user_id, grp, COUNT(*) AS n FROM g GROUP BY user_id, grp)
> GROUP BY user_id;
> ```
> ```python
> x = logins.drop_duplicates().sort_values(["user_id", "day"])
> x["grp"] = x["day"] - pd.to_timedelta(x.groupby("user_id").cumcount(), unit="D")
> x.groupby(["user_id", "grp"]).size().groupby("user_id").max()
> ```
> User 1: 4 (5 to 8 March); user 2: 3 (3 to 5 March).
> Deduplicating first matters: without it, user 2's repeated 4 March shifts the row number and splits 3 to 5 March into two islands of 2, so the answer drops to 2.

### Problem 8: an ordered funnel

Events (view, cart, purchase) with timestamps for 5 users.
How many users viewed, then added to cart after viewing, then purchased after adding to cart?

> [!success]- Solution
> Chain each step's first time after the previous step's first time.
> ```sql
> WITH v AS (SELECT user_id, MIN(ts) AS t FROM ev WHERE event = 'view' GROUP BY 1),
> c AS (SELECT ev.user_id, MIN(ts) AS t FROM ev JOIN v USING (user_id)
>       WHERE event = 'cart' AND ts > v.t GROUP BY 1),
> p AS (SELECT ev.user_id, MIN(ts) AS t FROM ev JOIN c USING (user_id)
>       WHERE event = 'purchase' AND ts > c.t GROUP BY 1)
> SELECT (SELECT COUNT(*) FROM v), (SELECT COUNT(*) FROM c), (SELECT COUNT(*) FROM p);
> ```
> ```python
> def first_time(event, after=None):
>     rows = ev[ev["event"] == event]
>     if after is not None:
>         rows = rows.merge(after, on="user_id", suffixes=("", "_prev")).query("ts > ts_prev")
>     return rows.groupby("user_id", as_index=False)["ts"].min()
> v = first_time("view"); c = first_time("cart", v); p = first_time("purchase", c)
> ```
> The ordered funnel is 5, 3, 1.
> Counting distinct users per event without order gives 5 viewers, 4 carters and 3 purchasers, which overstates conversion because two users carted or bought before the step that should precede it.

### Problem 9: keep the latest record per key

An address table has several rows per user; keep the most recent.

> [!success]- Solution
> ```sql
> SELECT user_id, city FROM addr
> QUALIFY ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY updated_at DESC) = 1;
> ```
> ```python
> addr.sort_values("updated_at").drop_duplicates("user_id", keep="last")
> ```
> Result: user 1 Delhi, user 2 Austin, user 3 Paris.
> `QUALIFY` exists in DuckDB, Snowflake and BigQuery; in PostgreSQL wrap the window in a subquery and filter `rn = 1`.
> Add a tie-breaker column to the `ORDER BY` so the result is deterministic.

### Problem 10: median by group

Median and mean order value by country.

> [!success]- Solution
> ```sql
> SELECT u.country, MEDIAN(o.amount) AS median_amount, AVG(o.amount) AS mean_amount
> FROM orders o JOIN users u USING (user_id) GROUP BY 1;
> ```
> ```python
> orders.merge(users, on="user_id").groupby("country")["amount"].agg(["median", "mean"])
> ```
> Medians: BR 65.32, DE 58.37, IN 63.84, US 68.31; every mean is higher (for example US 87.25), because order values are right-skewed.
> PostgreSQL spells the median `PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY amount)`.

### Problem 11: products bought together

Count, for each pair of items, the number of orders containing both.

> [!success]- Solution
> A self-join on the order, keeping each unordered pair once with `a.item < b.item`:
> ```sql
> SELECT a.item AS item_a, b.item AS item_b, COUNT(*) AS orders
> FROM baskets a JOIN baskets b ON a.order_id = b.order_id AND a.item < b.item
> GROUP BY 1, 2 ORDER BY orders DESC;
> ```
> ```python
> m = baskets.merge(baskets, on="order_id", suffixes=("_a", "_b"))
> m[m["item_a"] < m["item_b"]].groupby(["item_a", "item_b"]).size()
> ```
> Bread and butter appear together in 3 orders, bread and jam in 3, butter and jam in 2.
> The self-join is quadratic in basket size; on real data, cap basket size or sample.
> The lift and confidence follow-ups are in [Association Rules and Market Basket Analysis](../10-Unsupervised-Learning/10-Association-Rules-and-Market-Basket-Analysis.md).

### Problem 12: users with no orders

> [!success]- Solution
> An anti-join:
> ```sql
> SELECT u.user_id FROM users u LEFT JOIN orders o USING (user_id) WHERE o.user_id IS NULL;
> ```
> ```python
> users.loc[~users["user_id"].isin(orders["user_id"]), "user_id"]
> ```
> 10 users (291 to 300).
> `NOT EXISTS` is equivalent and safe with NULLs; `NOT IN` is not (Problem 16).

### Problem 13: pivot revenue by month and category

> [!success]- Solution
> ```sql
> SELECT DATE_TRUNC('month', order_date) AS month,
>        SUM(amount) FILTER (WHERE category = 'books') AS books,
>        SUM(amount) FILTER (WHERE category = 'games') AS games,
>        SUM(amount) FILTER (WHERE category = 'home')  AS home
> FROM orders JOIN products USING (product_id) GROUP BY 1;
> ```
> ```python
> m.pivot_table(index="month", columns="category", values="amount", aggfunc="sum")
> ```
> The result has 2 rows (January, February) and 4 columns.
> Where `FILTER` is not supported, use `SUM(CASE WHEN category = 'books' THEN amount END)`; dynamic column lists need the dialect's `PIVOT` or code generation.
> Reshaping in depth: [pandas Reshaping](../03-Python-Data-Stack/05-pandas-Reshaping-Pivot-Melt-and-Tidy-Data.md).

### Problem 14: sessionize clickstreams

Start a new session after 30 minutes of inactivity.

> [!success]- Solution
> Flag rows whose gap from the previous click exceeds 30 minutes (or that have no previous click), then take a running sum of the flags.
> ```sql
> SELECT user_id, ts, SUM(new_session) OVER (PARTITION BY user_id ORDER BY ts) AS session
> FROM (SELECT *, CASE WHEN ts - LAG(ts) OVER (PARTITION BY user_id ORDER BY ts)
>                          <= INTERVAL 30 MINUTE THEN 0 ELSE 1 END AS new_session
>       FROM clicks);
> ```
> ```python
> gap = clicks.sort_values(["user_id", "ts"]).groupby("user_id")["ts"].diff()
> new = ~(gap <= pd.Timedelta(minutes=30))        # NaT (first click) counts as new
> clicks["session"] = new.astype(int).groupby(clicks["user_id"]).cumsum()
> ```
> Both users have 2 sessions: user 1 breaks between 09:10 and 09:55, user 2 between 09:00 and 12:00.
> The `<=` against a NULL gap evaluates to NULL, which the `ELSE` branch turns into a new session, exactly what the first click needs.

### Problem 15: the fan-out join

Revenue of orders that have shipped, where an order can have several shipment rows.

> [!success]- Solution
> Joining orders to shipments and summing the order amount counts an order once per shipment row.
> For orders 1 and 2, with order 1 shipped in two parcels, the joined sum is 311.90; the correct revenue is 179.58.
> Fix by filtering instead of joining (`WHERE order_id IN (SELECT DISTINCT order_id FROM shipments)` or `EXISTS`), or by aggregating the many side to the order grain before joining.
> In pandas, `merge(..., validate="one_to_one")` raises when the right side has duplicate keys, which is the cheapest guard.
> Join semantics in depth: [pandas Joins, Merges and Concatenation](../03-Python-Data-Stack/06-pandas-Joins-Merges-and-Concatenation.md).

### Problem 16: NULL traps

A table has scores (10, NULL, 30, NULL); a banned list has ids (2, NULL).
What do `COUNT(*)`, `COUNT(score)`, `AVG(score)` and `id NOT IN (banned)` return?

> [!success]- Solution
> `COUNT(*)` counts rows: 4.
> `COUNT(score)` counts non-NULL values: 2.
> `AVG(score)` ignores NULLs: 20; `AVG(COALESCE(score, 0))` gives 10, which is right only if a missing score means zero.
> `id NOT IN (2, NULL)` returns **0 rows**: for any id other than 2 the comparison with NULL is unknown, so the predicate is never true.
> `NOT EXISTS` returns the expected 3 rows.
> pandas follows the same convention for aggregates (`mean` and `count` skip NaN), but `isin` treats missing values as ordinary values, so the trap is SQL-specific.

### Problem 17: share of total within a group

Each category's share of revenue within each country.

> [!success]- Solution
> A window over an aggregate:
> ```sql
> SELECT u.country, p.category, SUM(o.amount) AS revenue,
>        SUM(o.amount) / SUM(SUM(o.amount)) OVER (PARTITION BY u.country) AS share
> FROM orders o JOIN users u USING (user_id) JOIN products p USING (product_id)
> GROUP BY 1, 2;
> ```
> ```python
> g = m.groupby(["country", "category"], as_index=False)["amount"].sum()
> g["share"] = g["amount"] / g.groupby("country")["amount"].transform("sum")
> ```
> 12 rows (4 countries by 3 categories), with shares summing to 1 in each country.
> `transform` is the pandas idiom for "aggregate, then broadcast back to the rows".

## Flashcards

#flashcards/ds/int

Which window function returns the N-th distinct value correctly with ties?
?
`DENSE_RANK`; `ROW_NUMBER` breaks ties arbitrarily and `RANK` leaves gaps.

Why do rolling averages need a date spine?
?
Days with no events have no rows, so a window of N rows can cover more than N days; left-join onto a complete calendar and fill zeros.

What is the gaps-and-islands trick for consecutive days?
?
Within a run of consecutive dates, `date - ROW_NUMBER()` is constant, so it labels each streak; group by it and count.

What is a fan-out join?
?
Joining to a table with several rows per key duplicates the left rows, so sums over the left table's columns are inflated; aggregate the many side first or filter with `EXISTS`.

Why can `NOT IN` return no rows?
?
If the subquery contains a NULL, `x NOT IN (..., NULL)` is never true; use `NOT EXISTS` or a left anti-join.

What is the pandas equivalent of a window aggregate partitioned by a group?
?
`groupby(...).transform(...)`, which returns one value per original row.

How do you keep the latest row per key?
?
`ROW_NUMBER() OVER (PARTITION BY key ORDER BY updated_at DESC) = 1`, or in pandas sort by time and `drop_duplicates(key, keep="last")`.

Why must retention queries start from the users table?
?
An inner join to activity drops users who never came back, inflating retention; start from all users and left-join.

How do you sessionize events with a 30-minute timeout?
?
Flag a new session when the gap from the previous event exceeds 30 minutes or there is none, then take a running sum of the flags per user.

## Connections

- Before this: [SQL for Data Scientists](../04-Data-Acquisition-and-Wrangling/03-SQL-for-Data-Scientists.md), [pandas GroupBy and Window Operations](../03-Python-Data-Stack/04-pandas-GroupBy-Aggregation-and-Window-Operations.md) and [pandas Joins and Merges](../03-Python-Data-Stack/06-pandas-Joins-Merges-and-Concatenation.md).
- Related: [Polars, DuckDB and Arrow](../03-Python-Data-Stack/08-Polars-DuckDB-and-Arrow.md) and [Dates, Times and Time Zones](../04-Data-Acquisition-and-Wrangling/07-Dates-Times-and-Time-Zones.md).
- Next: [Take-Home Assignments and Presentations](06-Take-Home-Assignments-and-Presentations.md).
- SQL depth (query planning, indexing, schema design) lives in [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer); algorithm-style coding rounds live in The-Distinguished-Engineer's [Data Structures and Algorithms](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/03-Data-Structures-Algorithms/README.md); quant-style coding rounds in The-Quant-Prep's [Coding Interviews for Quants](https://github.com/shreejitverma/The-Quant-Prep/blob/main/13-Interview-Playbook/07-Coding-Interviews-for-Quants.md).
- Labs: [SQL for Interview Prep](../90-Archive/18-Career/Data-Scientist-Career-Path/14.%20SQL%20for%20Interview%20Prep) (aggregates, multiple tables, window functions, interview drills), [Joining Data with pandas](../90-Archive/03-Python/Joining-Data-with-pandas) and [Introduction to Databases in Python](../90-Archive/04-Data-Wrangling/Introduction-to-Databases-in-Python).

## Further reading

- Molinaro and de Graaf, *SQL Cookbook*, 2nd edition (O'Reilly, 2020): recipes for nearly every pattern above.
- Markus Winand, *SQL Performance Explained* (2012), and his site use-the-index-luke.com, for the "why is it slow" follow-up.
- Wes McKinney, *Python for Data Analysis*, 3rd edition (O'Reilly, 2022): the pandas side.
- [DuckDB window functions documentation](https://duckdb.org/docs/stable/sql/functions/window_functions).
- [pandas group by user guide](https://pandas.pydata.org/docs/user_guide/groupby.html).
