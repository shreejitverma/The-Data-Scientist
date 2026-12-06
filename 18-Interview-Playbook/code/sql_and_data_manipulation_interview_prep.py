"""Numbers quoted in 05-SQL-and-Data-Manipulation-Interview-Prep.md.

Run from this folder: python sql_and_data_manipulation_interview_prep.py

Every problem is solved twice, in DuckDB SQL and in pandas, and the two answers are asserted equal.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

CON = duckdb.connect()


def sql(query: str) -> pd.DataFrame:
    return CON.sql(query).df()


def same(a: pd.DataFrame, b: pd.DataFrame) -> None:
    """Compare two result tables ignoring row order, index and integer width."""
    a = a.reset_index(drop=True)
    b = b.reset_index(drop=True)
    assert list(a.columns) == list(b.columns), (list(a.columns), list(b.columns))
    a = a.sort_values(list(a.columns)).reset_index(drop=True)
    b = b.sort_values(list(b.columns)).reset_index(drop=True)
    for col in a.columns:
        x, y = a[col].to_numpy(), b[col].to_numpy()
        if np.issubdtype(np.asarray(x).dtype, np.number):
            assert np.allclose(x.astype(float), y.astype(float), equal_nan=True), col
        else:
            assert [str(v) for v in x] == [str(v) for v in y], col


def build_data() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(0)
    n_users = 300
    users = pd.DataFrame(
        {
            "user_id": np.arange(1, n_users + 1),
            "signup_date": pd.Timestamp("2026-01-01")
            + pd.to_timedelta(rng.integers(0, 31, n_users), unit="D"),
            "country": rng.choice(["US", "IN", "DE", "BR"], n_users, p=[0.4, 0.3, 0.15, 0.15]),
        }
    )
    products = pd.DataFrame(
        {
            "product_id": np.arange(1, 31),
            "category": np.repeat(["books", "games", "home"], 10),
            "price": np.round(rng.uniform(5, 80, 30), 2),
        }
    )
    n_orders = 1500
    buyer = rng.choice(users["user_id"], n_orders, p=None)
    signup = pd.DatetimeIndex(users.set_index("user_id").loc[buyer, "signup_date"])
    room = (pd.Timestamp("2026-02-28") - signup).days.to_numpy()
    delay = np.floor(rng.random(n_orders) * (room + 1)).astype(int)  # uniform up to Feb 28
    orders = pd.DataFrame(
        {
            "order_id": np.arange(1, n_orders + 1),
            "user_id": buyer,
            "order_date": signup + pd.to_timedelta(delay, unit="D"),
            "product_id": rng.integers(1, 31, n_orders),
            "quantity": rng.integers(1, 4, n_orders),
        }
    )
    orders = orders.merge(products[["product_id", "price"]], on="product_id")
    orders["amount"] = (orders["quantity"] * orders["price"]).round(2)
    orders = orders.drop(columns="price").sort_values("order_id").reset_index(drop=True)
    # Ten users never order, for the anti-join problem.
    orders = orders[orders["user_id"] <= 290].reset_index(drop=True)
    return {"users": users, "products": products, "orders": orders}


def register(data: dict[str, pd.DataFrame]) -> None:
    for name, df in data.items():
        CON.register(name, df)


def q01_top_n_per_group(d) -> None:
    q = """
    WITH revenue AS (
        SELECT p.category, o.product_id, SUM(o.amount) AS revenue
        FROM orders o JOIN products p USING (product_id)
        GROUP BY p.category, o.product_id
    )
    SELECT category, product_id, revenue
    FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY category ORDER BY revenue DESC) AS rn
          FROM revenue)
    WHERE rn <= 2
    ORDER BY category, revenue DESC
    """
    s = sql(q)
    rev = (
        d["orders"]
        .merge(d["products"], on="product_id")
        .groupby(["category", "product_id"], as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "revenue"})
    )
    p = rev.sort_values("revenue", ascending=False).groupby("category").head(2)
    same(s, p)
    top = s.groupby("category").first()
    print(
        "q01 top product per category: "
        + ", ".join(f"{c}={int(r.product_id)} ({r.revenue:.2f})" for c, r in top.iterrows())
    )
    assert top.index.tolist() == ["books", "games", "home"]
    assert top.product_id.astype(int).tolist() == [7, 11, 26]
    assert top.revenue.round(2).tolist() == [7674.48, 8219.40, 5732.09]


def q02_nth_highest_with_ties() -> None:
    emp = pd.DataFrame(
        {"name": ["Ana", "Bo", "Cy", "Di", "Ed", "Flo"], "salary": [120, 150, 150, 110, 130, 90]}
    )
    CON.register("emp", emp)
    s = sql(
        "SELECT DISTINCT salary FROM (SELECT salary, DENSE_RANK() OVER (ORDER BY salary DESC) AS r "
        "FROM emp) WHERE r = 2"
    )
    p = pd.DataFrame({"salary": [emp["salary"].drop_duplicates().nlargest(2).iloc[-1]]})
    same(s, p)
    wrong = emp["salary"].sort_values(ascending=False).iloc[1]
    print(f"q02 second-highest distinct salary={int(s.salary[0])}; naive second row={wrong}")
    assert int(s.salary[0]) == 130 and wrong == 150


def q03_running_total(d) -> None:
    s = sql(
        """
        SELECT order_date, daily, SUM(daily) OVER (ORDER BY order_date) AS running
        FROM (SELECT order_date, SUM(amount) AS daily FROM orders GROUP BY order_date)
        ORDER BY order_date
        """
    )
    p = (
        d["orders"]
        .groupby("order_date", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "daily"})
    )
    p["running"] = p["daily"].cumsum()
    same(s, p)
    print(
        f"q03 days={len(s)} final running total={s.running.iloc[-1]:.2f} "
        f"total={d['orders'].amount.sum():.2f}"
    )
    assert np.isclose(s.running.iloc[-1], d["orders"]["amount"].sum())
    assert len(s) == 58 and round(s.running.iloc[-1], 2) == 118677.10


def q04_rolling_with_date_spine(d) -> None:
    s = sql(
        """
        WITH spine AS (
            SELECT CAST(range AS DATE) AS day
            FROM range(DATE '2026-01-01', DATE '2026-03-01', INTERVAL 1 DAY)
        ), daily AS (
            SELECT order_date AS day, COUNT(DISTINCT user_id) AS buyers
            FROM orders JOIN users USING (user_id) WHERE country = 'DE' GROUP BY 1
        )
        SELECT spine.day, COALESCE(buyers, 0) AS buyers,
               AVG(COALESCE(buyers, 0)) OVER (ORDER BY spine.day
                   ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS buyers_7d
        FROM spine LEFT JOIN daily USING (day)
        ORDER BY spine.day
        """
    )
    de = d["orders"].merge(d["users"], on="user_id").query("country == 'DE'")
    daily = de.groupby("order_date")["user_id"].nunique()
    idx = pd.date_range("2026-01-01", "2026-02-28", freq="D")
    p = daily.reindex(idx, fill_value=0).rename("buyers").to_frame()
    p["buyers_7d"] = p["buyers"].rolling(7, min_periods=1).mean()
    p = p.rename_axis("day").reset_index()
    s["day"] = pd.to_datetime(s["day"])
    same(s, p)
    no_spine = daily.rolling(7, min_periods=1).mean()  # 7 rows, not 7 days
    with_spine = p.set_index("day")["buyers_7d"].reindex(no_spine.index)
    gap = (no_spine - with_spine).abs()
    full = gap.iloc[6:]  # both windows hold 7 entries from the 7th order day on
    day = pd.Timestamp("2026-01-11")
    span = (day - no_spine.index[no_spine.index.get_loc(day) - 6]).days + 1
    zero_days = int((p["buyers"] == 0).sum())
    print(f"q04 DE buyers: days in Jan-Feb={len(p)} days with zero buyers={zero_days}")
    print(
        f"q04 first full rows-only window {day:%Y-%m-%d}: spine={with_spine[day]:.3f} "
        f"rows-only={no_spine[day]:.3f} ratio={no_spine[day] / with_spine[day]:.2f} "
        f"rows span {span} days"
    )
    assert zero_days == 4 and full.index[0] == day and np.isclose(gap[day], full.max())
    assert round(with_spine[day], 3) == 0.714 and round(no_spine[day], 3) == 1.143
    assert round(no_spine[day] / with_spine[day], 2) == 1.6 and span == 11
    time_sum = daily.rolling("7D").sum() / 7
    time_mean = daily.rolling("7D").mean()
    from_day7 = time_sum.index >= idx[6]
    assert np.allclose(time_sum[from_day7], with_spine[from_day7])
    assert len(time_sum) == len(daily) == len(p) - zero_days
    print(
        f"q04 7D time window on {day:%Y-%m-%d}: sum/7={time_sum[day]:.3f} "
        f"mean={time_mean[day]:.3f}; sum/7 matches the spine on every order day from "
        f"{idx[6]:%Y-%m-%d} and returns {len(time_sum)} of {len(p)} days"
    )
    assert round(time_sum[day], 3) == 0.714 and time_mean[day] == 1.0
    return zero_days


def q05_month_over_month(d) -> None:
    s = sql(
        """
        SELECT month, revenue,
               revenue / LAG(revenue) OVER (ORDER BY month) - 1 AS mom
        FROM (SELECT DATE_TRUNC('month', order_date) AS month, SUM(amount) AS revenue
              FROM orders GROUP BY 1)
        ORDER BY month
        """
    )
    p = (
        d["orders"]
        .assign(month=d["orders"]["order_date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "revenue"})
    )
    p["mom"] = p["revenue"] / p["revenue"].shift() - 1
    s["month"] = pd.to_datetime(s["month"])
    same(s, p)
    print(
        "q05 "
        + ", ".join(
            f"{m:%Y-%m}: {r:.0f} ({g:+.1%})" if pd.notna(g) else f"{m:%Y-%m}: {r:.0f}"
            for m, r, g in s.itertuples(index=False)
        )
    )
    assert np.allclose(s.revenue.round(0), [41797, 76880]) and round(s.mom.iloc[1], 3) == 0.839


def q06_cohort_retention(d) -> None:
    s = sql(
        """
        WITH firsts AS (
            SELECT u.user_id, u.signup_date,
                   MAX(CASE WHEN o.order_date BETWEEN u.signup_date + INTERVAL 7 DAY
                                                  AND u.signup_date + INTERVAL 13 DAY
                            THEN 1 ELSE 0 END) AS week2
            FROM users u LEFT JOIN orders o USING (user_id)
            GROUP BY u.user_id, u.signup_date
        )
        SELECT DATE_TRUNC('week', signup_date) AS cohort, COUNT(*) AS users,
               AVG(week2) AS week2_rate
        FROM firsts GROUP BY 1 ORDER BY 1
        """
    )
    m = d["users"].merge(d["orders"], on="user_id", how="left")
    age = (m["order_date"] - m["signup_date"]).dt.days
    m["week2"] = age.between(7, 13).astype(int)
    per_user = m.groupby(["user_id", "signup_date"], as_index=False)["week2"].max()
    per_user["cohort"] = per_user["signup_date"].dt.to_period("W-SUN").dt.start_time
    p = per_user.groupby("cohort", as_index=False).agg(
        users=("user_id", "size"), week2_rate=("week2", "mean")
    )
    s["cohort"] = pd.to_datetime(s["cohort"])
    same(s, p)
    overall = per_user["week2"].mean()
    print(f"q06 cohorts={len(s)} overall week-2 purchase rate={overall:.3f}")
    assert len(s) == 5 and round(overall, 3) == 0.540


def q07_longest_streak() -> None:
    logins = pd.DataFrame(
        {
            "user_id": [1] * 7 + [2] * 5,
            "day": pd.to_datetime(
                ["2026-03-01", "2026-03-02", "2026-03-03", "2026-03-05", "2026-03-06",
                 "2026-03-07", "2026-03-08", "2026-03-03", "2026-03-04", "2026-03-04",
                 "2026-03-05", "2026-03-09"]
            ),
        }
    )  # fmt: skip
    CON.register("logins", logins)
    s = sql(
        """
        WITH d AS (SELECT DISTINCT user_id, day FROM logins),
        g AS (SELECT user_id, day,
                     CAST(day AS DATE)
                         - CAST(ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY day) AS INTEGER)
                         AS grp
              FROM d)
        SELECT user_id, MAX(n) AS longest_streak
        FROM (SELECT user_id, grp, COUNT(*) AS n FROM g GROUP BY user_id, grp)
        GROUP BY user_id ORDER BY user_id
        """
    )
    x = logins.drop_duplicates().sort_values(["user_id", "day"])
    x["grp"] = x["day"] - pd.to_timedelta(x.groupby("user_id").cumcount(), unit="D")
    p = (
        x.groupby(["user_id", "grp"]).size().groupby("user_id").max()
        .rename("longest_streak").reset_index()
    )  # fmt: skip
    same(s, p)
    print(f"q07 longest streaks: {dict(zip(s.user_id, s.longest_streak, strict=True))}")
    assert s.longest_streak.tolist() == [4, 3]
    s_dup = sql(
        """
        WITH g AS (SELECT user_id, day,
                          CAST(day AS DATE)
                              - CAST(ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY day)
                                     AS INTEGER) AS grp
                   FROM logins)
        SELECT user_id, MAX(n) AS longest_streak
        FROM (SELECT user_id, grp, COUNT(*) AS n FROM g GROUP BY user_id, grp)
        GROUP BY user_id ORDER BY user_id
        """
    )
    y = logins.sort_values(["user_id", "day"]).copy()
    y["grp"] = y["day"] - pd.to_timedelta(y.groupby("user_id").cumcount(), unit="D")
    p_dup = (
        y.groupby(["user_id", "grp"]).size().groupby("user_id").max()
        .rename("longest_streak").reset_index()
    )  # fmt: skip
    same(s_dup, p_dup)
    print(
        f"q07 without deduplication: {dict(zip(s_dup.user_id, s_dup.longest_streak, strict=True))}"
    )
    assert s_dup.longest_streak.tolist() == [4, 2]


def q08_ordered_funnel() -> None:
    ev = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 3, 3, 3, 4, 5, 5, 5],
            "event": ["view", "cart", "purchase", "view", "cart", "cart", "view", "purchase",
                      "view", "view", "purchase", "cart"],
            "ts": pd.to_datetime("2026-04-01")
            + pd.to_timedelta([1, 2, 3, 1, 5, 1, 2, 3, 1, 1, 2, 3], unit="h"),
        }
    )  # fmt: skip
    CON.register("ev", ev)
    s = sql(
        """
        WITH v AS (SELECT user_id, MIN(ts) AS t FROM ev WHERE event = 'view' GROUP BY 1),
        c AS (SELECT ev.user_id, MIN(ts) AS t FROM ev JOIN v USING (user_id)
              WHERE event = 'cart' AND ts > v.t GROUP BY 1),
        p AS (SELECT ev.user_id, MIN(ts) AS t FROM ev JOIN c USING (user_id)
              WHERE event = 'purchase' AND ts > c.t GROUP BY 1)
        SELECT (SELECT COUNT(*) FROM v) AS viewed, (SELECT COUNT(*) FROM c) AS carted,
               (SELECT COUNT(*) FROM p) AS purchased
        """
    )

    def first_time(event: str, after: pd.DataFrame | None = None) -> pd.DataFrame:
        """Each user's first `event`, only if it happens after their time in `after`."""
        rows = ev[ev["event"] == event]
        if after is not None:
            rows = rows.merge(after, on="user_id", suffixes=("", "_prev")).query("ts > ts_prev")
        return rows.groupby("user_id", as_index=False)["ts"].min()

    v = first_time("view")
    c = first_time("cart", v)
    pch = first_time("purchase", c)
    p = pd.DataFrame({"viewed": [len(v)], "carted": [len(c)], "purchased": [len(pch)]})
    same(s, p)
    any_order = ev.groupby("event")["user_id"].nunique()
    print(f"q08 ordered funnel {s.iloc[0].tolist()}; unordered counts {any_order.to_dict()}")
    assert s.iloc[0].tolist() == [5, 3, 1]
    assert any_order[["view", "cart", "purchase"]].tolist() == [5, 4, 3]
    out_of_order = set(ev.loc[ev["event"] == "cart", "user_id"]) - set(c["user_id"])
    out_of_order |= set(ev.loc[ev["event"] == "purchase", "user_id"]) - set(pch["user_id"])
    print(f"q08 users dropped for out-of-order steps: {sorted(out_of_order)}")
    assert len(out_of_order) == 2


def q09_latest_record() -> None:
    addr = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 3, 3, 3],
            "city": ["Pune", "Delhi", "Austin", "Lyon", "Paris", "Nice"],
            "updated_at": pd.to_datetime(
                ["2026-01-01", "2026-02-01", "2026-01-15", "2026-01-01", "2026-03-01", "2026-02-01"]
            ),
        }
    )
    CON.register("addr", addr)
    s = sql(
        "SELECT user_id, city FROM addr "
        "QUALIFY ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY updated_at DESC) = 1 "
        "ORDER BY user_id"
    )
    p = (
        addr.sort_values("updated_at")
        .drop_duplicates("user_id", keep="last")
        .sort_values("user_id")[["user_id", "city"]]
    )
    same(s, p)
    print(f"q09 latest city: {dict(zip(s.user_id, s.city, strict=True))}")
    assert s.city.tolist() == ["Delhi", "Austin", "Paris"]


def q10_median_per_group(d) -> None:
    s = sql(
        """
        SELECT u.country, MEDIAN(o.amount) AS median_amount, AVG(o.amount) AS mean_amount
        FROM orders o JOIN users u USING (user_id) GROUP BY 1 ORDER BY 1
        """
    )
    p = (
        d["orders"].merge(d["users"], on="user_id")
        .groupby("country", as_index=False)
        .agg(median_amount=("amount", "median"), mean_amount=("amount", "mean"))
    )  # fmt: skip
    same(s, p)
    print(
        "q10 "
        + ", ".join(f"{c}: median {m:.2f} mean {a:.2f}" for c, m, a in s.itertuples(index=False))
    )
    assert s.country.tolist() == ["BR", "DE", "IN", "US"]
    assert np.allclose(s.median_amount.round(2), [65.32, 58.37, 63.84, 68.31])
    assert (s.mean_amount > s.median_amount).all(), "right-skewed order values"
    assert round(s.mean_amount.iloc[3], 2) == 87.25


def q11_pairs_bought_together() -> None:
    baskets = pd.DataFrame(
        {
            "order_id": [1, 1, 1, 2, 2, 3, 3, 4, 4, 4],
            "item": [
                "bread",
                "butter",
                "jam",
                "bread",
                "butter",
                "bread",
                "jam",
                "butter",
                "jam",
                "bread",
            ],
        }
    )
    CON.register("baskets", baskets)
    s = sql(
        """
        SELECT a.item AS item_a, b.item AS item_b, COUNT(*) AS orders
        FROM baskets a JOIN baskets b ON a.order_id = b.order_id AND a.item < b.item
        GROUP BY 1, 2 ORDER BY orders DESC, item_a, item_b
        """
    )
    m = baskets.merge(baskets, on="order_id", suffixes=("_a", "_b"))
    m = m[m["item_a"] < m["item_b"]]
    p = m.groupby(["item_a", "item_b"], as_index=False).size().rename(columns={"size": "orders"})
    same(s, p)
    print(f"q11 pairs: {[(a, b, n) for a, b, n in s.itertuples(index=False)]}")
    assert [tuple(r) for r in s.itertuples(index=False)] == [
        ("bread", "butter", 3),
        ("bread", "jam", 3),
        ("butter", "jam", 2),
    ]


def q12_anti_join(d) -> None:
    s = sql(
        "SELECT u.user_id FROM users u LEFT JOIN orders o USING (user_id) "
        "WHERE o.user_id IS NULL ORDER BY 1"
    )
    p = d["users"].loc[~d["users"]["user_id"].isin(d["orders"]["user_id"]), ["user_id"]]
    same(s, p)
    print(f"q12 users with no orders={len(s)}: {s.user_id.tolist()[:5]}...")
    assert len(s) == 10 and s.user_id.min() == 291
    return len(s)


def q13_pivot(d) -> None:
    s = sql(
        """
        SELECT DATE_TRUNC('month', order_date) AS month,
               SUM(amount) FILTER (WHERE category = 'books') AS books,
               SUM(amount) FILTER (WHERE category = 'games') AS games,
               SUM(amount) FILTER (WHERE category = 'home') AS home
        FROM orders JOIN products USING (product_id) GROUP BY 1 ORDER BY 1
        """
    )
    m = d["orders"].merge(d["products"], on="product_id")
    m["month"] = m["order_date"].dt.to_period("M").dt.to_timestamp()
    p = m.pivot_table(
        index="month", columns="category", values="amount", aggfunc="sum"
    ).reset_index()
    p.columns.name = None
    s["month"] = pd.to_datetime(s["month"])
    same(s, p)
    print(f"q13 pivot shape={s.shape}")
    assert s.shape == (2, 4)


def q14_sessionize() -> None:
    clicks = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 1, 2, 2, 2],
            "ts": pd.to_datetime(
                ["2026-05-01 09:00", "2026-05-01 09:10", "2026-05-01 09:55", "2026-05-01 10:05",
                 "2026-05-01 09:00", "2026-05-01 12:00", "2026-05-01 12:20"]
            ),
        }
    )  # fmt: skip
    CON.register("clicks", clicks)
    s = sql(
        """
        SELECT user_id, ts,
               SUM(new_session) OVER (PARTITION BY user_id ORDER BY ts) AS session
        FROM (SELECT *, CASE WHEN ts - LAG(ts) OVER (PARTITION BY user_id ORDER BY ts)
                             <= INTERVAL 30 MINUTE THEN 0 ELSE 1 END AS new_session
              FROM clicks)
        ORDER BY user_id, ts
        """
    )
    x = clicks.sort_values(["user_id", "ts"]).copy()
    gap = x.groupby("user_id")["ts"].diff()
    x["session"] = (~(gap <= pd.Timedelta(minutes=30))).astype(int).groupby(x["user_id"]).cumsum()
    same(s[["user_id", "ts", "session"]], x[["user_id", "ts", "session"]])
    print(f"q14 sessions: {s.groupby('user_id').session.max().to_dict()}")
    assert s.groupby("user_id").session.max().tolist() == [2, 2]


def q15_fan_out(d) -> None:
    shipments = pd.DataFrame({"order_id": [1, 1, 2], "carrier": ["UPS", "UPS", "DHL"]})
    CON.register("shipments", shipments)
    wrong = sql(
        "SELECT SUM(o.amount) AS revenue FROM orders o JOIN shipments s USING (order_id) "
        "WHERE o.order_id IN (1, 2)"
    ).revenue[0]
    right = sql(
        "SELECT SUM(amount) AS revenue FROM orders WHERE order_id IN "
        "(SELECT DISTINCT order_id FROM shipments)"
    ).revenue[0]
    o12 = d["orders"].set_index("order_id").loc[[1, 2], "amount"]
    print(f"q15 revenue of orders 1 and 2: joined={wrong:.2f} correct={right:.2f}")
    assert np.isclose(right, o12.sum()) and np.isclose(wrong, 2 * o12[1] + o12[2])
    assert round(wrong, 2) == 311.90 and round(right, 2) == 179.58
    merged = d["orders"].merge(shipments, on="order_id", validate="many_to_many")
    assert len(merged) == 3
    try:
        d["orders"].merge(shipments, on="order_id", validate="one_to_one")
    except pd.errors.MergeError:
        guarded = True
    else:
        guarded = False
    assert guarded, "validate='one_to_one' catches the duplicate keys"


def q16_null_traps() -> None:
    t = pd.DataFrame({"id": [1, 2, 3, 4], "score": [10.0, None, 30.0, None]})
    banned = pd.DataFrame({"id": [2, None]})
    CON.register("t", t)
    CON.register("banned", banned)
    r = sql(
        "SELECT COUNT(*) AS n_rows, COUNT(score) AS n_scores, AVG(score) AS avg_score, "
        "AVG(COALESCE(score, 0)) AS avg_zero FROM t"
    ).iloc[0]
    not_in = sql("SELECT COUNT(*) AS n FROM t WHERE id NOT IN (SELECT id FROM banned)").n[0]
    not_exists = sql(
        "SELECT COUNT(*) AS n FROM t WHERE NOT EXISTS (SELECT 1 FROM banned b WHERE b.id = t.id)"
    ).n[0]
    print(
        f"q16 COUNT(*)={r.n_rows} COUNT(score)={r.n_scores} "
        f"AVG={r.avg_score} AVG with 0s={r.avg_zero}"
    )
    print(
        f"q16 NOT IN with a NULL in the list returns {not_in} rows; NOT EXISTS returns {not_exists}"
    )
    assert (r.n_rows, r.n_scores, r.avg_score, r.avg_zero) == (4, 2, 20.0, 10.0)
    assert not_in == 0 and not_exists == 3
    assert t["score"].mean() == 20.0 and t["score"].count() == 2
    assert int((~t["id"].isin(banned["id"])).sum()) == 3, "pandas isin has no NULL trap"


def q17_share_of_total(d) -> None:
    s = sql(
        """
        SELECT u.country, p.category, SUM(o.amount) AS revenue,
               SUM(o.amount) / SUM(SUM(o.amount)) OVER (PARTITION BY u.country) AS share
        FROM orders o JOIN users u USING (user_id) JOIN products p USING (product_id)
        GROUP BY 1, 2 ORDER BY 1, 2
        """
    )
    m = d["orders"].merge(d["users"], on="user_id").merge(d["products"], on="product_id")
    p = (
        m.groupby(["country", "category"], as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "revenue"})
    )
    p["share"] = p["revenue"] / p.groupby("country")["revenue"].transform("sum")
    same(s, p)
    assert np.allclose(s.groupby("country").share.sum(), 1.0)
    print(f"q17 rows={len(s)}; shares sum to 1 within each country")
    assert len(s) == 12 and s.country.nunique() == 4 and s.category.nunique() == 3


if __name__ == "__main__":
    data = build_data()
    register(data)
    print(
        f"data: users={len(data['users'])} orders={len(data['orders'])} "
        f"products={len(data['products'])}"
    )
    assert (len(data["users"]), len(data["orders"]), len(data["products"])) == (300, 1447, 30)
    assert data["products"]["category"].nunique() == 3
    assert data["users"]["signup_date"].dt.strftime("%Y-%m").unique().tolist() == ["2026-01"]
    assert data["orders"]["order_date"].max() <= pd.Timestamp("2026-02-28")
    q01_top_n_per_group(data)
    q02_nth_highest_with_ties()
    q03_running_total(data)
    q04_rolling_with_date_spine(data)
    q05_month_over_month(data)
    q06_cohort_retention(data)
    q07_longest_streak()
    q08_ordered_funnel()
    q09_latest_record()
    q10_median_per_group(data)
    q11_pairs_bought_together()
    q12_anti_join(data)
    q13_pivot(data)
    q14_sessionize()
    q15_fan_out(data)
    q16_null_traps()
    q17_share_of_total(data)
