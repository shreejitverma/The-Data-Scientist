"""Numbers quoted in 02-APIs-and-Web-Scraping.md.

No network calls: a fake paginated API with injected failures stands in for the server, and
HTML and robots.txt are inline fixtures. Run from this folder: python apis_and_web_scraping.py
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.robotparser import RobotFileParser

import pandas as pd

# ---------------------------------------------------------------------------------------------
# A fake REST API: 95 records, cursor pagination, a 429 every few calls, one 503.
# ---------------------------------------------------------------------------------------------


@dataclass
class Response:
    status: int
    body: str
    headers: dict[str, str] = field(default_factory=dict)


class FakeAPI:
    """Serves /items?cursor=..&limit=.. and fails on a fixed schedule of call numbers."""

    def __init__(self, n_records: int = 95, fail_on: dict[int, int] | None = None):
        self.records = [{"id": i, "value": i * i} for i in range(1, n_records + 1)]
        self.fail_on = fail_on or {}
        self.calls = 0

    def get(self, cursor: int = 0, limit: int = 20) -> Response:
        self.calls += 1
        status = self.fail_on.get(self.calls)
        if status == 429:
            return Response(429, '{"error": "rate limited"}', {"Retry-After": "2"})
        if status is not None:
            return Response(status, '{"error": "unavailable"}')
        page = [r for r in self.records if r["id"] > cursor][:limit]
        has_more = bool(page) and page[-1]["id"] < self.records[-1]["id"]
        nxt = page[-1]["id"] if has_more else None
        return Response(200, json.dumps({"data": page, "next_cursor": nxt}))


RETRYABLE = {429, 500, 502, 503, 504}


def backoff_delay(attempt: int, base: float, cap: float, rng: random.Random | None) -> float:
    """Capped exponential backoff; full jitter draws uniformly from [0, ceiling]."""
    ceiling = min(cap, base * 2**attempt)
    return rng.uniform(0, ceiling) if rng else ceiling


def get_with_retries(
    api: FakeAPI, cursor: int, limit: int, log: dict, max_retries: int = 5
) -> Response:
    rng = random.Random(42)
    for attempt in range(max_retries + 1):
        resp = api.get(cursor, limit)
        if resp.status == 200:
            return resp
        if resp.status not in RETRYABLE or attempt == max_retries:
            raise RuntimeError(f"giving up: HTTP {resp.status}")
        log["retries"] += 1
        wait = float(resp.headers.get("Retry-After", 0)) or backoff_delay(attempt, 0.5, 30, rng)
        log["waited"] += wait  # a real client would time.sleep(wait) here
    raise AssertionError("unreachable")


def fetch_all(api: FakeAPI, limit: int = 20) -> tuple[list[dict], dict]:
    log = {"retries": 0, "waited": 0.0, "pages": 0}
    out, cursor = [], 0
    while True:
        resp = get_with_retries(api, cursor, limit, log)
        body = json.loads(resp.body)
        out.extend(body["data"])
        log["pages"] += 1
        if body["next_cursor"] is None:
            return out, log
        cursor = body["next_cursor"]


def example_1_pagination_and_retries() -> None:
    api = FakeAPI(fail_on={2: 429, 4: 503, 5: 503})
    rows, log = fetch_all(api)
    df = pd.DataFrame(rows)
    print(f"ex1 rows={len(df)} pages={log['pages']} calls={api.calls} retries={log['retries']}")
    print(f"ex1 simulated wait={log['waited']:.2f} s unique ids={df['id'].nunique()}")
    assert len(df) == 95 and df["id"].is_unique and log["pages"] == 5
    assert api.calls == 8 and log["retries"] == 3
    assert round(log["waited"], 2) == 2.34  # 2 s from Retry-After plus two jittered waits

    # Without retries the first 429 kills the job.
    try:
        get_with_retries(FakeAPI(fail_on={1: 429}), 0, 20, {"retries": 0, "waited": 0.0}, 0)
        died = False
    except RuntimeError:
        died = True
    assert died


def example_2_backoff_schedule() -> None:
    plain = [backoff_delay(a, 0.5, 30, None) for a in range(8)]
    rng = random.Random(0)
    jitter_means = [
        sum(backoff_delay(a, 0.5, 30, rng) for _ in range(20_000)) / 20_000 for a in range(8)
    ]
    print(f"ex2 capped exponential delays={plain} total={sum(plain):.1f}")
    print(f"ex2 full-jitter mean delays={[round(x, 2) for x in jitter_means]}")
    assert plain == [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]
    assert sum(plain) == 91.5
    assert all(abs(m - c / 2) < 0.05 * c for m, c in zip(jitter_means, plain, strict=True))


def offset_pages(table: list[int], limit: int, insert_after_first: int) -> list[int]:
    """Offset pagination over a newest-first list; a new row arrives after page one."""
    seen, offset = [], 0
    while offset < len(table):
        seen.extend(table[offset : offset + limit])
        if offset == 0:
            table.insert(0, insert_after_first)  # newest-first: new row lands at the top
        offset += limit
    return seen


def example_3_offset_drift() -> None:
    table = list(range(100, 0, -1))  # ids 100..1, newest first
    seen = offset_pages(table, limit=10, insert_after_first=101)
    dupes = len(seen) - len(set(seen))
    missed = set(range(1, 102)) - set(seen)
    print(f"ex3 offset pagination: fetched={len(seen)} duplicates={dupes} missed={sorted(missed)}")
    assert dupes == 1 and missed == {101}
    assert [i for i in set(seen) if seen.count(i) > 1] == [91]

    # Keyset (cursor) pagination: "id < last_seen" is immune to inserts above the cursor.
    table = list(range(100, 0, -1))
    seen, last = [], None
    while True:
        page = [i for i in table if last is None or i < last][:10]
        if not page:
            break
        seen.extend(page)
        if last is None:
            table.insert(0, 101)
        last = page[-1]
    assert len(seen) == 100 and len(set(seen)) == 100


ROBOTS = """
User-agent: *
Allow: /search/about
Disallow: /private/
Disallow: /search
Crawl-delay: 5

User-agent: BadBot
Disallow: /
"""


def example_4_robots() -> None:
    rp = RobotFileParser()
    rp.parse(ROBOTS.splitlines())
    checks = {
        "/products/42": rp.can_fetch("research-bot", "https://shop.test/products/42"),
        "/private/report": rp.can_fetch("research-bot", "https://shop.test/private/report"),
        "/search?q=tv": rp.can_fetch("research-bot", "https://shop.test/search?q=tv"),
        "BadBot /products/42": rp.can_fetch("BadBot", "https://shop.test/products/42"),
    }
    print(f"ex4 robots {checks} crawl_delay={rp.crawl_delay('research-bot')}")
    assert checks == {
        "/products/42": True,
        "/private/report": False,
        "/search?q=tv": False,
        "BadBot /products/42": False,
    }
    assert rp.crawl_delay("research-bot") == 5
    # RFC 9309 says the longest matching rule wins; Python 3.12 and early 3.13 releases apply
    # the first matching rule instead. Listing the narrow Allow first gives the same answer
    # under both readings, which is why real robots.txt files put exceptions first.
    assert rp.can_fetch("research-bot", "https://shop.test/search/about") is True
    first_match = RobotFileParser()
    first_match.parse(["User-agent: *", "Allow: /search/about", "Disallow: /search"])
    assert first_match.can_fetch("research-bot", "https://shop.test/search/about") is True


HTML = """
<html><body>
<div class="product" data-sku="A-1"><h2 class="name">Kettle</h2>
  <span class="price">$24.99</span><span class="stock">In stock</span></div>
<div class="product" data-sku="B-7"><h2 class="name">Toaster &amp; Grill</h2>
  <span class="price">$1,049.00</span><span class="stock">Out of stock</span></div>
<div class="product" data-sku="C-3"><h2 class="name">Mug</h2>
  <span class="price sale">$5.00</span></div>
<div class="ad"><span class="price">$0.99</span></div>
</body></html>
"""


class ProductParser(HTMLParser):
    """Collect one dict per div.product; stdlib-only stand-in for BeautifulSoup selectors."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.products: list[dict] = []
        self.current: dict | None = None
        self.field: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        classes = (a.get("class") or "").split()
        if tag == "div" and "product" in classes:
            self.current = {"sku": a.get("data-sku"), "name": None, "price": None, "stock": None}
        elif self.current is not None:
            for f in ("name", "price", "stock"):
                if f in classes:
                    self.field = f

    def handle_endtag(self, tag: str) -> None:
        if tag == "div" and self.current is not None:
            self.products.append(self.current)
            self.current = None
        self.field = None

    def handle_data(self, data: str) -> None:
        if self.current is not None and self.field:
            self.current[self.field] = (self.current[self.field] or "") + data.strip()


def example_5_parse_html() -> None:
    p = ProductParser()
    p.feed(HTML)
    df = pd.DataFrame(p.products)
    df["price"] = df["price"].str.replace(r"[$,]", "", regex=True).astype(float)
    df["in_stock"] = df["stock"].eq("In stock")
    print(df.to_string(index=False))
    print(f"ex5 products={len(df)} mean price={df['price'].mean():.2f} missing stock=1")
    assert len(df) == 3  # the ad block is not a product
    assert df["name"].tolist() == ["Kettle", "Toaster & Grill", "Mug"]
    assert df["price"].sum() == 1078.99
    assert df["stock"].isna().sum() == 1 and df["in_stock"].sum() == 1
    # A regex over raw HTML cannot tell the ad's price from a product's.
    assert re.findall(r"\$[\d,.]+", HTML) == ["$24.99", "$1,049.00", "$5.00", "$0.99"]


def example_6_cache_raw_responses() -> None:
    """Key the cache by a hash of the request so re-runs make no calls."""
    cache: dict[str, str] = {}
    api = FakeAPI()

    def cached_get(cursor: int, limit: int) -> str:
        key = hashlib.sha256(json.dumps({"cursor": cursor, "limit": limit}).encode()).hexdigest()
        if key not in cache:
            cache[key] = api.get(cursor, limit).body
        return cache[key]

    def crawl() -> int:
        n, cursor = 0, 0
        while cursor is not None:
            body = json.loads(cached_get(cursor, 20))
            n += len(body["data"])
            cursor = body["next_cursor"]
        return n

    first, calls_first = crawl(), api.calls
    second = crawl()
    print(f"ex6 first run rows={first} calls={calls_first}; second run calls={api.calls - 5}")
    assert first == second == 95 and calls_first == 5 and api.calls == 5


if __name__ == "__main__":
    example_1_pagination_and_retries()
    example_2_backoff_schedule()
    example_3_offset_drift()
    example_4_robots()
    example_5_parse_html()
    example_6_cache_raw_responses()
