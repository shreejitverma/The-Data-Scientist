---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [reading-and-writing-data-files, ethics-privacy-and-responsible-data-science]
est_hours: 3
sources: [Mitchell - Web Scraping with Python 3rd ed, RFC 9309 - Robots Exclusion Protocol 2022, RFC 9110 - HTTP Semantics 2022, RFC 6585 - Additional HTTP Status Codes 2012, Brooker - Exponential Backoff and Jitter - AWS Architecture Blog 2015, https://requests.readthedocs.io/en/latest/, https://www.crummy.com/software/BeautifulSoup/bs4/doc/]
---

# APIs and Web Scraping

When the data you need lives on someone else's server, you collect it through an API if one exists and by scraping HTML only if it does not.
Either way, the collector is a small distributed system: it must survive failures, respect limits, and leave an auditable record of exactly what it received.

## TL;DR

- Prefer an official API over scraping: it is stable, documented, licensed and cheaper for both sides.
- A robust API client paginates until the server says stop, retries only retryable statuses (429 and 5xx) with capped exponential backoff and jitter, honors `Retry-After`, and sets timeouts on every call.
- Offset pagination over a changing table duplicates or skips rows; cursor (keyset) pagination does not.
- Parse HTML with a real parser and stable selectors, never with regular expressions; expect the markup to change without notice.
- Cache every raw response on disk, keyed by the request, so a re-run costs zero calls and every number can be traced to the bytes it came from.
- Check `robots.txt`, the terms of service and privacy law before scraping; rate-limit yourself even when the site does not.

## Learning objectives

- Write a paginated API client with timeouts, retries, backoff and jitter, and explain each choice.
- Distinguish retryable from non-retryable HTTP errors.
- Explain why offset pagination drifts and how cursor pagination fixes it.
- Extract structured fields from HTML with a parser and validate the result.
- Interpret a `robots.txt` file and state the legal and ethical limits of scraping.
- Design a raw-response cache that makes collection reproducible.

## Core concepts

### HTTP in one screen

An API call is an HTTP request: a method (`GET` reads, `POST` creates), a URL with query parameters, headers (authentication, content type, user agent), and for writes a body.
The response carries a status code, headers and a body, usually JSON.

| Status | Meaning | What the client should do |
| :--- | :--- | :--- |
| 200, 201, 204 | Success | Parse the body |
| 301, 302, 307, 308 | Redirect | Follow (most clients do by default) |
| 400, 422 | Your request is malformed | Fix the code; retrying cannot help |
| 401, 403 | Not authenticated or not allowed | Fix credentials or scope; do not retry |
| 404 | Not found | Record and move on |
| 429 | Too many requests (RFC 6585) | Wait for `Retry-After`, then retry |
| 500, 502, 503, 504 | Server-side or gateway failure | Retry with backoff |

> [!info] Covered in depth elsewhere
> HTTP semantics, authentication schemes (API keys, OAuth 2, JWT) and server-side rate limiting are engineering topics owned by [TDE API Engineering](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/README.md); see especially [API authentication](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/14-API-Authentication-and-Identity/README.md).
> This note covers the client a data scientist writes to collect data.

### Authentication without leaking secrets

Most APIs want a key or an OAuth token in a header (`Authorization: Bearer <token>`).
Read it from an environment variable or a secrets manager, never from a literal in a notebook that will be committed or shared.
Keys in URLs end up in server logs and browser history; prefer headers.

### Pagination

APIs return large collections in pages.
Two designs dominate:

- **Offset/limit**: `?offset=40&limit=20`.
  Simple and allows jumping to page 50, but the server re-counts from the top on every call, and if rows are inserted or deleted between calls the window shifts.
- **Cursor/keyset**: the response includes an opaque `next_cursor` (often the last id or timestamp seen), and the next call asks for rows after it.
  Stable under inserts and cheap for the server, but you can only walk forward.

Stop when the server says there is no next page, not when a page is shorter than `limit`: some APIs return short pages mid-stream after filtering.

> [!warning] Offset drift
> Paging newest-first with offsets while new rows arrive pushes every row down by one per insert.
> The last row of page one reappears as the first row of page two, and the new row is never seen.

### Retries, backoff and jitter

Transient failures are normal: rate limits, deploys, overloaded gateways.
A retry policy has four parts:

1. **Which errors**: retry 429 and 5xx and network timeouts; never retry 4xx client errors, which will fail identically forever.
2. **How long to wait**: honor `Retry-After` when present; otherwise use capped exponential backoff, $d_k = \min(\text{cap}, \text{base} \cdot 2^k)$ for attempt $k$.
3. **Jitter**: if a thousand clients fail at the same instant and all wait exactly $d_k$, they all retry at the same instant too.
   **Full jitter** draws $d_k \sim \text{Uniform}(0, \min(\text{cap}, \text{base} \cdot 2^k))$, which spreads the retries and halves the mean wait.
4. **When to give up**: a maximum number of attempts or a total deadline, then fail loudly with the last status.

```mermaid
flowchart TD
    A[Send request with timeout] --> B{Status?}
    B -- 2xx --> C[Parse, cache raw body, advance cursor]
    B -- "4xx except 429" --> D[Fail now: the request is wrong]
    B -- "429 or 5xx or timeout" --> E{Attempts left?}
    E -- no --> F[Fail with last status and context]
    E -- yes --> G["Wait Retry-After if given,<br/>else Uniform(0, min(cap, base * 2^k))"]
    G --> A
    C --> H{next_cursor?}
    H -- yes --> A
    H -- no --> I[Done: verify row count and uniqueness]
```

Retrying is safe for `GET` because reading twice changes nothing.
Retrying a `POST` can create duplicates unless the API supports idempotency keys; see [TDE on retries and jitter](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/16-Resilience-Rate-Limiting-and-Idempotency/Retries-Exponential-Backoff-Full-vs-Decorrelated-Jitter-and-Stamina.md) and [429 and `Retry-After` semantics](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/16-Resilience-Rate-Limiting-and-Idempotency/Standard-RateLimit-Headers-IETF-Draft-and-429-Retry-After-Semantics.md).

A client with `requests` looks like this (not executed here; `requests` is not installed and the examples make no network calls):

*Not executed: requires the requests package and a live endpoint.*

```python
import os, time, random, requests

session = requests.Session()
session.headers.update(
    {
        "Authorization": f"Bearer {os.environ['API_TOKEN']}",
        "User-Agent": "research-bot/1.0 (data-team@example.org)",
    }
)


def get(url, params, max_retries=5, base=0.5, cap=30):
    for attempt in range(max_retries + 1):
        r = session.get(url, params=params, timeout=(3.05, 30))  # connect, read
        if r.status_code < 400:
            return r
        if r.status_code not in {429, 500, 502, 503, 504} or attempt == max_retries:
            r.raise_for_status()
        retry_after = r.headers.get("Retry-After")
        time.sleep(
            float(retry_after) if retry_after else random.uniform(0, min(cap, base * 2**attempt))
        )
```

`Retry-After` can also be an HTTP date rather than seconds; production clients handle both.

### Web scraping

Scraping means fetching pages built for humans and extracting data from their HTML.
The HTML is a tree; a parser builds it and selectors find nodes:

| Tool | What it is | When |
| :--- | :--- | :--- |
| `html.parser` (stdlib) | Event-based parser | No dependencies, small jobs (used in the example) |
| BeautifulSoup | Tree API over a parser | Readable selectors (`soup.select("div.product h2.name")`), tolerant of bad HTML |
| lxml | Fast C parser with XPath and CSS | Large volumes |
| `pd.read_html` | Extracts every `<table>` into DataFrames | Pages whose data is already in tables; needs lxml or bs4 |
| Playwright, Selenium | Real browser automation | Pages that render their data with JavaScript |

*Not executed: requires beautifulsoup4.*

```python
from bs4 import BeautifulSoup

soup = BeautifulSoup(html, "html.parser")
rows = [
    {
        "sku": d["data-sku"],
        "name": d.select_one(".name").get_text(strip=True),
        "price": d.select_one(".price").get_text(strip=True),
    }
    for d in soup.select("div.product")
]
```

Before writing a scraper, open the browser's network tab: many "HTML" sites load their data from a JSON endpoint you can call directly, which is faster and far more stable.

> [!tip] Selectors are a contract you did not sign
> Prefer semantic hooks (`data-*` attributes, ids, table headers) over position (`div:nth-child(3)`).
> Validate every scraped batch (row counts, required fields non-null, prices parse), because a redesign breaks a scraper silently: it returns zero rows, not an error.

### robots.txt, terms and the law

`robots.txt` at the site root tells crawlers which paths they may fetch (RFC 9309, 2022).
Rules are grouped by `User-agent`; under RFC 9309 the most specific (longest) matching path rule wins; `Crawl-delay` is a widely used but non-standard extension.
Older parsers, including `urllib.robotparser` in Python 3.12 and early 3.13 releases, apply the first matching rule instead, so put a narrow `Allow` before the broad `Disallow` it carves out of.
It is a request, not access control, and honoring it is the minimum of good conduct, not the maximum.

Legality depends on jurisdiction, the site's terms, whether you log in, and what the data contains.
In the United States, *Van Buren v. United States* (2021) narrowed the computer-fraud statute and the *hiQ v. LinkedIn* litigation suggested that scraping public pages is not by itself unauthorized access, yet hiQ still lost on breach of the user agreement.
Personal data collected by scraping is still personal data under GDPR and similar laws.
This is not legal advice: when the data is personal, behind a login, or for commercial use, ask counsel; see [Ethics, Privacy and Responsible Data Science](../01-Foundations-and-Workflow/06-Ethics-Privacy-and-Responsible-Data-Science.md).

Good-citizen defaults: identify yourself in `User-Agent` with a contact, keep to one request per second or the stated `Crawl-delay`, scrape off-peak, fetch only what you need, and stop when asked.

### Caching raw responses

Store every response body exactly as received, keyed by a hash of the request (URL, parameters, relevant headers), with a timestamp:

```text
raw/api.example.com/items/2026-12-06/3f1a...e9.json
```

This buys three things: re-running the parsing code makes no network calls, a bug in parsing can be fixed and replayed without re-collecting, and every number in the analysis can be traced to the bytes the server sent.
For data that changes, the collection date is part of the key; for HTTP-level caching semantics (`ETag`, `Cache-Control`), see [client-side HTTP caching in Python](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/03-HTTP-Caching-and-Conditional-Requests/Client-Side-HTTP-Caching-in-Python-Clients.md).

```mermaid
flowchart LR
    A[Request spec] --> B{Hash in raw cache?}
    B -- yes --> C[Read raw bytes from disk]
    B -- no --> D[Fetch with retries] --> E[Write raw bytes, never modified] --> C
    C --> F[Parse and validate] --> G[Typed Parquet table]
```

## Worked examples

All numbers below are computed in [code/apis_and_web_scraping.py](code/apis_and_web_scraping.py), against an in-process fake API and inline HTML fixtures: the examples make no network calls.

### Example 1: paginating through failures

A fake API serves 95 records in pages of 20 with cursor pagination.
Its second call returns 429 with `Retry-After: 2`, and its fourth and fifth calls return 503.

- The client makes 8 calls for 5 pages: 3 retries.
- It "waits" (in simulated time) 2.34 seconds: 2 seconds from `Retry-After`, plus two full-jitter draws, from $[0, 0.5]$ and $[0, 1]$, for the consecutive 503s.
- The result has 95 rows and 95 unique ids.

With retries disabled, the very first 429 ends the job.
Checking that the row count and id uniqueness match expectations at the end is what catches a pagination bug.

### Example 2: the backoff schedule

With base 0.5 seconds and cap 30 seconds, the capped exponential delays for attempts 0 to 7 are

$$
0.5,\ 1,\ 2,\ 4,\ 8,\ 16,\ 30,\ 30 \quad \text{seconds, total } 91.5 .
$$

Full jitter draws each delay uniformly below its ceiling, so the simulated mean delays are half of those values (0.25, 0.5, 1.0, ... 15.0) within 5 percent.
The cap matters: without it, attempt 7 would wait 64 seconds and attempt 10 more than eight minutes.

### Example 3: offset pagination drift

A table of ids 100 down to 1 is paged newest-first, 10 per page, and one new row (id 101) arrives right after the first page is fetched.

- Offset pagination fetches 101 rows: id 91 appears twice (the end of page one, then the start of page two), and the new id 101 is never seen.
- Keyset pagination (`id < last_seen`) fetches exactly the 100 rows that existed when it started, with no duplicates.

A naive `drop_duplicates` would hide the duplicate but not the miss.

### Example 4: reading robots.txt

The file allows `/search/about` and then disallows `/private/` and `/search` for every agent, sets `Crawl-delay: 5`, and blocks `BadBot` entirely.
Python's `urllib.robotparser` answers:

| Agent and path | Allowed? |
| :--- | :--- |
| research-bot `/products/42` | yes |
| research-bot `/private/report` | no |
| research-bot `/search?q=tv` | no |
| research-bot `/search/about` | yes: the `Allow` is both longer and listed first, so longest-match and first-match parsers agree |
| BadBot `/products/42` | no |

and `crawl_delay("research-bot")` returns 5.

### Example 5: scraping a product list

The fixture has three `div.product` blocks and one advertisement that also contains a price.
The stdlib parser collects 3 products (the ad is correctly ignored), decodes `&amp;` in "Toaster & Grill", and the cleaned prices (`$1,049.00` becomes 1049.0) sum to 1,078.99.
One product has no stock element, so `stock` is missing for it; `in_stock` is true for only 1 of 3.
A regex such as `\$[\d,.]+` over the raw page would have picked up the ad's $0.99 as a fourth price.

### Example 6: a raw-response cache

Crawling all 95 records with a hash-keyed cache takes 5 calls the first time and 0 calls the second time, and both runs return 95 rows.

## Pitfalls

- **No timeout.**
  A request without a timeout can hang forever on a stalled connection; always pass one (connect and read).
- **Retrying everything.**
  Retrying a 400 or 401 just repeats the failure and may get your key banned; retry only 429, 5xx and network errors.
- **Retrying without jitter.**
  Synchronized clients hammer the recovering server in waves; use full jitter.
- **Stopping on a short page.**
  Some APIs return fewer than `limit` rows mid-stream; follow the cursor or `next` link until it is absent.
- **Offset pagination on live data.**
  Use cursors, or snapshot by a fixed `updated_before` timestamp, and check uniqueness and counts afterwards.
- **Parsing only, storing nothing.**
  Without raw responses you cannot debug a parsing bug or prove where a number came from; cache raw bytes first.
- **Scraping with regular expressions.**
  HTML is not a regular language; use a parser, then apply regex only to the extracted text fields.
- **Assuming a scraper that ran yesterday still works.**
  Layout changes return empty or shifted fields without raising; validate counts and required fields on every run.
- **Committing API keys.**
  Keys in notebooks leak through git history; load them from the environment and rotate any key that was ever committed.

## Flashcards

#flashcards/ds/wr

Which HTTP statuses should a data-collection client retry?
?
429 (rate limited), 5xx server and gateway errors, and network timeouts.
Never other 4xx errors: the request itself is wrong and will fail the same way again.

What is full jitter, and why use it?
?
Each retry waits a uniform random time between 0 and the capped exponential ceiling, $\min(\text{cap}, \text{base} \cdot 2^k)$.
It prevents many clients from retrying in synchronized waves, and it halves the mean wait.

Why does offset pagination produce duplicates and misses on a live table?
?
Each call re-counts rows from the top, so inserts between calls shift the window: rows near page boundaries repeat and newly inserted rows are skipped.

How does cursor (keyset) pagination avoid drift?
?
Each request asks for rows strictly after the last key seen, so inserts elsewhere in the ordering do not move the window.

What should you do with a `Retry-After` header?
?
Wait at least that long before retrying; it overrides your own backoff schedule.
It may be a number of seconds or an HTTP date.

Why cache raw API responses rather than only the parsed table?
?
Re-runs cost no calls, parsing bugs can be fixed and replayed, and every number traces to the exact bytes received.

What does robots.txt do, and what does it not do?
?
It states which paths a site asks crawlers to avoid, by user agent, and can set a crawl delay.
It is not access control and does not by itself settle legality or terms of service.

Why not extract data from HTML with regular expressions?
?
HTML nesting and attribute order break regex patterns, and a regex cannot tell page structure apart, such as a price in an ad versus a product.
Use a parser with selectors and keep regex for cleaning extracted text.

Before writing a scraper for a dynamic page, what should you check first?
?
The browser's network tab: the page often loads its data from a JSON endpoint you can call directly.

## Connections

- Before this: [Reading and Writing Data Files](01-Reading-and-Writing-Data-Files.md) for JSON handling and [Ethics, Privacy and Responsible Data Science](../01-Foundations-and-Workflow/06-Ethics-Privacy-and-Responsible-Data-Science.md).
- Next: [Data Cleaning Workflow](04-Data-Cleaning-Workflow.md) and [Data Validation and Contracts](10-Data-Validation-and-Contracts.md) to check every collected batch; [Text Cleaning and Regular Expressions](08-Text-Cleaning-and-Regular-Expressions.md) for the extracted text.
- In The-Distinguished-Engineer: [offset pagination and window drift](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/05-Pagination-Filtering-and-Query-Patterns/Offset-Limit-Pagination-Mechanics-Cost-and-Window-Drift.md), [keyset pagination](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/05-Pagination-Filtering-and-Query-Patterns/Keyset-Seek-Pagination-and-Composite-Tie-Breaker-Cursors.md), [rate-limiting algorithms](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/16-Resilience-Rate-Limiting-and-Idempotency/Rate-Limiting-Algorithms-Token-Bucket-Leaky-Bucket-and-Sliding-Window.md) from the server's side, and [HTML parsing in the standard library](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/Python_Zero_to_Godhood/Chapter_42_HTML_Parsing_and_Internet_Data_html_email.md).
- In The-Data-Engineer: [scheduled ingestion pipelines](https://github.com/shreejitverma/The-Data-Engineer) for turning a collection script into an orchestrated job.
- Labs: [Intermediate Importing Data in Python](../90-Archive/04-Data-Wrangling/Intermediate-Importing-Data-in-Python) (importing from the web and from APIs) and the [Social Blade scraping project](../90-Archive/19-Projects/Unique-Things/004-socialblade-scrape).

## Further reading

- Mitchell, *Web Scraping with Python*, 3rd edition (O'Reilly, 2024): parsers, crawlers, JavaScript pages and the legal landscape.
- Brooker, "Exponential Backoff and Jitter", AWS Architecture Blog (2015): the simulation that made full jitter the default.
- RFC 9309, "Robots Exclusion Protocol" (2022); RFC 9110, "HTTP Semantics" (2022); RFC 6585 for status 429.
- [Requests documentation](https://requests.readthedocs.io/en/latest/): sessions, timeouts and adapters with retry.
- [Beautiful Soup documentation](https://www.crummy.com/software/BeautifulSoup/bs4/doc/): navigating and searching the parse tree.
