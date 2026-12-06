---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [pandas-data-model-indexing-and-selection, data-types-measurement-and-data-quality]
est_hours: 3
sources: [McKinney - Python for Data Analysis 3rd ed ch 6, RFC 4180 - Common Format and MIME Type for CSV Files, Melnik et al - Dremel - Interactive Analysis of Web-Scale Datasets - VLDB 2010, https://pandas.pydata.org/docs/user_guide/io.html, https://parquet.apache.org/docs/, https://arrow.apache.org/docs/python/feather.html]
---

# Reading and Writing Data Files

Most analysis bugs are born in the first line of code: the one that reads the file.
A reader that guesses types, encodings and dates guesses wrong often enough that you should never let it guess on data you care about.

## TL;DR

- CSV has no schema: every type, missing-value marker, date format and encoding is a guess, and `pd.read_csv` defaults silently drop leading zeros, turn the country code `NA` into missing, and leave dates and `1,234.50` as text.
- Pin the schema on read: `dtype=`, `keep_default_na=False` with explicit `na_values=`, `thousands=`, `decimal=`, `sep=`, `parse_dates=` with an explicit `date_format=`, and `encoding=`.
- Decoding with the wrong encoding either raises (UTF-8 reading Latin-1) or, worse, succeeds with garbage (Latin-1 reading UTF-8 gives `JosÃ©`).
- `pd.json_normalize` flattens nested JSON; `record_path` explodes a child list into rows and `meta` repeats parent fields, but parents with empty child lists vanish.
- Parquet is columnar, typed and compressed: on a 1M-row table it was 3.3x smaller than CSV, kept timestamps and categories, and read many times faster once the CSV had to restore the same types.
- Store raw data exactly as received, and write your cleaned intermediate tables as Parquet, not CSV.

## Learning objectives

- Diagnose the common ways `read_csv` corrupts data silently and fix each with an explicit argument.
- Identify a file's encoding problem from its symptom (exception versus mojibake) and choose the right codec.
- Flatten nested JSON into tidy tables with `json_normalize`, keeping the parent-child keys.
- Explain why columnar formats (Parquet, Feather/Arrow) are smaller and faster, and when CSV is still the right choice.
- Choose a file format and compression codec for raw, intermediate and shared data.

## Core concepts

### Schema on read versus schema on write

A **schema** says what each column is: its name, type, nullability and units.
Formats differ in where the schema lives.

| Format | Schema | Layout | Compression | Typical use |
| :--- | :--- | :--- | :--- | :--- |
| CSV / TSV | None: inferred on every read | Row text | Optional whole-file (gzip, zstd) | Exchange with humans and legacy tools |
| JSON / NDJSON | Implicit, per record, nestable | Row text | Optional whole-file | API payloads, logs, semi-structured data |
| Excel (.xlsx) | Per-cell types, often wrong | Zipped XML | Built in | Business users; never as a pipeline format |
| Parquet | Embedded, typed, nested | Columnar, row groups | Per column chunk (snappy, zstd, gzip) | Analytical storage, data lakes |
| Feather v2 (Arrow IPC) | Embedded, typed | Columnar, Arrow memory layout | Optional (lz4, zstd) | Fast local interchange between processes and languages |

**Schema on read** (CSV, JSON) means every consumer re-infers the types, and two consumers can disagree.
**Schema on write** (Parquet, Feather, a database) fixes the types once, when the file is written.

> [!tip] Intuition
> A CSV file is a letter in which every number has been spelled out in words.
> The reader has to guess whether "02139" is a number or a postcode, and it usually guesses "number".

### CSV: the format without a standard

RFC 4180 describes the common core: comma-separated fields, CRLF line ends, double quotes around fields that contain commas, quotes or newlines, and `""` for a literal quote.
Real files ignore it freely.
The failure modes worth memorizing:

| Problem | Symptom | Fix in `pd.read_csv` |
| :--- | :--- | :--- |
| Identifier with leading zeros (ZIP, account, SKU) | `02139` becomes `2139` | `dtype={"zip": "str"}` |
| Default sentinel strings (`NA`, `N/A`, `null`, `None`) | Namibia's code `NA` becomes missing | `keep_default_na=False, na_values=[...]` |
| Thousands separator | `"1,234.50"` stays a string | `thousands=","` |
| European locale | `12,5` with `;` separators parsed as one column | `sep=";", decimal=","` |
| Ambiguous dates | `03/04/2024` is March 4 or April 3 | `parse_dates=[...], date_format="%m/%d/%Y"` |
| Unquoted embedded delimiter | Columns shift right, first field becomes the index | Fix upstream; `on_bad_lines="error"` to fail loudly |
| Wrong encoding | `UnicodeDecodeError` or mojibake | `encoding="latin-1"`, `"cp1252"`, `"utf-8-sig"` |
| Mixed types in one column | Column falls back to `str` / object | Explicit `dtype`, then validate |

pandas 3 changes two defaults that matter here.
Text columns now load as the dedicated `str` dtype (backed by PyArrow where available) rather than `object`, so `df.dtypes` says `str`.
Copy-on-write is always on, so the habit of fixing a column with chained assignment (`df["a"][mask] = x`) never modifies `df`; use `df.loc[mask, "a"] = x` or `assign`.

> [!warning] Silent shifts
> A line like `Smith, J,Boston` under a two-column header has three fields.
> pandas makes the extra leading field the index instead of raising, so the row looks fine and every column is wrong.
> Count fields per line, or read with `index_col=False` and validate column counts, whenever a file comes from a hand-built export.

### Encodings

Text files are bytes; an **encoding** maps bytes to characters.
UTF-8 uses one byte for ASCII and two to four bytes for everything else.
Latin-1 (ISO-8859-1) and its Windows cousin cp1252 use exactly one byte per character and cover only Western European letters.

Two asymmetric failures follow:

- Reading Latin-1 bytes as UTF-8 **raises**, because byte `0xE9` (`é` in Latin-1) is not a valid UTF-8 sequence on its own.
- Reading UTF-8 bytes as Latin-1 **never raises**, because every byte is a valid Latin-1 character; `é` (bytes `C3 A9`) prints as `Ã©`.
  This garbled text is called mojibake, and it is the more dangerous failure because nothing stops the pipeline.

A UTF-8 **byte-order mark** (BOM, bytes `EF BB BF`) at the start of files saved by Excel can glue itself to the first column name.
pandas strips it when reading with the default UTF-8 codec; other tools may not, so a column called `﻿name` is a BOM symptom.

> [!info] Covered in depth elsewhere
> The `csv` module's dialects and quoting rules are covered in [TDE Python chapter 40](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/Python_Zero_to_Godhood/Chapter_40_Delimited_and_Configuration_Files_csv_configparser.md); Unicode normalization of the decoded text is in [Text Cleaning and Regular Expressions](08-Text-Cleaning-and-Regular-Expressions.md).

### JSON and nested data

JSON maps naturally to Python dicts and lists, but analysis wants a rectangle.
`pd.json_normalize` flattens nested objects into dotted column names (`customer.name`) and, with `record_path`, explodes a nested list so each child becomes a row.
`meta` copies parent fields onto each child row so the two tables can be joined back.

```mermaid
flowchart LR
    A["orders: list of objects"] --> B["json_normalize(orders)<br/>one row per order<br/>customer.name, customer.tier"]
    A --> C["json_normalize(orders, record_path='items', meta=['id'])<br/>one row per item<br/>sku, qty, price, order.id"]
    B -- "join on id" --> D[Order-level analysis]
    C -- "aggregate by order.id" --> D
```

Three traps recur:

- A missing key and an explicit `null` both become `NaN`, so you lose the distinction between "not sent" and "sent as empty".
- Parents whose child list is empty produce no child rows, so counts from the child table under-count parents.
- Lists you did not name in `record_path` stay as Python lists in an object column; use `explode` or a second `json_normalize` call.

For large line-delimited JSON (NDJSON, one object per line), `pd.read_json(path, lines=True, chunksize=...)` streams it; Polars and DuckDB read it faster and infer nested types (see [Polars, DuckDB and Arrow](../03-Python-Data-Stack/08-Polars-DuckDB-and-Arrow.md)).

### Why columnar formats win for analytics

Parquet stores each column contiguously inside row groups, with the type, min and max statistics and the encoding in the file footer.
This layout comes from Google's Dremel paper and gives three advantages:

1. **Compression works better** because a column holds similar values: dictionary encoding turns five country codes into small integers, run-length encoding collapses repeats, and a general codec (snappy, zstd) squeezes what remains.
2. **Column pruning**: reading two columns of fifty touches only those two columns' bytes.
3. **Predicate pushdown**: row-group statistics let a reader skip groups whose min and max exclude the filter (`pd.read_parquet(path, filters=[("country", "==", "DE")])`).

Feather v2 is the Arrow in-memory format written to disk, so reading it is close to a memory copy; it compresses less than Parquet and is meant for short-lived local interchange.

```mermaid
flowchart TD
    A[Choosing a file format] --> B{Who reads it?}
    B -- "A person or legacy tool" --> C["CSV, UTF-8, explicit header,<br/>ISO 8601 dates; publish the schema alongside"]
    B -- "Your own pipeline or other analysts" --> D{Long-lived or shared?}
    D -- yes --> E["Parquet with zstd,<br/>partitioned by a low-cardinality key if large"]
    D -- "no, same machine, minutes to days" --> F[Feather / Arrow IPC]
    B -- "An API or log stream" --> G["NDJSON in, Parquet as soon as it lands"]
```

### Excel

`pd.read_excel` needs an engine (`openpyxl` for .xlsx, `calamine` for speed), which this vault's environment does not install, so the snippet below is not executed:

*Not executed: requires openpyxl or python-calamine.*

```python
sheets = pd.read_excel("budget.xlsx", sheet_name=None, header=2, dtype={"cost_center": "str"})
for name, frame in sheets.items():
    print(name, frame.shape)
```

Excel files carry their own traps: dates stored as serial numbers (days since 1899-12-30), numbers stored as text, merged header cells, hidden rows, totals rows inside the data, and multiple tables on one sheet.
Treat Excel as a source to be converted once into a typed format, never as an intermediate.

### Compression

Whole-file compression (`.csv.gz`, `.csv.zst`) shrinks CSV well but forces a full decompress-and-parse on every read and is not splittable for parallel readers.
Parquet compresses each column chunk independently, so you get both small files and selective reads.
pandas infers compression from the file extension (`compression="infer"`), so `to_csv("x.csv.gz")` just works.

## Worked examples

All numbers below are computed in [code/reading_and_writing_data_files.py](code/reading_and_writing_data_files.py).

### Example 1: four silent changes in a three-row CSV

The file has a ZIP code, an ISO country code, an amount with a thousands separator, and a US-style date:

```text
zip,country,amount,signup
02139,NA,"1,234.50",03/04/2024
10001,US,99.00,12/25/2024
94105,GB,"12,000.00",01/02/2024
```

With defaults, `pd.read_csv` returns `zip` as `int64` (so `02139` is now `2139`), Namibia's `NA` as missing, and `amount` and `signup` as `str`.
None of these raise.

The careful read pins every decision:

```python
pd.read_csv(
    path,
    dtype={"zip": "str", "country": "str"},
    keep_default_na=False,
    na_values=[""],
    thousands=",",
    parse_dates=["signup"],
    date_format="%m/%d/%Y",
)
```

Now `zip` keeps `"02139"`, `country` keeps `"NA"`, `amount` is `float64` with sum 13,333.50, and `signup` is `datetime64[us]` with the first date March 4, 2024.
Had the same string been parsed day-first (`%d/%m/%Y`), it would become April 3, 2024, with no error, because both readings are valid dates.

The European variant `city;temp` / `Paris;12,5` read with defaults gives a 2 x 1 frame of mangled text; with `sep=";", decimal=","` the mean temperature is 4.625.

### Example 2: the two faces of an encoding error

The text `José,São Paulo` / `Müller,Köln` is 37 bytes in Latin-1 and 41 bytes in UTF-8, because its four accented letters take one byte each in Latin-1 and two in UTF-8.

- Latin-1 bytes read as UTF-8: `UnicodeDecodeError`.
  Good: you find out.
- UTF-8 bytes read as Latin-1: no error, and the names come back as `JosÃ©` and `MÃ¼ller`.
- A file saved with a UTF-8 BOM: pandas strips it, and the first column is still `name`.

The practical rule: try UTF-8 first; if it raises, the file is almost certainly cp1252 or Latin-1; if you ever see `Ã` followed by another symbol, something decoded UTF-8 as a single-byte codec upstream.

### Example 3: flattening orders and line items

Three orders, the third with an empty `items` list and no `tier` key:

- `json_normalize(orders)` gives a 3 x 4 frame with columns `id`, `items`, `customer.name`, `customer.tier`; two tiers are `NaN` (one `null`, one missing key), and `items` is still a column of lists.
- `json_normalize(orders, record_path="items", meta=["id", ["customer", "name"]], meta_prefix="order.")` gives a 3 x 6 item table whose `order.id` values are only 1 and 2.
  Total revenue is 34.50.

Order 3 has disappeared from the item table.
If you computed "average items per order" from it, you would divide by 2, not 3.

### Example 4: one table, five formats

A 1,000,000-row table with an integer id, a timestamp, a five-level category, a float amount and a boolean was written five ways:

| Format | Size (MB) | Smaller than CSV by |
| :--- | ---: | ---: |
| CSV | 40.4 | 1.0x |
| CSV, gzip | 12.5 | 3.2x |
| Parquet, snappy | 12.4 | 3.3x |
| Parquet, zstd | 11.2 | 3.6x |
| Feather (Arrow IPC, lz4) | 17.4 | 2.3x |

Read times depend on the machine, so the example asserts only orderings, using the best of five runs:

- Reading the CSV with its types restored (`parse_dates`, a `category` dtype) is slower than letting pandas guess, because parsing timestamps from text is the expensive step.
- Parquet returns the fully typed frame faster than the typed CSV read by a wide margin: across three runs on a heavily loaded laptop the ratio ranged from about 6x to 45x, and the example asserts at least 2x.
- Reading one column of the Parquet file is faster than reading all five.
- Round trip: the CSV comes back with `ts` and `country` as `str`; Parquet returns `datetime64[us]` and `category` unchanged.

The decisive advantage is not raw speed: it is that the Parquet file carries its own schema, so every reader gets the same types without repeating the parsing rules.

> [!example] In code
> Run `python reading_and_writing_data_files.py` from the `code/` folder; it prints each size, each best-of-five read time and both round-trip dtype maps.

## Pitfalls

- **Letting `read_csv` infer identifiers.**
  ZIP codes, phone numbers, account ids and SKUs are strings that happen to contain digits; read them with `dtype="str"`, and never do arithmetic on them.
- **Trusting the default missing-value list.**
  pandas treats `NA`, `N/A`, `null`, `NaN`, `None` and the empty string, among others, as missing; pass `keep_default_na=False` with your own `na_values`, and count missing values before and after.
- **Parsing dates without a format.**
  Ambiguous day-month strings parse as valid but wrong dates; always pass `date_format` and confirm with a value whose day exceeds 12.
- **Fixing mojibake by re-encoding at random.**
  Find which step decoded with the wrong codec and fix it there; `text.encode("latin-1").decode("utf-8")` repairs a single wrong decode but raises or corrupts on text that was already correct.
- **Counting parents from a child table after `json_normalize`.**
  Parents with empty child lists vanish; count from the parent table, or left-join children onto parents.
- **Using CSV for intermediates.**
  Every round trip through CSV loses types and costs a parse; write intermediates as Parquet and keep CSV for human exchange.
- **Overwriting the raw file.**
  Save raw downloads untouched (ideally read-only, with a checksum) and derive everything else from them; see [Data Cleaning Workflow](04-Data-Cleaning-Workflow.md).
- **Reading a whole huge file to use three columns.**
  Pass `usecols=` for CSV and `columns=` plus `filters=` for Parquet, or query the file with DuckDB.

## Flashcards

#flashcards/ds/wr

Name four ways default `pd.read_csv` changes data without raising an error.
?
Drops leading zeros from numeric-looking ids, converts sentinel strings such as `NA` to missing, leaves numbers with thousands separators as text, and leaves dates as strings (or parses ambiguous ones the wrong way when asked to parse without a format).

What happens when you read Latin-1 bytes as UTF-8, and the reverse?
?
Latin-1 as UTF-8 raises `UnicodeDecodeError` because high bytes are invalid on their own.
UTF-8 as Latin-1 succeeds silently and produces mojibake such as `JosÃ©`.

Why is the ambiguous date `03/04/2024` dangerous?
?
It parses successfully as both March 4 and April 3, so a wrong format gives wrong dates with no error.
Always pass an explicit format and check a value whose day exceeds 12.

What do `record_path` and `meta` do in `pd.json_normalize`?
?
`record_path` names a nested list to explode into one row per child; `meta` copies parent fields onto each child row so the tables can be joined.

What happens to a parent whose child list is empty when you use `record_path`?
?
It produces no rows, so it disappears from the child table and parent counts derived from it are too low.

Give three reasons Parquet beats CSV for analytical storage.
?
It embeds a typed schema, compresses each column with dictionary and run-length encoding, and supports column pruning and row-group predicate pushdown.

When is Feather (Arrow IPC) preferable to Parquet?
?
For fast, short-lived interchange on one machine or between processes and languages, where read speed matters more than file size.

Why does chained assignment never work in pandas 3?
?
Copy-on-write is always on, so `df["a"][mask] = x` modifies a temporary copy; use `df.loc[mask, "a"] = x`.

What does a column named `﻿name` tell you?
?
The file starts with a UTF-8 byte-order mark that the reader did not strip; read with `encoding="utf-8-sig"`.

## Connections

- Before this: [pandas Data Model, Indexing and Selection](../03-Python-Data-Stack/03-pandas-Data-Model-Indexing-and-Selection.md) for dtypes, and [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md).
- Next: [APIs and Web Scraping](02-APIs-and-Web-Scraping.md) and [SQL for Data Scientists](03-SQL-for-Data-Scientists.md) for the other two ways data arrives, then [Data Cleaning Workflow](04-Data-Cleaning-Workflow.md).
- Related: [Dates, Times and Time Zones](07-Dates-Times-and-Time-Zones.md) for parsing timestamps, [pandas Performance and Memory](../03-Python-Data-Stack/07-pandas-Performance-and-Memory.md) for chunked reads, and [Polars, DuckDB and Arrow](../03-Python-Data-Stack/08-Polars-DuckDB-and-Arrow.md) for the Arrow memory format.
- In The-Distinguished-Engineer: [the Dremel paper chapter](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_13_Seminal_Papers_and_Case_Studies/Chapter_10_Dremel_Interactive_Analysis.md) explains the nested columnar encoding Parquet inherits, and [the compression chapter](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/Python_Zero_to_Godhood/Chapter_48_COMPRESSION_AND_ARCHIVING.md) covers gzip, bz2 and lzma.
- In The-Data-Engineer: [table formats, lakehouses and ingestion pipelines](https://github.com/shreejitverma/The-Data-Engineer) for partitioning and schema evolution at scale.
- Labs: [Introduction to Importing Data in Python](../90-Archive/04-Data-Wrangling/Introduction-to-Importing-Data-in-Python), [Streamlined Data Ingestion with pandas](../90-Archive/04-Data-Wrangling/Streamlined-Data-Ingestion-with-pandas) and [pandas Excel read and write](../90-Archive/03-Python/Pandas/4_read_write_to_excel).

## Further reading

- McKinney, *Python for Data Analysis*, 3rd edition, chapter 6: data loading, storage and file formats, by the author of pandas.
- [pandas user guide: IO tools](https://pandas.pydata.org/docs/user_guide/io.html): every `read_csv` argument, with the default missing-value list.
- [Apache Parquet documentation](https://parquet.apache.org/docs/): file layout, encodings and row-group statistics.
- Melnik et al., "Dremel: Interactive Analysis of Web-Scale Datasets", VLDB (2010): the record-shredding design behind Parquet.
- RFC 4180, "Common Format and MIME Type for Comma-Separated Values (CSV) Files" (2005).
- [Apache Arrow: Feather file format](https://arrow.apache.org/docs/python/feather.html).
