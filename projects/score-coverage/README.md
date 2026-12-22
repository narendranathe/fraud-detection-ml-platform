# Which fraud scores are still missing?

A reviewer receives 50 receipts for 50 transactions. One payment has two receipts and one has none. If the reviewer only counts messages, the report looks complete. I built a small replay to find the missing score, then made the read path handle a late arrival without waiting for a cache entry to expire.

A complete count still needs to match the original charge IDs. [See the combined review](../batch-review/) or [walk through the decisions](https://narendranathe.github.io/case-studies/payments/).

[See the portfolio](https://narendranathe.github.io/#data-platforms) · [Run history](https://github.com/narendranathe/fraud-detection-ml-platform/actions/workflows/score-coverage.yml) · [Existing Kafka consumer](../../src/data_ingestion/kafka_consumer.py)

## What the reviewer sees

| Checkpoint | Expected | Missing | What happens |
| --- | ---: | ---: | --- |
| 50 attempts, including one repeat | 50 | 1 | PostgreSQL records revision 1. A repeated lookup can use Redis. |
| The missing score arrives | 50 | 0 | Revision 2 uses a different Redis key. The first entry can stay in cache until it expires. |
| Redis is unavailable | 50 | 0 | The lookup falls back to PostgreSQL. |

## How it works

1. I start with the [prediction table](../../docker/init-db.sql) from the fraud pipeline. I load the expected transaction IDs independently. [The join](coverage.sql) checks for a missing ID or the wrong model version. An empty manifest has its own status.
2. [PostgreSQL](schema.sql) keeps a history of checks. A row lock on the batch lets separate workers assign revisions without changing another batch. Each check reads the scores in one SQL statement.
3. [The summary reader](coverage_store.py) looks up the last completed revision in PostgreSQL. Redis, a NoSQL key-value store, caches only the batch identifier, revision and counts for 60 seconds. A reader can return a consistent older revision if a concurrent check commits after the lookup. The cache is never used to authorize a release.
4. [The Snowflake SQL view](snowflake.sql) selects the most recent revision per batch with `QUALIFY`. The integration test loads the snapshots into DuckDB in reverse order to check the query. Running it on Snowflake requires a separate account and a replicated table with unique batch and revision keys.

## Run the tests

From this directory, run `python3 -m unittest -v`. The five portable fixtures use SQLite to check the join. The integration test uses PostgreSQL 16, Redis 7 and DuckDB. Use Python 3.12 and disposable services. The PostgreSQL user needs permission to create a temporary test schema in the database.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
# Set TEST_DATABASE_URL and TEST_REDIS_URL to the disposable instances.
python integration.py
```

The [workflow](../../.github/workflows/score-coverage.yml) starts both services for the test. The replay uses synthetic transactions. It exercises the storage path separately from Kafka, model inference and the [Python and Rust release checks](../score-reconciliation/). Missing IDs and model versions are only part of a release decision. The existing audit also checks conflicting receipts, freshness and approval. No test approves payments or measures financial savings.
