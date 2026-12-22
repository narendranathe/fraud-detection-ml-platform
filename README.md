# Payment reconciliation and fraud scoring

Imagine running a shop, checking your deposit and finding $140 missing. The processor checks the total for the day and says every dollar went out. Both of you can be right.

I’m [Narendranath Edara](https://narendranathe.github.io/), a data engineer at ExponentHR. I built these independent examples with simulated payments to find out which checks would catch that kind of mistake before someone had to call support.

## [Start with the combined payment review](projects/batch-review/)

I connected the three checks below using an independent list of orders. Let the missing score arrive. Harbor is still short $140. The replay shows what the risk team can close and what the payments team still needs to investigate.

[Try five inputs](https://narendranathe.github.io/case-studies/payments/) · [Trace the architecture](projects/batch-review/#how-the-handoff-works) · [Run the tests](projects/batch-review/test_review.py) · [Estimate compute cost](https://narendranathe.github.io/case-studies/payments/#estimate)

| Project | Implementation | Tests | GitHub Actions |
| --- | --- | --- | --- |
| [Fraud Score Coverage](projects/score-coverage/) | [PostgreSQL query](projects/score-coverage/coverage.sql) · [Redis lookup](projects/score-coverage/coverage_store.py) | [Late scores and cache outages](projects/score-coverage/integration.py) | [Run](https://github.com/narendranathe/fraud-detection-ml-platform/actions/runs/50949722247) |
| [Settlement Control](projects/settlement-control/) | [Merchant audit](projects/settlement-control/audit.sql) · [Replay](projects/settlement-control/reconcile.py) | [Retries and shortfalls](projects/settlement-control/test_reconcile.py) | [Run](https://github.com/narendranathe/fraud-detection-ml-platform/actions/runs/50922297304) |
| [Fraud Score Reconciliation](projects/score-reconciliation/) | [Python](projects/score-reconciliation/reconcile.py) · [Rust](projects/score-reconciliation/policy.rs) | [Release decisions](projects/score-reconciliation/test_reconcile.py) | [Run](https://github.com/narendranathe/fraud-detection-ml-platform/actions/runs/50922297187) |

## [Settlement Control](projects/settlement-control/)

Harbor and Birch are two shops in my example. The processor paid out the full $1,500, but Birch got $140 that belonged to Harbor. You can follow the charges, fees and refunds for each shop and try sending a payment twice. I checked all five scenarios independently in SQL and JavaScript.

[Try the audit](https://financial-data-lab.narendranath9.chatgpt.site/?view=settlement) · [Architecture and tests](projects/settlement-control/) · [SQL](projects/settlement-control/audit.sql)

## Fraud scoring with Kafka and PostgreSQL

A consumer can score the same transaction twice after a restart. I built this project to see which part of the pipeline should handle the retry, how to measure the backlog and what happens if a prediction never reaches the database.

[Design notes](https://narendranathe.github.io/fraud-detection.html) · [Consumer](src/data_ingestion/kafka_consumer.py) · [Batch tests](tests/test_consumer.py) · [Database schema](docker/init-db.sql)

## [Tracking late scores in PostgreSQL and Redis](projects/score-coverage/)

How quickly can a reviewer see that a missing score has arrived? I joined expected transaction IDs to predictions in PostgreSQL and cached each revision’s counts in Redis. Once the last score arrived, the next lookup showed zero missing even though the earlier result was still in the cache.

[Replay the three cases](https://narendranathe.github.io/#data-platforms) · [SQL check](projects/score-coverage/coverage.sql) · [PostgreSQL 16 and Redis 7 test run](https://github.com/narendranathe/fraud-detection-ml-platform/actions/runs/50949722247) · [Snowflake SQL view tested in DuckDB](projects/score-coverage/snowflake.sql)

## [Did every transaction get a score?](projects/score-reconciliation/)

In one batch, 50 transactions produced 50 receipts. One transaction appeared twice, leaving another without a score. Matching IDs in SQL caught the gap. I replayed 4,500 events in 90 batches to check that a Rust implementation made the same decisions as the Python original.

Run `python3 projects/score-reconciliation/reconcile.py` from the repository root with Python 3.11+.

[Project and tests](projects/score-reconciliation/) · [Example output](projects/score-reconciliation/example.json) · [Portfolio case study](https://narendranathe.github.io/case-studies/#rust) · [Interactive demo](https://narendranathe.github.io/lab/#rust) · [Watch MP4](https://narendranathe.github.io/static/demos/rust.mp4)

## Follow a transaction

1. The [generator](data/generate_synthetic_data.py) creates 100,000 synthetic transactions. It samples 30% of the held-out 15% for the streaming file, giving 4,500 events per pass.
2. The [producer](src/data_ingestion/kafka_producer.py) publishes to `transactions`, keyed by customer ID. It loops over that file with a target of 100 events per second.
3. The consumer sends up to 50 events at a time to the [FastAPI batch endpoint](src/api/main.py). It matches predictions back to transaction IDs and writes them in bulk using a PostgreSQL connection pool.
4. The database enforces a unique transaction ID. A repeated ID leaves the first prediction in place.

## What replay protects

| Situation | Current behavior |
| --- | --- |
| The same transaction arrives twice | The second insert does nothing. |
| A new model scores an old transaction | The original row wins. Keeping both scores would require a key that includes the model version. |
| The offset advances before a database write fails | A prediction can be lost. Kafka auto-commit and the database commit happen independently. |
| The model is missing | The API can return a rule-based demo prediction. Check `model_loaded` on `/health` before interpreting results. |

My next reliability test would stop a consumer on either side of a database commit, restart it and reconcile source IDs with stored predictions. I would commit offsets only after accounting for every record in each partition.

## Why I changed the consumer

An earlier local run produced 2,082 predictions in roughly 75 minutes, about half a prediction per second. A fast response to one scoring request hid the cost of serial HTTP calls and database connections. I changed the consumer to reuse connections, batch inference and insert multiple rows at once.

[Earlier Grafana run](<grafana dashboard picture.jpg>) · [API response in demo mode](image.png) · [Prometheus snapshot](<monitoring/prometheus latency_seconds_sum[5m] dashboard.jpg>)

The screenshots predate the batching change. To measure the new path, compare consumer lag, committed unique IDs per second and elapsed time from publish to commit. The producer target and the consumer’s attempted insert count both overstate throughput when events repeat.

## Run a local demonstration

Use Python 3.11 and Docker Compose from the repository root. The demonstration can run without a trained model.

```bash
python -m pip install -r requirements.txt pytest
python -m pytest tests/test_consumer.py tests/test_threshold.py
docker compose -f docker/docker-compose.yml up -d zookeeper kafka postgres
mkdir -p data/raw logs
python data/generate_synthetic_data.py
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, check the API and start the consumer. The consumer tests mock the external services.

```bash
curl http://127.0.0.1:8000/health
python -m src.data_ingestion.kafka_consumer
```

In a third terminal, start the producer. On a fresh broker, allow time for topic creation and consumer assignment. The consumer starts at the latest offset and the producer repeats the sample.

```bash
python -m src.data_ingestion.kafka_producer
```

Inspect committed predictions after a pass. Counts should agree because the schema enforces uniqueness. This comparison alone cannot detect a missing input.

```bash
docker exec fraud-postgres psql -U fraud_user -d fraud_detection \
  -c "SELECT COUNT(*), COUNT(DISTINCT transaction_id) FROM predictions;"
```

Stop the Python processes with Ctrl+C, then stop the local services with `docker compose -f docker/docker-compose.yml stop`.

## Model and measurement

The [training code](src/models/train.py) uses LightGBM and saves a [cost-weighted threshold](src/utils/threshold.py). The API looks for `artifacts/models/fraud_detector_model.pkl` and `threshold.json` in the same directory. Training is a separate workflow. The [feature job](src/feature_engineering/batch_features.py) expects `data/raw/transactions.csv`, while the generator writes split files. Align the input and preserve a held-out set before training.

The synthetic labels let me test pipeline behavior. Measuring fraud detection quality would require representative transaction data and independently verified outcomes.

## License

MIT
