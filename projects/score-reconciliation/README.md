# Matching fraud scores to the right transactions

[Portfolio](https://narendranathe.github.io/#rust) · [Case study](https://narendranathe.github.io/case-studies/#rust) · [Break the Rust rule](https://narendranathe.github.io/lab/#rust) · [30-second MP4](https://narendranathe.github.io/static/demos/rust.mp4) · [Run output](example.json)

A late score can clear the risk review while a shop is still owed money. [See the combined review](../batch-review/) or [walk through the decisions](https://narendranathe.github.io/case-studies/payments/).

I sent 50 sample transactions through a test batch and counted 50 receipts. One transaction had two receipts. Another had none. A reviewer looking only at the count would have missed the gap.

I matched receipts by transaction ID, checked the model version and the age of the oldest score, then looked for reviewer approval. I implemented the release rule in Python and Rust so I could compare their decisions on identical inputs. The rule decides whether a report is complete. It has no authority to approve a payment.

## Run it

From the repository root with Python 3.11 or newer. No external packages, Kafka cluster, database login or network access are needed. The optional Rust comparison uses `rustc`.

```sh
cd projects/score-reconciliation
python3 reconcile.py
python3 reconcile.py --verify-rust
python3 -B -m unittest -v
```

## One batch to investigate

The first batch contains 50 expected IDs. I deliberately replaced the last receipt with a copy of the first. The raw count matches. Transaction `TXN_0000088946` has no score. The audit returns **HOLD** and names the missing ID. A replay with all 50 original IDs plus an exact retry returns **READY**.

| Replay of the existing 4,500 synthetic transactions | Outcome |
| --- | --- |
| 1. Duplicate hides a missing ID | Hold and recover the missing receipt |
| 2. Oldest score exceeds 15 minutes by one microsecond | Hold for a fresh result |
| 3. No reviewer approval | Hold for review |
| 4. Receipt from another model version | Hold and replay the correct model |
| 5. Exact retry, all expected IDs present | Ready |
| 6–90. Complete, fresh and approved | Ready |

**86 ready, 4 held.** These are injected tests. The [source file](../../data/raw/streaming_transactions.jsonl) supplies IDs and ordering. The demo creates receipt timestamps, fixed labels and approval flags. It measures release logic. Fraud detection accuracy needs a separate evaluation.

## How it fits the existing pipeline

The [Kafka consumer](../../src/data_ingestion/kafka_consumer.py) sends up to 50 events to the scoring API. The [PostgreSQL schema](../../docker/init-db.sql) has a unique transaction key. The audit independently checks a batch export, so a missing response cannot hide behind that uniqueness constraint.

```mermaid
flowchart TD
  M[Expected transaction IDs] --> S[SQLite reconciliation]
  R[Prediction receipts] --> S
  S --> F[Age, completeness and approval]
  F --> P[Python reference]
  F --> T[Rust candidate]
  P --> C{Checkpoints equal?}
  T --> C
  C -->|No| B[Block migration]
  C -->|Yes| A[Report ready or hold]
```

[SQL](audit.sql) ignores exact retries and detects conflicts, missing or extra IDs and an unexpected model version. [Python](reconcile.py) rejects empty manifests, duplicate expected IDs, missing clock offsets and future receipts. [Rust](policy.rs) implements the final rule over those facts. The [comparison runner](verify.rs) checks each condition and the decision against Python. It never writes to an external system.

## Run your own batch

```sh
python3 reconcile.py --events manifest.jsonl --receipts receipts.jsonl \
  --as-of 2026-01-01T12:15:00Z --version v1 --approved
```

Remove `--approved` to see an approval hold. The flag represents an approval already recorded elsewhere. A live integration would read it from a trusted review system. The [manifest](manifest.jsonl) contains one transaction ID per line. Each [receipt](receipts.jsonl) needs its transaction ID, an offset-aware creation timestamp, the model version and a binary prediction. Export only those fields. The output can include up to five missing IDs, so keep private runs local.

Single-batch exit codes are `0` for ready, `2` for hold and `1` for a failed audit. Invalid command arguments also cause the argument parser to exit with `2`. A successful demo exits with `0` even though some test batches are expected to be held.

## Why compare intermediate results?

The browser shows a five-score version of the rule. The command line runs the same 372 boundary cases and also checks 90 batches of 50. A strict cutoff changes 12 freshness checks and one final decision. Skipping approval changes 186 paths and 16 decisions. The corrected Rust version agrees with the Python policy throughout. SQL remains shared, so its correctness is tested separately in [the audit tests](test_reconcile.py).

[Anthropic’s migration technique](https://www.anthropic.com/research/migrating-api-to-rust) · [Return to the scoring platform](../../README.md)
