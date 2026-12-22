# One balanced payout, two unresolved questions

[Step through all five snapshots](https://narendranathe.github.io/case-studies/payments/) · [Adjust the cost model](https://narendranathe.github.io/case-studies/payments/#estimate) · [Inspect the 11-test run](https://github.com/narendranathe/fraud-detection-ml-platform/actions/runs/51135419545)

Harbor expected $960 and received $820. The processor paid the right $1,500 in total. At the same time, the fraud team received two scoring receipts for two charges. I wanted to know whether the people closing the books could trust either count.

I extended [Fraud Detection ML Platform](../../) with a read-only review of a **synthetic reporting batch**. I connected [score coverage](../score-coverage/), [receipt reconciliation](../score-reconciliation/) and [merchant settlement](../settlement-control/) using a batch identifier and the original charge IDs. The processor event ID for a charge must equal the manifest transaction ID in this exercise. A real processor might require a separate mapping.

[Implementation](review.py) · [Tests](test_review.py) · [Saved replay](example.json) · [Timings](benchmark.json) · [Run history](https://github.com/narendranathe/fraud-detection-ml-platform/actions/workflows/batch-review.yml)

At ExponentHR, one missing fix led me to compare the full list of active loads with the maintenance schedule. Fifteen databases had been left out. Here I applied the same idea to invented payments. The reviewer needs an independent list of orders to spot what never arrived. [Related work](https://narendranathe.github.io/#maintenance-recovery)

## What I wanted the reviewer to see

| Independent snapshot | Matching IDs | Harbor short | Review decision |
| --- | ---: | ---: | --- |
| C-18 arrives twice and C-27 is missing | 1 of 2 | $140 | Investigate two exceptions |
| C-27 arrives late | 2 of 2 | $140 | Hand the remaining discrepancy to payments |
| Corrected processor export | 2 of 2 | $0 | Records match |
| Same amounts, approval absent | 2 of 2 | $0 | Wait for sign-off |
| One payout has conflicting versions | 2 of 2 | Unknown | Quarantine the export |

The $140 surplus at Birch is the other side of Harbor’s $140 shortage. Adding them would overstate the misallocation. The corrected snapshot replaces an input for replay. The program cannot move money, classify fraud risk or approve a payout.

## How the handoff works

```mermaid
flowchart TD
  A[Independent charge manifest] --> C[Coverage SQL]
  B[Score receipts] --> C
  A --> D[Receipt audit]
  B --> D
  A --> E[Charge identity check]
  F[Processor export] --> E
  F --> G[Merchant and currency audit]
  C --> H{All checks agree?}
  D --> H
  E --> H
  G --> H
  H -->|No| I[Route exceptions]
  H -->|Yes| J[Matched report]
```

- **An independent list of orders.** Building expectations from the receipts would hide the very record I want to find. Even a balanced processor export and a complete model run can refer to different charge IDs. I compare ID, merchant, currency and cents across the two sources.
- **Python and SQLite.** A closed batch makes it possible to replay locally without a broker. Python validates the input and preserves each reason for review. SQL compares every ID, checks the model version and groups amounts in integer cents. Exact retries count once. Conflicting versions stop the relevant check.
- **Separate storage from authority.** The [PostgreSQL and Redis integration](../score-coverage/integration.py) serializes revisions per batch and caches a summary for readers. This portable replay runs the same coverage SQL against SQLite. It also reads the raw receipts because a first-write-wins summary can mask a conflict. Neither the cache nor a row count can override the audit.
- **Keep an operator in the loop.** The sample requires an explicit approval flag and a 15-minute freshness check. The threshold is a fixture. The [Rust parity test](../score-reconciliation/verify.rs) covers the separate score policy. This combined replay uses its Python implementation.

## Run from the repository root

Python 3.11 or newer is sufficient. No services or credentials are needed.

```sh
cd projects/batch-review
python3 -B -m unittest -v
python3 -B review.py | diff -u example.json -
python3 -B measure.py
```

The replay is deterministic. Timings vary. [The benchmark](measure.py) builds one charge, one receipt and one payout per merchant. It runs one warm-up and three measured trials at each size. It includes the in-memory table setup, validation, all three checks and report construction. It excludes generating inputs, network traffic, writing durable records and staff time.

| Charges | Settlement events | Median elapsed | Median process CPU |
| ---: | ---: | ---: | ---: |
| 100 | 200 | 4.126 ms | 4.128 ms |
| 1,000 | 2,000 | 23.916 ms | 23.919 ms |
| 10,000 | 20,000 | 190.982 ms | 190.961 ms |

For 10,000-charge batches, estimated CPU hours = batches × 190.961 ÷ 3,600,000. Multiply by an assumed CPU-hour rate for a compute-only scenario. For shared machines, minimum billing units and idle time may dominate that estimate. No customer savings were measured.

At this size I’d first measure time spent reopening cases. The CPU estimate is tiny next to even one manual investigation. I’d track review minutes and false holds before adding infrastructure.

## What would change in production

Start with a closed-batch contract from the processor and a signed-off list of expected orders. Persist the raw versions and review results under a batch revision. Reject incomplete exports, require an authenticated approval tied to that revision, and reopen a corrected batch as a new version. Compare against bank confirmations separately. A missing entire feed and two offsetting errors within one merchant are outside this check.

[Stripe’s payout reconciliation report](https://docs.stripe.com/reports/payout-reconciliation) provides a public example of line-item reporting. Its [idempotency documentation](https://docs.stripe.com/api/idempotent_requests) describes how a request key and its inputs relate. Here I apply the same question to event replay with a local ID comparison. There is no Stripe connection or customer data.
