# Settlement Control

Harbor’s deposit came to $820. The shop was owed $960. Birch received $680 instead of $540. Add the two deposits together and you get exactly the $1,500 the processor was supposed to pay.

The right payment total can still refer to the wrong charge. [See the combined review](../batch-review/) or [walk through the decisions](https://narendranathe.github.io/case-studies/payments/).

I made up these two shops to show what gets lost when you check only the total. Try correcting the deposits, then replay an event with a different amount. The first change should let the team close the batch. The second should send them back to the processor’s records.

[Run the audit](https://financial-data-lab.narendranath9.chatgpt.site/?view=settlement) · [Inspect JSON](https://financial-data-lab.narendranath9.chatgpt.site/api/settlement?case=offset) · [CI](https://github.com/narendranathe/fraud-detection-ml-platform/actions/workflows/settlement.yml)

[![Settlement Control demo frame](https://narendranathe.github.io/static/demos/settlement.webp)](https://narendranathe.github.io/static/demos/settlement.mp4)

[22-second recording](https://narendranathe.github.io/static/demos/settlement.mp4) · [Case study](https://narendranathe.github.io/case-studies/#settlement) · [Portfolio](https://narendranathe.github.io/)

## Decision and ownership

| Signal | Decision | Owner and evidence |
| --- | --- | --- |
| Shortfall or overpayment | Review the batch | Payments operations compares merchant references with processor payout IDs |
| Same ID, different amount | Quarantine the input | Ingestion owner requests the original signed export before replay |
| Identical retry | Count once | Record the retry count in the batch audit |
| Complete match | Clear this check | Finance still verifies bank settlement and chargebacks separately |

The single $140 mismatch is counted once. The fixtures simulate a processor export. No customer funds, savings or recoveries are claimed.

## Architecture

```mermaid
flowchart TD
  A[Processor export] --> B[Validate units and event IDs]
  B -->|Conflict| Q[Quarantine batch]
  B -->|Unique events| C[SQLite ledger]
  C --> D[Net by batch, currency and merchant]
  D --> E[Exceptions for review]
  D --> F[Totals by currency]
  C --> G[Reviewed fixture export]
  G --> H[Read-only web replay]
  H --> I[CI compares output with SQL]
  E --> I
```

Run locally with Python 3.11+ and Node 22.13+ from this directory.

```sh
python3 reconcile.py
python3 -m unittest -v
python3 reconcile.py --export
node parity.mjs
python3 reconcile.py --bench
```

For a private local batch run `python3 reconcile.py events.json` with an array shaped like the events in [cases.json](cases.json). Never commit real transactions. The public API accepts just five scenario names. It recomputes the selected case with [replay.mjs](replay.mjs). [audit.sql](audit.sql) is the independent reference implementation.

## Operating envelope

[Measured timings](benchmark.json) include validation, deduplication, in-memory SQLite and output construction on one development runner. Three runs of 100,000 synthetic events across 50,000 merchants took 577–1,195 ms. Fixture generation, network, persistence and external processor calls are excluded. The web route serves small examples only.

A batch is a complete closed settlement window with positive integer minor units in USD or EUR. Event IDs must be unique across the source. A missing entire batch, offsetting errors within one merchant, unknown FX, bank confirmation and payout authorization require separate controls. For sustained ingestion, persist unique processor IDs, partition by closed batch and currency, check source control totals and route late items through a versioned replay. Keep the original input and evidence when reopening a batch. No endpoint moves money.
