"""Read-only reconciliation of a closed, synthetic reporting batch. Python 3.11+."""
from contextlib import closing
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sqlite3

PROJECTS = Path(__file__).resolve().parents[1]


def load(name, path):
    # Two independent examples have the same file name and live in hyphenated folders.
    spec = spec_from_file_location(name, PROJECTS / path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scores = load("scores", "score-reconciliation/reconcile.py")
coverage = load("coverage", "score-coverage/coverage_store.py")
settlements = load("settlements", "settlement-control/reconcile.py")

# An independent order manifest catches charges missing from the processor export.
ORDERS = [
    {"transaction_id": "C-18", "merchant": "Harbor", "currency": "USD", "cents": 105000},
    {"transaction_id": "C-27", "merchant": "Birch", "currency": "USD", "cents": 56000},
]
BATCH = "B-071"
MODEL = "demo-1"
AS_OF = "2026-01-01T12:15:00Z"


def check_coverage(batch, orders, receipts, model):
    """Run the real coverage query in memory, keeping the first receipt per ID."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE TABLE report_batch(batch_id TEXT PRIMARY KEY, required_model TEXT NOT NULL);
            CREATE TABLE expected_score(batch_id TEXT, transaction_id TEXT, PRIMARY KEY(batch_id,transaction_id));
            CREATE TABLE predictions(transaction_id TEXT PRIMARY KEY, model_version TEXT NOT NULL);
        """)
        db.execute("INSERT INTO report_batch VALUES (?,?)", (batch, model))
        db.executemany("INSERT INTO expected_score VALUES (?,?)",
                       ((batch, o["transaction_id"]) for o in orders))
        db.executemany("INSERT INTO predictions VALUES (?,?) ON CONFLICT DO NOTHING",
                       ((r["transaction_id"], r["model_version"]) for r in receipts))
        _, expected, missing, wrong = db.execute(coverage.QUERY.replace("%s", "?"), (batch,)).fetchone()
    return {"state": coverage.status(expected, missing, wrong), "expected": expected,
            "matched": expected - missing - wrong, "missing": missing, "wrong_model": wrong}


def review(orders, receipts, events, *, approved=False, now=AS_OF, model=MODEL, batch=BATCH):
    """Review a single batch snapshot. Never approve a payment or infer fraud risk."""
    policy = scores.audit(orders, receipts, now, model, approved=approved)
    seen = check_coverage(batch, orders, receipts, model)
    allocation = settlements.audit(events)
    if not batch.strip() or any(e["batch"] != batch for e in events):
        raise ValueError("Expected one declared settlement batch")
    if any(type(o["cents"]) is not int or o["cents"] <= 0 for o in orders):
        raise ValueError("Invalid manifest charge")
    expected = {(o["transaction_id"], o["merchant"], o["currency"], o["cents"]) for o in orders}
    observed = {(e["id"], e["merchant"], e["currency"], e["cents"]) for e in events
                if e["kind"] == "charge"}
    # Never let totals, a cached count or two independent success flags substitute for identity.
    exceptions = list(policy["reasons"])
    if seen["state"] != "COVERED" and not exceptions:
        exceptions.append("coverage")
    if expected != observed:
        exceptions.append("charge_manifest")
    if allocation["status"] == "quarantine":
        exceptions.append("event_conflict")
    elif allocation["status"] != "clear":
        exceptions.append("merchant_allocation")
    return {"batch": batch, "decision": "REVIEW" if exceptions else "MATCHED",
            "exceptions": exceptions, "coverage": seen, "audit": policy,
            "allocation": allocation}


def receipts():
    return [dict(transaction_id=o["transaction_id"], model_version=MODEL,
                 prediction=0, created_at="2026-01-01T12:10:00Z") for o in ORDERS]


def scenarios():
    events = settlements.build_cases()
    first, second = receipts()
    repeated = [first, first.copy()]
    late = repeated + [dict(second, created_at="2026-01-01T12:14:00Z")]
    # Each case is its own complete snapshot. Never append a mutation to a paid ledger.
    return {
        "duplicate": review(ORDERS, repeated, events["offset"], approved=True),
        "late": review(ORDERS, late, events["offset"], approved=True),
        "corrected": review(ORDERS, late, events["clear"], approved=True),
        "unapproved": review(ORDERS, late, events["clear"], approved=False),
        "conflict": review(ORDERS, late, events["conflict"], approved=True),
    }


if __name__ == "__main__":
    print(json.dumps(scenarios(), indent=2))
