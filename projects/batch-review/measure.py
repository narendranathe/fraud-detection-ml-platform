"""Time three local audits of each synthetic batch size after a warm-up."""
import json
import platform
import sqlite3
from statistics import median
from time import perf_counter_ns, process_time_ns
from review import review, BATCH, MODEL


def measure(size):
    orders, scores, events = [], [], []
    for i in range(size):
        txn, merchant = f"order-{i}", f"shop-{i}"
        order = dict(merchant=merchant, currency="USD", cents=1000)
        orders.append(dict(order, transaction_id=txn))
        scores.append(dict(transaction_id=txn, prediction=0, model_version=MODEL,
                           created_at="2026-01-01T12:14:00Z"))
        events.append(dict(order, batch=BATCH, kind="charge", id=txn))
        events.append(dict(order, batch=BATCH, kind="payout", id=f"pay-{i}"))
    timings = []
    for i in range(4):
        t0, cpu0 = perf_counter_ns(), process_time_ns()
        report = review(orders, scores, events, approved=True)
        wall, cpu = perf_counter_ns()-t0, process_time_ns()-cpu0
        if (report["decision"] != "MATCHED" or report["coverage"]["matched"] != size
                or len(report["allocation"]["rows"]) != size):
            raise RuntimeError("Invalid replay result")
        if i:
            timings.append({"wall_ms":round(wall/1e6,3), "cpu_ms":round(cpu/1e6,3)})
        del report
    return {"orders":size, "merchants":size, "receipts":size, "events":2*size,
            "trials":timings,"median_wall_ms":median(t["wall_ms"] for t in timings),
            "median_cpu_ms":median(t["cpu_ms"] for t in timings)}


if __name__ == "__main__":
    print(json.dumps({"python":platform.python_version(), "sqlite":sqlite3.sqlite_version,
        "arch":platform.machine(), "warmups":1, "network":False,
        "samples":[measure(n) for n in (100,1000,10000)]}, indent=2))
