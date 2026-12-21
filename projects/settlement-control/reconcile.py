"""Batch settlement control. Amounts are positive integer cents. Keys never cross currencies."""
import json
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parent
SQL = (ROOT/"audit.sql").read_text()
KINDS = {"charge", "refund", "fee", "payout"}

def audit(events):
    seen, bad = {}, set()
    if not events: raise ValueError("No events to reconcile")
    for e in events:
        if (set(e) != {"id","batch","merchant","currency","kind","cents"}
                or not all(type(e[k]) is str and 0 < len(e[k]) <= 70 for k in e if k!="cents")
                or e["kind"] not in KINDS or e["currency"] not in {"USD","EUR"}
                or type(e["cents"]) is not int or not 0 < e["cents"] <= 10**11):
            raise ValueError("Invalid settlement event")
        old = seen.setdefault(e["id"], e)
        if old != e:
            bad.add(e["id"])
    if bad:
        return {"status":"quarantine","conflicts":sorted(bad),"rows":[]}
    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE events(id TEXT PRIMARY KEY,batch TEXT,merchant TEXT,currency TEXT,kind TEXT,cents INTEGER)")
        db.executemany("INSERT INTO events VALUES(:id,:batch,:merchant,:currency,:kind,:cents)", seen.values())
        rows = [dict(row) for row in db.execute(SQL)]
    groups = {}
    for row in rows:
        key = row["batch"]+"/"+row["currency"]
        total = groups.setdefault(key,dict(expected=0,paid=0,short=0,excess=0))
        for col in total:
            total[col] += row[col]
    return dict(status="review" if any(r["short"] or r["excess"] for r in rows) else "clear",
                retries=len(events)-len(seen), groups=groups, rows=rows)

def build_cases():
    def row(uid,merchant,kind,cents,currency="USD"):
        return dict(id=uid,batch="B-071",merchant=merchant,currency=currency,kind=kind,cents=cents)
    charges = [row("C-18","Harbor","charge",105000),row("R-44","Harbor","refund",6000),
               row("F-03","Harbor","fee",3000),row("C-27","Birch","charge",56000),
               row("F-04","Birch","fee",2000)]
    correct = [row("P-01","Harbor","payout",96000),row("P-02","Birch","payout",54000)]
    return {"offset":charges+[row("P-01","Harbor","payout",82000),row("P-02","Birch","payout",68000)],
            "retry":charges+correct+[correct[0]],"conflict":charges+correct+[dict(correct[0],cents=82000)],
            "currency":charges+[correct[0],dict(correct[1],currency="EUR")],"clear":charges+correct}

def bench():
    report=[]
    for n in (1000, 10000, 50000):
        events=[dict(id=str(i)+k,batch="daily",merchant=f"M{i}",currency="USD",kind=k,cents=1000)
                for i in range(n) for k in ("charge","payout")]
        elapsed=[]
        for _ in range(3):
            start=time.perf_counter()
            out=audit(events)
            elapsed.append(round((time.perf_counter()-start)*1000,2))
            assert out["status"]=="clear" and len(out["rows"])==n
        report.append(dict(rows=len(events), merchants=n, milliseconds=elapsed))
    return report

if __name__=="__main__":
    if "--export" in sys.argv:
        cases={k:dict(events=v,result=audit(v)) for k,v in build_cases().items()}
        (ROOT/"cases.json").write_text(json.dumps(cases,indent=2)+"\n")
    elif "--bench" in sys.argv:
        print(json.dumps(bench(),indent=2))
    else:
        events=json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv)>1 else build_cases()["offset"]
        print(json.dumps(audit(events),indent=2))
