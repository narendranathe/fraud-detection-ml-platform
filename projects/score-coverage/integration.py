"""Run against disposable PostgreSQL and Redis services. No customer data required."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import uuid
import duckdb
import psycopg
from psycopg import sql
import redis
from coverage_store import snapshot, latest, ROOT

# Isolate each run in a new schema. Cache entries expire within a minute.
schema = "coverage_" + uuid.uuid4().hex
dsn = os.environ["TEST_DATABASE_URL"]
cache = redis.Redis.from_url(os.environ["TEST_REDIS_URL"], socket_timeout=1,
                            socket_connect_timeout=1, decode_responses=True)
batch = schema + "_daily"
wrong, empty = batch + "_model", batch + "_empty"


def connect():
    db = psycopg.connect(dsn, autocommit=True)
    db.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
    return db


def insert_score(db, transaction, model):
    db.execute("""INSERT INTO predictions
             (transaction_id,customer_id,timestamp,amount,fraud_probability,prediction,model_version)
             VALUES (%s, 'synthetic', '2026-01-01', 12.00, 0.05, 0, %s)
             ON CONFLICT (transaction_id) DO NOTHING""", (transaction, model))


def take_snapshot(_):
    with connect() as db:
        return snapshot(db, batch)


def run(db):
    db.execute((ROOT.parents[1] / "docker/init-db.sql").read_text())
    db.execute((ROOT / "schema.sql").read_text())
    for name in (batch, wrong, empty):
        db.execute("INSERT INTO report_batch VALUES (%s, 'v2')", (name,))
    with db.cursor() as cur:
        cur.executemany("INSERT INTO expected_score VALUES (%s, %s)",
                        [(batch, f"tx-{i}") for i in range(1, 51)] + [(wrong, "old")])
    insert_score(db, "old", "v1")
    for i in [*range(1, 50), 1]:
        insert_score(db, f"tx-{i}", "v2")
    assert snapshot(db, batch) == 1
    first, source = latest(db, cache, batch)
    assert (first["expected_count"], first["missing_count"], source) == (50, 1, "postgresql")
    assert latest(db, cache, batch) == (first, "redis")
    old_key = f"coverage:v1:{batch}:1"
    assert 0 < cache.ttl(old_key) <= 60
    print("PASS 50 receipt attempts, 49 distinct expected scores. Redis hit for revision 1.")
    insert_score(db, "tx-50", "v2")
    assert snapshot(db, batch) == 2
    new, source = latest(db, cache, batch)
    assert (new["revision"], new["missing_count"], source) == (2, 0, "postgresql")
    assert cache.exists(old_key) and latest(db, cache, batch) == (new, "redis")
    cache.set(f"coverage:v1:{batch}:2", "{broken", ex=60)
    assert latest(db, cache, batch) == (new, "postgresql")

    class Offline:
        def get(self, *args, **kwargs):
            raise redis.exceptions.ConnectionError("cache down")
        set = get
    assert latest(db, Offline(), batch) == (new, "postgresql")
    print("PASS late receipt, stale revision, malformed cache and simulated Redis outage.")
    snapshot(db, wrong)
    snapshot(db, empty)
    with ThreadPoolExecutor(max_workers=4) as workers:
        assert sorted(workers.map(take_snapshot, range(4))) == [3, 4, 5, 6]
    print("PASS four concurrent PostgreSQL writers assigned different revisions.")
    # Test the exact warehouse SELECT in an independent SQL engine, newest rows first.
    with duckdb.connect() as wh:
        wh.execute("""CREATE TABLE coverage_history(batch_id VARCHAR, revision BIGINT,
                   expected_count BIGINT, missing_count BIGINT, wrong_model_count BIGINT)""")
        wh.executemany("INSERT INTO coverage_history VALUES (?, ?, ?, ?, ?)",
                       db.execute("SELECT * FROM coverage_history ORDER BY revision DESC").fetchall())
        wh.execute((ROOT / "snowflake.sql").read_text())
        assert set(wh.execute("SELECT * FROM latest_score_coverage").fetchall()) == {
            (batch, 6, 50, 0, 0, "COVERED"),
            (wrong, 1, 1, 0, 1, "INCOMPLETE"),
            (empty, 1, 0, 0, 0, "EMPTY")}
    print("PASS Snowflake view logic in DuckDB. No Snowflake account used.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            with connect() as connection:
                run(connection)
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
