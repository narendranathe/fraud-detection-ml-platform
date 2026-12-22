"""Read-only summaries for analysts. An actual release still requires a live audit."""
from pathlib import Path
from json import dumps, loads

ROOT = Path(__file__).resolve().parent
QUERY = (ROOT / "coverage.sql").read_text()
COLUMNS = ("batch_id", "revision", "expected_count", "missing_count", "wrong_model_count")


def snapshot(db, batch_id):
    """Serialize writers per batch under PostgreSQL READ COMMITTED."""
    with db.transaction():
        if not db.execute("SELECT 1 FROM report_batch WHERE batch_id = %s FOR UPDATE",
                          (batch_id,)).fetchone():
            raise KeyError(batch_id)
        revision = db.execute(
            "SELECT COALESCE(MAX(revision), 0) + 1 FROM coverage_history WHERE batch_id = %s",
            (batch_id,)).fetchone()[0]
        _, expected, missing, wrong = db.execute(QUERY, (batch_id,)).fetchone()
        db.execute("INSERT INTO coverage_history VALUES (%s,%s,%s,%s,%s)",
                   (batch_id, revision, expected, missing, wrong))
        return revision


def status(expected, missing, wrong):
    if expected == 0:
        return "EMPTY"
    return "INCOMPLETE" if missing or wrong else "COVERED"


def latest(db, cache, batch_id):
    """Read a consistent revision. Redis is a short-lived copy, never a release gate."""
    from redis.exceptions import RedisError
    row = db.execute("SELECT MAX(revision) FROM coverage_history WHERE batch_id = %s",
                     (batch_id,)).fetchone()
    if not row or row[0] is None:
        raise KeyError(batch_id)
    revision = row[0]
    key = f"coverage:v1:{batch_id}:{revision}"
    try:
        cached = cache.get(key)
        if cached:
            data = loads(cached)
            if (isinstance(data, dict) and data.get("batch_id") == batch_id
                    and data.get("revision") == revision
                    and all(type(data.get(k)) is int and data[k] >= 0 for k in COLUMNS[2:])
                    and data["missing_count"] + data["wrong_model_count"] <= data["expected_count"]):
                return {k: data[k] for k in COLUMNS}, "redis"
    except (RedisError, ValueError):
        pass
    row = db.execute("""SELECT batch_id, revision, expected_count, missing_count, wrong_model_count
                        FROM coverage_history WHERE batch_id = %s AND revision = %s""",
                     (batch_id, revision)).fetchone()
    if row is None:
        raise KeyError((batch_id, revision))
    data = dict(zip(COLUMNS, row))
    try:
        cache.set(key, dumps(data), ex=60)
    except RedisError:
        pass
    return data, "postgresql"
