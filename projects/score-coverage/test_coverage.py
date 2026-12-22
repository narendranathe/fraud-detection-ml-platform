"""Run the actual aggregation with a tiny portable fixture, without services."""
import sqlite3
import unittest
from coverage_store import QUERY, status


class BatchCoverage(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE report_batch(batch_id TEXT PRIMARY KEY, required_model TEXT NOT NULL);
            CREATE TABLE expected_score(batch_id TEXT, transaction_id TEXT, PRIMARY KEY(batch_id, transaction_id));
            CREATE TABLE predictions(transaction_id TEXT PRIMARY KEY, model_version TEXT NOT NULL);
            INSERT INTO report_batch VALUES ('monday','v2'), ('tuesday','v2');
            INSERT INTO expected_score VALUES ('monday','a'), ('monday','b');
        """)

    def measure(self, batch="monday"):
        _, *counts = self.db.execute(QUERY.replace('%s', '?'), (batch,)).fetchone()
        return tuple(counts), status(*counts)

    def test_empty_manifest(self):
        self.assertEqual(self.measure('tuesday'), ((0, 0, 0), "EMPTY"))

    def test_unrelated_score_cannot_fill_gap(self):
        self.db.executescript("INSERT INTO predictions VALUES ('a','v2'), ('c','v2');")
        self.assertEqual(self.measure(), ((2, 1, 0), "INCOMPLETE"))

    def test_wrong_version(self):
        self.db.executescript("INSERT INTO predictions VALUES ('a','v2'), ('b','v1');")
        self.assertEqual(self.measure(), ((2, 0, 1), "INCOMPLETE"))

    def test_duplicate_manifest(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("INSERT INTO expected_score VALUES ('monday','a')")

    def test_replay_then_late_score(self):
        for item in "aab":
            self.db.execute("INSERT INTO predictions VALUES (?, 'v2') ON CONFLICT DO NOTHING", (item,))
        self.assertEqual(self.measure(), ((2, 0, 0), "COVERED"))
