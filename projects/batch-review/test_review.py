import json
from pathlib import Path
import unittest
from review import ORDERS, receipts, review, scenarios, settlements


class CloseTests(unittest.TestCase):
    def setUp(self):
        self.events = settlements.build_cases()["clear"]
        self.rows = receipts()

    def run_review(self, **kwargs):
        return review(ORDERS, self.rows, self.events, approved=True, **kwargs)

    def test_trace(self):
        out = scenarios()
        self.assertEqual(out["duplicate"]["audit"]["received"], 2)
        self.assertEqual(out["duplicate"]["coverage"]["matched"], 1)
        self.assertEqual(out["duplicate"]["exceptions"], ["missing", "merchant_allocation"])
        self.assertEqual(out["late"]["exceptions"], ["merchant_allocation"])
        amounts = out["late"]["allocation"]["groups"]["B-071/USD"]
        self.assertEqual(amounts, {"expected":150000, "paid":150000, "short":14000, "excess":14000})
        self.assertEqual(out["corrected"]["decision"], "MATCHED")
        self.assertEqual(out["corrected"]["audit"]["duplicate_replays"], 1)
        self.assertEqual(out["unapproved"]["exceptions"], ["approval_required"])
        self.assertEqual(out["conflict"]["allocation"]["rows"], [])
        self.assertEqual(out["conflict"]["exceptions"], ["event_conflict"])

    def test_independent_manifest_catches_balanced_but_wrong_transaction(self):
        self.events[0]["id"] = "other"
        out = self.run_review()
        self.assertEqual(out["allocation"]["status"], "clear")
        self.assertEqual(out["audit"]["decision"], "READY")
        self.assertEqual(out["exceptions"], ["charge_manifest"])

    def test_unexpected_charge_and_payout_pair(self):
        self.events.extend([dict(self.events[0],id="third",merchant="Extra",kind="charge"),
                            dict(self.events[0],id="pay",merchant="Extra",kind="payout")])
        self.assertEqual(self.run_review()["exceptions"], ["charge_manifest"])

    def test_coverage_alone_cannot_clear_conflicting_scores(self):
        self.rows.append(dict(self.rows[0],prediction=1))
        out = self.run_review()
        self.assertEqual(out["coverage"]["state"],"COVERED")
        self.assertEqual(out["exceptions"],["conflicting"])

    def test_wrong_version(self):
        self.rows[1]["model_version"] = "retired"
        self.assertEqual(self.run_review()["exceptions"], ["wrong_version"])

    def test_cross_batch(self):
        self.events[0]["batch"] = "other"
        with self.assertRaises(ValueError):
            self.run_review()

    def test_exact_replay_is_safe(self):
        self.events.append(self.events[-1].copy())
        self.rows.append(self.rows[-1].copy())
        self.assertEqual(self.run_review()["decision"], "MATCHED")

    def test_stale_score(self):
        self.assertEqual(self.run_review(now="2026-01-01T12:26:00Z")["exceptions"], ["stale"])

    def test_no_implicit_approval(self):
        self.assertEqual(review(ORDERS,self.rows,self.events)["exceptions"],["approval_required"])

    def test_reversal_of_input_order(self):
        before = self.run_review()
        self.rows.reverse()
        self.events.reverse()
        self.assertEqual(self.run_review(),before)

    def test_published_results(self):
        self.assertEqual(scenarios(),json.loads(Path(__file__).with_name("example.json").read_text()))


if __name__ == "__main__":
    unittest.main()
