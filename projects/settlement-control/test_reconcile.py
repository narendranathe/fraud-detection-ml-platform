import json
import random
import unittest
from reconcile import audit, build_cases, ROOT

class SettlementTests(unittest.TestCase):
    def setUp(self):
        self.cases=build_cases()

    def test_aggregate_can_hide_a_shortfall(self):
        result=audit(self.cases['offset'])
        self.assertEqual(result["status"],"review")
        self.assertEqual(result['groups']['B-071/USD'],dict(expected=150000,paid=150000,short=14000,excess=14000))
        self.assertEqual(result['rows'][1]['merchant'],"Harbor")
        self.assertEqual(result['rows'][1]['short'],14000)

    def test_replay(self):
        result=audit(self.cases['retry'])
        self.assertEqual((result['status'], result['retries']),('clear',1))
        self.assertEqual(result['rows'],audit(self.cases['clear'])['rows'])

    def test_quarantine(self):
        for events in [self.cases['conflict'],self.cases['conflict'][::-1]]:
            self.assertEqual(audit(events),dict(status="quarantine",conflicts=['P-01'],rows=[]))

    def test_currency(self):
        rows=audit(self.cases['currency'])['groups']
        self.assertEqual(rows["B-071/EUR"]['excess'],54000)
        self.assertEqual(rows["B-071/USD"]['short'],54000)

    def test_late_payout(self):
        events=self.cases['clear']
        self.assertEqual(audit(events[:-1])["status"],"review")
        self.assertEqual(audit(events)["status"],"clear")

    def test_invalid(self):
        for change in [dict(cents=0),dict(cents=1.5),dict(cents=True),dict(kind="credit"),
                       dict(currency="JPY"),dict(batch=""),dict(cents=-2)]:
            with self.assertRaises(ValueError):
                audit([dict(self.cases['clear'][0],**change)])

    def test_order_independent(self):
        for events in self.cases.values():
            original=audit(events)
            random.Random(42).shuffle(events)
            self.assertEqual(original,audit(events))

    def test_web_pack(self):
        source=json.loads((ROOT/"cases.json").read_text())
        for key,events in self.cases.items():
            self.assertEqual(source[key],dict(events=events,result=audit(events)))

    def test_batches(self):
        events=self.cases['clear']
        events[-1]['batch']='B-072'
        self.assertEqual(len(audit(events)['groups']),2)
        self.assertEqual(audit(events)['status'],'review')
