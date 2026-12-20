import json
import shutil
import unittest

from reconcile import audit, demo, ROOT, verify_rust

NOW = '2026-01-01T12:15:00Z'
A = {'transaction_id': 'A', 'prediction': 1, 'model_version': 'v1',
     'created_at': '2026-01-01T12:00:00Z'}
B = {**A, 'transaction_id':'B'}
MANIFEST = [{'transaction_id': i} for i in ('A','B')]


def check(rows, approved=True):
    return audit(MANIFEST, rows, NOW, 'v1', approved)


class ReconcileTests(unittest.TestCase):
    def test_cutoff(self):
        self.assertEqual(check([A,B])['decision'], 'READY')
        old = {**A, 'created_at':'2026-01-01T11:59:59.999999Z'}
        self.assertEqual(check([old,B])['reasons'], ['stale'])

    def test_equivalent_offset(self):
        self.assertEqual(check([{**A,'created_at':'2026-01-01T06:00:00-06:00'},B]), check([A,B]))

    def test_same_count_wrong_identity(self):
        r = check([A,A])
        self.assertEqual(r['expected'], r['received'])
        self.assertEqual(r['missing_sample'], ['B'])
        self.assertEqual(r['decision'], 'HOLD')

    def test_idempotent_retry_and_conflict(self):
        self.assertEqual(check([B,A,B])['decision'], 'READY')
        self.assertEqual(check([B,A,{**B,'prediction':0}])['reasons'], ['conflicting'])

    def test_unknown_and_wrong_version(self):
        r = check([A,{**B,'transaction_id':'C','model_version':'v2'}])
        self.assertEqual(r['reasons'], ['missing','unexpected','wrong_version'])

    def test_approval_and_empty_results(self):
        self.assertEqual(check([A,B], False)['reasons'], ['approval_required'])
        self.assertEqual(check([])['reasons'], ['missing','no_receipts'])
        with self.assertRaises(ValueError):
            check([A,B], 'yes')

    def test_reject_ambiguous_manifest(self):
        for rows in ([], [A,A], [dict(transaction_id=' ')]):
            with self.assertRaises(ValueError):
                audit(rows, [A,B], NOW, 'v1', True)

    def test_bad_clock_or_label(self):
        for patch in ({'created_at':'2026-01-01T12:16:00Z'}, {'created_at':'2026-01-01T12:02:00'},
                      {'prediction':2},{'prediction':False}):
            with self.assertRaises(ValueError):
                check([B,{**A, **patch}])

    def test_bundled_data(self):
        report = demo()
        self.assertEqual(report['source_events'], 4500)
        self.assertEqual(report['ready'], 86)
        self.assertEqual([v['batch'] for v in report['held']], [1,2,3,4])
        self.assertEqual(report['exact_retry'], 'READY')

    @unittest.skipUnless(shutil.which('rustc'), 'rustc required for differential tests')
    def test_compiled_port(self):
        self.assertEqual(demo(True), json.loads((ROOT/'example.json').read_text()))
        self.assertEqual(verify_rust([check([])])['batch_cases_matched'], 1)
        altered = check([A,B])
        altered['checks']['ready'] = False
        with self.assertRaises(RuntimeError):
            verify_rust([altered])


if __name__ == '__main__':
    unittest.main()
