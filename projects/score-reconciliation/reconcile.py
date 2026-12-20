"""Reconcile one batch locally or replay the repository's synthetic stream."""
import argparse
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
EVENTS = ROOT.parents[1] / 'data/raw/streaming_transactions.jsonl'
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
LIMIT = 15 * 60 * 1_000_000
SQL = (ROOT/'audit.sql').read_text()
STAGES = ('fresh', 'complete', 'approved', 'ready')


def text(value):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError('Missing or ambiguous ID or version')
    return value


def micros(iso):
    when = datetime.fromisoformat(text(iso))
    if when.utcoffset() is None:
        raise ValueError('Use an explicit UTC offset for every timestamp')
    delta = when.astimezone(timezone.utc) - EPOCH
    return (delta.days * 86400 + delta.seconds)*1_000_000 + delta.microseconds


def checkpoints(age_us, complete, approved):
    if type(approved) is not bool or type(complete) is not bool or type(age_us) is not int or age_us < 0:
        raise ValueError('Invalid policy input')
    fresh = age_us <= LIMIT
    return (fresh, complete, approved, fresh and complete and approved)


def inputs(path):
    with Path(path).open(encoding='utf-8') as src:
        for line, payload in enumerate(src, 1):
            obj = json.loads(payload)
            if not isinstance(obj, dict):
                raise ValueError(f'Expected an object at line {line}')
            yield obj


def receipt(row):
    label = row['prediction']
    if type(label) is not int or label not in (0, 1):
        raise ValueError('Invalid prediction')
    return (text(row['transaction_id']), micros(row['created_at']), text(row['model_version']), label)


def audit(events, receipts, as_of, version, approved=False):
    now = micros(as_of)
    db = sqlite3.connect(':memory:')
    db.row_factory = sqlite3.Row
    try:
        db.executescript("""
            CREATE TABLE expected(transaction_id TEXT PRIMARY KEY);
            CREATE TABLE receipts(transaction_id TEXT, created_us INTEGER,
                                  model_version TEXT, prediction INTEGER);
        """)
        db.executemany('INSERT INTO expected VALUES (?)',
                       ((text(e['transaction_id']),) for e in events))
        db.executemany('INSERT INTO receipts VALUES (?,?,?,?)', map(receipt, receipts))
        counts = dict(db.execute(SQL, {'version': text(version)}).fetchone())
        missing = db.execute("""SELECT transaction_id FROM expected EXCEPT
            SELECT transaction_id FROM receipts ORDER BY 1 LIMIT 5""").fetchall()
    except sqlite3.IntegrityError as exc:
        raise ValueError('Duplicate expected transaction ID') from exc
    finally:
        db.close()
    oldest, newest = counts.pop('oldest'), counts.pop('newest')
    if not counts['expected']:
        raise ValueError('Empty manifest')
    if newest is not None and newest > now:
        raise ValueError('Receipt from the future')
    age = now - oldest if oldest is not None else LIMIT + 1
    errors = [k for k in ('missing','unexpected','conflicting','wrong_version') if counts[k]]
    stages = checkpoints(age, not errors, approved)
    if not stages[0]:
        errors.append('stale' if oldest is not None else 'no_receipts')
    if not approved:
        errors.append('approval_required')
    return {
        **counts, 'missing_sample': [row[0] for row in missing],
        'oldest_age_us': age if oldest is not None else None,
        'checks': dict(zip(STAGES, stages)),
        'decision': 'READY' if stages[-1] else 'HOLD',
        'reasons': errors
    }


def verify_rust(reports):
    # The first 372 rows reproduce the 31 x 6 x 2 lab. The rest use SQL results.
    grid = [(age*60_000_000, n == 5, approved)
            for age,n,approved in product(range(31), range(6), (False,True))]
    cases = grid + [(r['oldest_age_us'] if r['oldest_age_us'] is not None else LIMIT+1,
                     r['checks']['complete'], r['checks']['approved']) for r in reports]
    payload = ''.join(f'{age} {int(full)} {int(approved)}\n' for age,full,approved in cases)
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/'verify'
        subprocess.run(['rustc','--edition=2021',str(ROOT/'verify.rs'),'-o',str(binary)], check=True)
        lines = subprocess.run([str(binary)], input=payload, capture_output=True,
                               text=True, check=True).stdout.splitlines()
    results = {name:{'paths':0,'changed_decisions':0} for name in ('correct','strict_cutoff','skip_approval')}
    if len(lines) != len(cases):
        raise RuntimeError('Incomplete verification')
    for i, (args, line) in enumerate(zip(cases, lines)):
        expected = checkpoints(*args) if i < len(grid) else tuple(reports[i-len(grid)]['checks'][s] for s in STAGES)
        for name, value in zip(results, map(int,line.split()), strict=True):
            actual = tuple(bool(value & (1 << k)) for k in range(4))
            if name == 'correct' and actual != expected:
                raise RuntimeError(f'Candidate mismatch at case {i}. Stop the rollout.')
            if i < len(grid):
                results[name]['paths'] += int(actual != expected)
                results[name]['changed_decisions'] += int(actual[-1] != expected[-1])
    return {'lab_cases':len(grid), 'lab_differences':results,
            'batch_cases_matched':len(reports)}


def demo(verify=False):
    rows = list(inputs(EVENTS))
    if len({text(r['transaction_id']) for r in rows}) != len(rows):
        raise ValueError('Expected distinct source IDs')
    as_of, version = '2026-01-01T12:15:00Z', 'demo-1'
    reports, failures = [], []
    for i in range(0, len(rows), 50):
        events = rows[i:i+50]
        # Fixed labels are receipt fixtures. No cardholder prediction is made.
        receipts = [dict(transaction_id=e['transaction_id'], model_version=version,
                         prediction=0, created_at='2026-01-01T12:00:00Z') for e in events]
        approved = True
        if i == 0:
            receipts[-1] = receipts[0].copy()     # same count, one ID absent
        elif i == 50:
            receipts[0]['created_at'] = '2026-01-01T11:59:59.999999Z'
        elif i == 100:
            approved = False
        elif i == 150:
            receipts[0]['model_version'] = 'demo-0'
        elif i == 200:
            receipts.append(receipts[0].copy())  # harmless exact retry
        report = audit(events, receipts, as_of, version, approved)
        reports.append(report)
        if report['decision'] == 'HOLD':
            failures.append({'batch': i//50+1, 'reasons': report['reasons']})
    summary = {'source_events':len(rows), 'batches':len(reports),
               'ready':len(reports)-len(failures), 'held':failures,
               'count_check_would_pass':reports[0]['expected'] == reports[0]['received'],
               'first_batch':reports[0], 'exact_retry':reports[4]['decision']}
    if verify:
        summary['rust'] = verify_rust(reports)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events', type=Path)
    parser.add_argument('--receipts', type=Path)
    parser.add_argument('--as-of')
    parser.add_argument('--version')
    parser.add_argument('--approved', action='store_true', help='Simulate existing approval for one batch')
    parser.add_argument('--verify-rust', action='store_true', help='Requires rustc on PATH')
    args = parser.parse_args()
    batch_args = (args.events,args.receipts,args.as_of,args.version)
    if any(v is not None for v in batch_args) or args.approved:
        if not all(batch_args):
            parser.error('Pass --events, --receipts, --as-of and --version together')
        result = audit(inputs(args.events), inputs(args.receipts), args.as_of, args.version, args.approved)
        if args.verify_rust:
            result['rust'] = verify_rust([result])
    else:
        result = demo(args.verify_rust)
    print(json.dumps(result, indent=2))
    return 2 if result.get('decision') == 'HOLD' else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print('Verification failed, do not release:', exc, file=sys.stderr)
        sys.exit(1)
