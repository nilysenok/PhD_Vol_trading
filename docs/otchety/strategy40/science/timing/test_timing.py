"""Only synthetic marks, no strategy inputs or persisted clock logs."""

import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from capture import records
from clockwork import micros, partition, union
from watch import record, report
from ledger import intervals, summarize
from windows import concurrent


def artificial(seconds, events):
    return [dict(round='S5-07', seq=n + 1, utc=f'2026-12-20T10:00:{s:02}Z',
                 mono_ns=s * 10**9, event=e.split()[0], args=e.split()[1:])
            for n, (s, e) in enumerate(zip(seconds, events))]


class Clocks(unittest.TestCase):
    def test_strict_timezone(self):
        self.assertEqual(micros('2026-12-20T10:43:02.321Z'),
                         micros('2026-12-20T13:43:02.321+03:00'))
        with self.assertRaises(ValueError):
            micros('2026-12-20T10:43:02')

    def test_nested_and_touching(self):
        spans = [('docs', 1, 5), ('docs', 3, 5), ('wait', 2, 8), ('calc', 8, 9)]
        parts, overlap = partition(0, 10, spans)
        self.assertEqual(parts, dict(unknown=2, docs=1, wait=3, calc=1, **{'docs+wait': 3}))
        self.assertEqual(overlap, 3)
        self.assertEqual(union([(a, b) for _, a, b in spans]), 8)
        self.assertEqual(union([]), 0)

    def test_partition_oracle(self):
        rng = random.Random(261220)
        for _ in range(250):
            jobs = [(rng.choice(['calc', 'verify', 'docs', 'wait']),
                     *sorted(rng.choices(range(31), k=2))) for _ in range(rng.randrange(12))]
            expected, parallel = {}, 0
            for tick in range(30):
                phases = [k for k, a, b in jobs if a <= tick < b]
                parallel += int(len(phases) > 1)
                name = '+'.join(sorted(set(phases))) or 'unknown'
                expected[name] = expected.get(name, 0) + 1
            self.assertEqual(partition(0, 30, jobs), (expected, parallel))

    def test_boundaries(self):
        for args in [(10, 4, []), (0, 4, [('calc', 1, 5)]),
                     (0, 4, [('calc', 2, 1)]), (0, 4, [('a+b', 1, 2)])]:
            with self.assertRaises(ValueError):
                partition(*args)

    def test_statuses(self):
        rows = artificial([0, 1, 2, 7, 9, 10, 14, 16],
                          ['open', 'start wait queue', 'start docs report', 'done report',
                           'done queue', 'start calc run1', 'error run1', 'close'])
        info = report('S5-07', rows)
        self.assertEqual(info['errors'], ['run1'])
        self.assertEqual(info['elapsed_s'], 16)
        self.assertEqual(info['covered_s'], 12)
        self.assertEqual(info['wait_only_s'], 3)
        self.assertEqual(info['unknown_s'], 4)
        self.assertEqual(info['parallel_s'], 5)
        self.assertIsNone(info['phase_unions_s']['verify'])
        self.assertEqual(report('S5-07', rows[:4])['active_excluded'], ['queue'])

    def test_bad_order(self):
        for events in [['open', 'done a'], ['open', 'start wait x', 'close'],
                       ['close'], ['open', 'start calc a', 'done a', 'start verify a'],
                       ['open', 'close', 'start docs x'], ['open', 'start bogus x']]:
            with self.assertRaises(ValueError):
                report('S5-07', artificial(range(len(events)), events))
        for seconds in [[5, 1], [1, 5]]:
            rows = artificial(seconds, ['open', 'close'])
            rows[1]['mono_ns'] = 1
            with self.assertRaises(ValueError):
                report('S5-07', rows)

    def test_append_and_preserve(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            def mark(event, *args):
                return record('S2-401', event, list(args), Path(tmp))
            mark('open')
            mark('start', 'calc', 'run')
            with self.assertRaises(ValueError):
                mark('close')
            with self.assertRaises(FileExistsError):
                mark('open')
            mark('done', 'run')
            summary = mark('close')
            self.assertEqual(summary, mark('show'))
            rows = (Path(tmp) / 'S2-401.jsonl').read_text().splitlines()
            self.assertEqual([json.loads(r)['seq'] for r in rows], [1, 2, 3, 4])

    def test_projection(self):
        raw = b'{"utc":"2026-12-20T10:43:02Z","event":"START","unrelated":19}\n'
        values = records('example.jsonl', raw)['marks']
        self.assertEqual(values, [[1, dict(utc='2026-12-20T10:43:02Z', event='START')]])


class Archived(unittest.TestCase):
    def header(self, name, rows):
        marks = [[i, dict(utc=f'2026-12-20T10:{i // 60:02}:{i % 60:02}Z',
                          event=evt, role=role)] for i, (evt, role) in enumerate(rows, 1)]
        return dict(path=name, marks=marks, size=len(marks))

    def test_s3_signed_pairs(self):
        phases = ['START', 'PANEL', 'SIGNALS_AGREE'] + ['PAIR_AGREES'] * 12 + ['COMPLETE']
        header = self.header('S3/series05/log245.jsonl', [(p, None) for p in phases])
        tasks = list(intervals([header]))
        self.assertEqual([x['wall_s'] for x in tasks], [1, 1, 12, 1])
        self.assertEqual({x['phase'] for x in tasks}, {'paired'})
        header['marks'][2][1]['event'] = 'BAD'
        with self.assertRaises(ValueError):
            list(intervals([header]))

    def test_s5_nested_timer(self):
        steps = [('START', None)]
        for role in ('author', 'independent'):
            steps += [('STEP', role)] * 28 + [('PUBLISHED', role)]
        steps += [('SUCCESS', None)]
        header = self.header('S5/study04/study504_R_01.jsonl', steps)
        header['marks'][-1][1]['seconds'] = 63
        tasks = list(intervals([header]))
        self.assertEqual(tasks[-1]['phase'], 'reference')
        rec = dict(key='S5-04', closed=True, start_utc='2026-12-20T10:00:00Z',
                   end_utc='2026-12-20T10:01:04Z')
        out = summarize(rec, tasks)
        self.assertEqual((out['located_s'], out['unlocated_s']), (59, 5))
        self.assertEqual((out['calc_s'], out['verify_s'], out['audit_s']), (29, 29, 1))
        self.assertEqual((out['docs_s'], out['wait_s']), ('', ''))
        header['marks'][29][1]['role'] = 'independent'
        with self.assertRaises(ValueError):
            list(intervals([header]))

    def test_s6_elapsed_only(self):
        rows = [[1, {'event': 'START'}], [2, {'event': 'PASS', 'elapsed': 40}]]
        tasks = list(intervals([dict(path='S6/conflict/pair_s605_01.jsonl', marks=rows, size=2)]))
        rec = dict(key='S6-05', closed=True, start_utc='2026-12-20T10:00:00Z',
                   end_utc='2026-12-20T10:01:04Z')
        out = summarize(rec, tasks)
        self.assertEqual((out['located_s'], out['unlocated_s'], out['duration_only']), ('', 64, 1))
        self.assertEqual(tasks[0]['internal_s'], 40)
        self.assertEqual(tasks[0]['phase'], 'verify')

    def test_exclude_open_windows(self):
        sample = [dict(key=str(i), closed=i < 2,
                       start_utc=f'2026-12-20T10:00:{a:02}Z',
                       end_utc=f'2026-12-20T10:00:{b:02}Z')
                  for i, (a, b) in enumerate([(0, 10), (6, 12), (1, 17)])]
        self.assertEqual(concurrent(sample), dict(first_to_last_s=12, covered_s=12,
                                                  parallel_s=4, gap_s=0))

    def test_unmatched_s2(self):
        marks = [[1, dict(id='r338a', state='START')], [2, dict(id='v338a', state='COMPLETE')]]
        with self.assertRaises(ValueError):
            list(intervals([dict(path='S2/series08/journal.jsonl', size=2, marks=marks)]))


if __name__ == '__main__':
    unittest.main()
