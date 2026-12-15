import json
import unittest
from datetime import date
from s_synthetic import SyntheticSource, NAMES
from s_flow import Flow, block_at
from s_choices import rotated
from s_sink import Sink
from s_digest import canonical


class RecordingSink(Sink):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, kind, branch, block, record):
        self.records.append((kind, json.loads(canonical(record))))
        super().emit(kind, branch, block, record)


class ContourTests(unittest.TestCase):
    def test_calendar_boundaries(self):
        self.assertEqual(block_at(date(2015, 3, 31), 'E2016')[0], '2015Q1')
        self.assertEqual(block_at(date(2015, 4, 1), 'E2016')[0], '2015Q2')
        self.assertEqual(block_at(date(2016, 12, 31), 'E2016')[0], '2016')
        self.assertEqual(block_at(date(2017, 12, 31), 'E2018')[0], '2017Q4')
        self.assertEqual(block_at(date(2018, 1, 1), 'E2018')[0], '2018')

    def test_historical_adapter_rejected(self):
        class Fake:
            kind = 'R22_SYNTHETIC_ONLY'
        with self.assertRaises(PermissionError):
            Flow(Fake())

    def test_rotation_registered_direction(self):
        out = rotated(list(range(17)))
        self.assertEqual(out, [16]+list(range(16)))

    def test_source_forbids_same_or_future_date(self):
        source = SyntheticSource()
        with self.assertRaises(PermissionError):
            source.receive(date(2015, 1, 1), date(2015, 1, 1))

    def test_source_zero_and_absence_distinct(self):
        source = SyntheticSource()
        values = dict(source.receive(date(2015, 1, 15), date(2015, 1, 16)))
        self.assertEqual(values['ALRS'], 0.)
        values = dict(source.receive(date(2015, 1, 20), date(2015, 1, 21)))
        self.assertNotIn('HYDR', values)

    def test_daily_output_and_label_separation(self):
        sink = RecordingSink()
        flow = Flow(SyntheticSource(), sink=sink)
        flow.run(date(2015, 1, 1), date(2015, 1, 5))
        rows = [r for kind, r in sink.records if kind == 'issuance']
        self.assertEqual(len(rows), 4*17)
        for day in ('2015-01-01', '2015-01-02', '2015-01-03', '2015-01-04'):
            self.assertEqual([r['ticker'] for r in rows if r['s'] == day], list(NAMES))
        for row in rows:
            self.assertFalse({'Y', 'v', 'R', 'P'} & set(row))
            self.assertEqual(row['target_idx'], row['u']+23)
            self.assertEqual(float.fromhex(row['pi']['B']), 0.)
            self.assertEqual(float.fromhex(row['pi']['X']), 1.)
            self.assertTrue(all(not row[k] for k in ('ready_D', 'ready_U', 'ready_S')))
        labels = [r for kind, r in sink.records if kind == 'labels']
        self.assertEqual(len(labels), len(rows))
        self.assertTrue(all(r['Y'] is None and r['status'] == 'unresolved' for r in labels))

    def test_physical_prefix_and_future_change(self):
        stop = date(2015, 1, 5)
        sources = [SyntheticSource(), SyntheticSource(physical_stop=stop),
                   SyntheticSource(replace_after=stop)]
        digests = []
        for source in sources:
            sink = Sink()
            flow = Flow(source, sink=sink)
            seal = flow.run(date(2015, 1, 1), stop)
            digests.append([(r['kind'], r['logical_sha256']) for r in seal['streams']])
            self.assertTrue(all(d < stop for d in source.calls))
        self.assertEqual(digests[0], digests[1])
        self.assertEqual(digests[0], digests[2])

    def test_branches_have_separate_state(self):
        left, right = RecordingSink(), RecordingSink()
        Flow(SyntheticSource(), 'E2016', left).run(date(2015, 1, 1), date(2015, 1, 3))
        Flow(SyntheticSource(), 'E2018', right).run(date(2015, 1, 1), date(2015, 1, 3))
        a = [r for kind, r in left.records if kind == 'issuance']
        b = [r for kind, r in right.records if kind == 'issuance']
        for r, s in zip(a, b):
            r.pop('branch'); s.pop('branch')
            self.assertEqual(r, s)

    def test_zero_target_is_realized_not_missing(self):
        sink = RecordingSink()
        flow = Flow(SyntheticSource(zero_date=date(2015, 2, 16)), sink=sink)
        flow.run(date(2015, 1, 1), date(2015, 2, 18))
        zero = [r for kind, r in sink.records if kind == 'labels' and r['status'] == 'valid_zero']
        self.assertTrue(zero)
        self.assertTrue(all(r['R'] and not r['P'] and float.fromhex(r['Y']) == 0. for r in zero))
        self.assertTrue(all(r['v'] == '2015-02-16' and r['received'] == '2015-02-17' for r in zero))


if __name__ == '__main__':
    unittest.main(verbosity=2)
