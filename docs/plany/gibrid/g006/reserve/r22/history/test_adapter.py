"""Artificial data only. Production loader is never invoked by these tests."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent/'fast'))
sys.path.insert(0, str(HERE))

import unittest
from datetime import date
import pandas as pd
import numpy as np
from adapter import canonical, fixture_source, signatures, common, NAMES
from history_flow import HistoricalFlow
from history_sink import HistoricalSink
from fit_cache import coarse_mu_cached
from model import phi, fit_coarse, coarse_mu


def sample():
    return pd.DataFrame([(name, pd.Timestamp(day), float(i+1)) for i, name in enumerate(NAMES)
                         for day in ('2014-01-01', '2015-01-02', '2016-12-31', '2018-12-31')],
                        columns=['ticker', 'date', 'rv'])


class Tests(unittest.TestCase):
    def test_frozen_fit_cache_exact_same_mu(self):
        rows = [dict(target=i, phi=phi(1.+i/32, 1.5+i/64, [i/8.]*22), q=1.+i/100)
                for i in range(22)]
        fit = fit_coarse(rows)
        for b, x, e in [(2., 2.5, [.2]*22), (1., 1.5, [.1]*22)]:
            features = phi(b, x, e)
            self.assertEqual(coarse_mu(b, features, fit)[0].hex(),
                             coarse_mu_cached(b, features, fit)[0].hex())
        self.assertIn(96, fit['_interval_fit_cache'])

    def test_strict_filter_bounds(self):
        with self.assertRaisesRegex(ValueError, 'physical prefix'):
            canonical(sample(), '2016-12-31')
        with self.assertRaisesRegex(ValueError, 'unauthorized'):
            canonical(sample(), '2019-12-31')

    def test_duplicate_and_dtype(self):
        p = sample()
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            canonical(pd.concat([p, p.iloc[:1]]), '2018-12-31')
        with self.assertRaisesRegex(ValueError, 'binary64'):
            canonical(p.astype({'rv': 'float32'}), '2018-12-31')

    def test_one_bit_and_order(self):
        p = canonical(sample(), '2018-12-31')
        shuffled = canonical(p.sample(frac=1, random_state=8), '2018-12-31')
        self.assertEqual(signatures(p, '2018-12-31'), signatures(shuffled, '2018-12-31'))
        other = p.copy()
        other.loc[0, 'rv'] = np.nextafter(other.loc[0, 'rv'], np.inf)
        self.assertNotEqual(common(p), common(other))
        self.assertNotEqual(signatures(p, '2018-12-31'), signatures(other, '2018-12-31'))

    def test_future_cut_and_replacement(self):
        p = sample()
        short = p[p.date < '2015-01-03'].copy()
        altered = p.copy()
        altered.loc[altered.date >= '2015-01-03', 'rv'] = 99999.
        objects = [fixture_source(x, '2018-12-31') for x in (p, short, altered)]
        rows = [s.receive(date(2015, 1, 2), date(2015, 1, 3)) for s in objects]
        self.assertEqual(rows[0], rows[1])
        self.assertEqual(rows[0], rows[2])
        for s in objects:
            with self.assertRaisesRegex(ValueError, 'clock'):
                s.receive(date(2015, 1, 3), date(2015, 1, 3))

    def test_outside_bound_denied_before_data(self):
        source = fixture_source(sample(), '2018-12-31')
        with self.assertRaisesRegex(ValueError, 'outside'):
            source.receive(date(2019, 1, 1), date(2019, 1, 2))

    def test_flow_fixture_has_no_real_source_access(self):
        p = sample()
        sink = HistoricalSink(mode='fixture')
        flow = HistoricalFlow(fixture_source(p, '2018-12-31'), 'E2018', sink)
        seal = flow.run(date(2015, 1, 1), date(2015, 1, 5))
        self.assertTrue(seal['synthetic_only'])
        self.assertEqual(seal['counters']['issued'], 68)
        self.assertTrue(all(d < date(2015, 1, 5) for d in flow.source.calls))

    def test_prefix_replay_print_reproducibility(self):
        p = sample()
        frames = [p, p[p.date < '2015-01-05'].copy()]
        prints = []
        for frame in frames:
            sink = HistoricalSink(mode='fixture')
            flow = HistoricalFlow(fixture_source(frame, '2018-12-31'), 'E2018', sink)
            seal = flow.run(date(2015, 1, 1), date(2015, 1, 5))
            prints.append([(r['kind'], r['logical_sha256']) for r in seal['streams']])
        self.assertEqual(prints[0], prints[1])


if __name__ == '__main__':
    unittest.main(verbosity=2)
