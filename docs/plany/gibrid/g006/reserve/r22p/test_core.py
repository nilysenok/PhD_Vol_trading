"""Artificial data only. No historical loader import."""
import unittest
import numpy as np
import pandas as pd
import core


def artificial():
    return pd.DataFrame([(n, pd.Timestamp(d), float(i + 1))
                         for i, n in enumerate(core.NAMES)
                         for d in ['2014-01-01', '2016-12-31', '2017-01-01', '2018-12-31']],
                        columns=core.FIELDS)


class Tests(unittest.TestCase):
    def test_bounds(self):
        p = artificial()
        for end in core.ENDS:
            q = p[p.date <= end]
            self.assertEqual(len(core.canonical(q, end)), len(q))
        with self.assertRaisesRegex(ValueError, 'bounds'):
            core.canonical(p, core.ENDS[0])
        p.loc[0, 'date'] = pd.Timestamp('2013-12-31')
        with self.assertRaisesRegex(ValueError, 'bounds'):
            core.canonical(p, core.ENDS[1])

    def test_duplicate(self):
        p = artificial()
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            core.canonical(pd.concat([p, p.iloc[:1]]), core.ENDS[1])

    def test_substitute_expected(self):
        with self.assertRaisesRegex(ValueError, 'substitution'):
            core.preflight({}, dict.fromkeys(core.ENDS, '0' * 64))

    def test_order(self):
        p = artificial()
        a = core.canonical(p, core.ENDS[1])
        b = core.canonical(p.sample(frac=1, random_state=17), core.ENDS[1])
        self.assertEqual(core.aggregate(a), core.aggregate(b))
        self.assertEqual(core.individual(dict.fromkeys(core.ENDS, a)),
                         core.individual(dict.fromkeys(core.ENDS, b)))

    def test_nested_and_bit(self):
        p = core.canonical(artificial(), core.ENDS[1])
        short = p[p.date <= core.ENDS[0]].reset_index(drop=True)
        core.compare_bits(short, short.copy())
        other = short.copy()
        other.loc[0, 'rv'] = np.nextafter(other.loc[0, 'rv'], np.inf)
        with self.assertRaisesRegex(ValueError, 'bits rv'):
            core.compare_bits(short, other)
        self.assertNotEqual(core.aggregate(short), core.aggregate(other))
        self.assertNotEqual(core.individual(dict.fromkeys(core.ENDS, short)),
                            core.individual(dict.fromkeys(core.ENDS, other)))
        with self.assertRaisesRegex(ValueError, 'length'):
            core.compare_bits(short, short.iloc[1:])

    def test_invalid_type_and_value(self):
        for value in [np.nan, np.inf, -1.0]:
            p = artificial()
            p.loc[0, 'rv'] = value
            with self.assertRaisesRegex(ValueError, 'validity'):
                core.canonical(p, core.ENDS[1])
        p = artificial().astype({'rv': 'float32'})
        with self.assertRaisesRegex(ValueError, 'dtype'):
            core.canonical(p, core.ENDS[1])

    def test_dates_and_names(self):
        p = artificial()
        p.loc[0, 'date'] += pd.Timedelta(seconds=1)
        with self.assertRaisesRegex(ValueError, 'time'):
            core.canonical(p, core.ENDS[1])
        p = artificial()
        p.loc[0, 'ticker'] = 'OTHER'
        with self.assertRaisesRegex(ValueError, 'names'):
            core.canonical(p, core.ENDS[1])

    def test_normalization_and_signed_zero(self):
        p = core.canonical(artificial(), core.ENDS[1])
        self.assertEqual(core.aggregate(p), core.aggregate(core.normalized(p)))
        p.loc[0, 'rv'] = 0.0
        q = p.copy()
        q.loc[0, 'rv'] = -0.0
        self.assertNotEqual(core.individual(dict.fromkeys(core.ENDS, p)),
                            core.individual(dict.fromkeys(core.ENDS, q)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
