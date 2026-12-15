import unittest
import numpy as np
import pandas as pd
import audit as a


def sample():
    return pd.DataFrame({'ticker': ['AFLT'] * 4,
                         'date': pd.to_datetime(['2013-12-31', '2014-01-01', '2016-12-31', '2017-01-01']),
                         'rv': np.array([0., .1, .2, .3], dtype=np.float64)})


class Synthetic(unittest.TestCase):
    def test_inclusive_boundaries(self):
        self.assertEqual(len(a.select(sample(), '2016-12-31')), 2)

    def test_duplicate(self):
        frame = pd.concat([sample(), sample().iloc[[1]]])
        with self.assertRaisesRegex(AssertionError, 'duplicate'):
            a.select(frame, '2016-12-31')

    def test_input_order(self):
        first = a.select(sample(), '2016-12-31')
        second = a.select(sample().iloc[::-1], '2016-12-31')
        self.assertEqual(a.aggregate(first), a.aggregate(second))
        self.assertEqual(a.individual(first), a.individual(second))

    def test_bad_expected(self):
        with self.assertRaisesRegex(AssertionError, 'SHA'):
            a.expect_hash(a.select(sample(), '2016-12-31'), '0' * 64)

    def test_nesting(self):
        a.nested(a.select(sample(), '2016-12-31'), a.select(sample(), '2018-12-31'))

    def test_one_bit(self):
        frame = a.select(sample(), '2016-12-31')
        changed = frame.copy()
        changed.loc[0, 'rv'] = np.nextafter(changed.loc[0, 'rv'], np.inf)
        self.assertNotEqual(a.individual(frame), a.individual(changed))
        with self.assertRaises(AssertionError):
            a.nested(frame, changed)

    def test_normalization(self):
        frame = a.select(sample(), '2016-12-31')
        a.expect_hash(a.normalized(frame), a.aggregate(frame))

    def test_serialization(self):
        import hashlib, struct
        frame = a.select(sample(), '2016-12-31').iloc[:1]
        raw = b'AFLT\0' + b'2014-01-01\0' + struct.pack('<d', .1)
        self.assertEqual(a.individual(frame), hashlib.sha256(raw).hexdigest())


if __name__ == '__main__':
    unittest.main(verbosity=2)
