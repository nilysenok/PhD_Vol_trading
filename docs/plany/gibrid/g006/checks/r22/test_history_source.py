import unittest
from datetime import date
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
from history_source import PrefixSource, NAMES, project


def artificial():
    rows = [(ticker, day, float(i + j + 1)) for i, ticker in enumerate(NAMES)
            for j, day in enumerate(pd.to_datetime(['2014-01-01', '2015-01-01', '2017-01-01', '2019-01-01']))]
    return pd.DataFrame(rows, columns=['ticker', 'date', 'rv'])


class Adapter(unittest.TestCase):
    def test_arrow_projection_boundaries(self):
        table = pa.Table.from_pandas(artificial(), preserve_index=False)
        early = project(ds.dataset(table), '2016-12-31')
        late = project(ds.dataset(table), '2018-12-31')
        self.assertEqual(len(early), 34)
        self.assertEqual(len(late), 51)
        self.assertEqual(list(early), ['ticker', 'date', 'rv'])

    def test_physical_prefix(self):
        source = PrefixSource(artificial(), '2018-12-31')
        q = date(2016, 1, 1)
        a = source.values(date(2015, 1, 1), q, date(2016, 4, 1))
        b = source.physical_prefix(q).values(date(2015, 1, 1), q, date(2016, 4, 1))
        self.assertEqual(a, b)

    def test_future_substitution(self):
        frame = artificial()
        changed = frame.copy()
        changed.loc[changed.date.ge('2016-01-01'), 'rv'] = 1.e20
        first, second = [PrefixSource(f, '2018-12-31') for f in [frame, changed]]
        args = (date(2015, 1, 1), date(2016, 1, 1), date(2016, 4, 1))
        self.assertEqual(first.values(*args), second.values(*args))

    def test_current_or_stop_forbidden(self):
        source = PrefixSource(artificial(), '2018-12-31')
        with self.assertRaises(AssertionError):
            source.values(date(2015, 1, 1), date(2015, 1, 1), date(2015, 4, 1))
        with self.assertRaises(AssertionError):
            source.values(date(2015, 1, 1), date(2016, 1, 1), date(2015, 1, 1))

    def test_duplicate_rejected(self):
        frame = artificial()
        with self.assertRaises(AssertionError):
            PrefixSource(pd.concat([frame, frame.iloc[:1]]), '2018-12-31')

    def test_deterministic_receipts(self):
        source = PrefixSource(artificial(), '2018-12-31')
        args = (date(2015, 1, 1), date(2016, 1, 1), date(2016, 4, 1))
        self.assertEqual(source.values(*args), source.values(*args))
        self.assertEqual(source.receipts[0], source.receipts[1])


if __name__ == '__main__':
    unittest.main(verbosity=2)
