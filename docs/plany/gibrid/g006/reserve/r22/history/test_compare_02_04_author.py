"""Synthetic-only checks of the own completed-stream comparator."""
import gzip
import hashlib
import tempfile
import unittest
from pathlib import Path
from compare_02_04_author import compare_stream, HERE


class ComparatorTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='synthetic_cmp_', dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.a = Path(self.temporary.name) / 'a.gz'
        self.b = Path(self.temporary.name) / 'b.gz'
        self.data = b'{"proof":1}\n'
        self.a.write_bytes(gzip.compress(self.data, mtime=0))
        self.entry = dict(kind='geometry', branch='SYNTHETIC', block='X', rows=1,
                          logical_sha256=hashlib.sha256(self.data).hexdigest())

    def compare(self, data):
        self.b.write_bytes(gzip.compress(data, mtime=0))
        return compare_stream(self.a, self.b, self.entry)

    def test_equal(self):
        self.assertTrue(self.compare(self.data)['exact_bytes'])

    def test_changed(self):
        with self.assertRaises(ValueError):
            self.compare(b'{"proof":2}\n')

    def test_missing(self):
        with self.assertRaises(ValueError):
            self.compare(b'')

    def test_extra(self):
        with self.assertRaises(ValueError):
            self.compare(self.data + self.data)


if __name__ == '__main__':
    unittest.main()
