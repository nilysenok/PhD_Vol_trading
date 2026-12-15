"""Synthetic guards before any full route execution."""
import unittest,tempfile,json,copy
from datetime import date
from pathlib import Path
from bootstrap import HERE,canonical,digest
from sinks import capacity,DiskStop,LegacySink
from runner import gate
from fixtures import synthetic_source,source_admission

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.source,cls.signature=synthetic_source()
    def test_source_seal(self):source_admission(self.source,digest(self.signature['evidence']))
    def test_source_mutation(self):
        other,sig=synthetic_source(True)
        with self.assertRaises(AssertionError):source_admission(other,digest(self.signature['evidence']))
    def test_time_exact_day_refused(self):
        with self.assertRaises(ValueError):self.source.receive(date(2015,1,1),date(2015,1,1))
    def test_time_future_refused(self):
        with self.assertRaises(ValueError):self.source.receive(date(2015,1,2),date(2015,1,1))
    def test_actual_prefix(self):
        other,sig=synthetic_source(True)
        self.assertEqual(self.source.receive(date(2015,1,1),date(2015,1,2)),other.receive(date(2015,1,1),date(2015,1,2)))
    def test_physical_future_cut(self):
        from adapter import fixture_source
        import pandas as pd
        early=self.source._frame.loc[self.source._frame.date<=pd.Timestamp('2015-01-01')].copy()
        cut=fixture_source(early,'2016-12-31')
        self.assertEqual(self.source.receive(date(2015,1,1),date(2015,1,2)),cut.receive(date(2015,1,1),date(2015,1,2)))
    def test_history_denied(self):
        with self.assertRaises(AssertionError):gate('history','RUN_X','a'*64,'b'*64)
    def test_synthetic_name(self):
        with self.assertRaises(AssertionError):gate('synthetic','RUN_X','a'*64,'b'*64)
    def test_disk_reserve(self):
        with self.assertRaises(DiskStop):capacity(1,free=2*1024**3)
    def test_disk_sufficient(self):capacity(1,free=2*1024**3+1)
    def record(self):return dict(branch='E2016',block='2015Q1',cut='2015-01-01',ticker='AFLT',ready=True,coefficient_sha256='a'*64)
    def test_old_sha_mutation(self):
        key=('E2016','2015Q1','2015-01-01','AFLT','coarse_coefficients');s=LegacySink({key:'b'*64})
        with self.assertRaises(AssertionError):s.emit('parameters','E2016','2015Q1',self.record())
    def test_extra_key(self):
        s=LegacySink({})
        with self.assertRaises(AssertionError):s.emit('parameters','E2016','2015Q1',self.record())
    def test_duplicate_key(self):
        s=LegacySink();r=self.record();s.emit('parameters','E2016','2015Q1',r)
        with self.assertRaises(AssertionError):s.emit('parameters','E2016','2015Q1',r)
    def test_missing_key(self):
        s=LegacySink({('missing',):'a'*64})
        with self.assertRaises(AssertionError):s.finish({})
    def test_official_calendar(self):
        from sinks import official_blocks
        self.assertEqual(len(official_blocks('E2016'))+len(official_blocks('E2018')),18)
if __name__=='__main__':unittest.main(verbosity=2)
