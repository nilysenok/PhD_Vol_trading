"""Whole independent teacher on generated artificial sessions, no historical IO."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import source
from timeline import NAMES

class SourceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        days=pd.date_range('2014-01-01','2015-04-04',freq='D')
        t=np.arange(len(days),dtype=float)
        cls.raw=pd.concat([pd.DataFrame(dict(ticker=n,date=days,
            rv=np.exp(-7+.2*np.sin(t/(7+i/5))+.1*np.cos(t/(17+i/9))+i/80)))for i,n in enumerate(NAMES)],ignore_index=True)
        cls.calls=[]
    @classmethod
    def prefix(cls,c):
        cls.calls.append(str(c))
        return cls.raw[cls.raw.date<pd.Timestamp(c)].copy()
    def test_teacher_cut_and_query_prefix(self):
        with patch.object(source,'require_permit',return_value=None),patch.object(source,'read_before',side_effect=self.prefix):
            teacher=source.Teacher('2015-04-01')
            out=teacher.issue('2015-04-03','2015-04-01')
            self.assertEqual(len(out),17);self.assertEqual({r['ticker']for r in out},set(NAMES))
            self.assertEqual(self.calls[-2:],['2015-04-01','2015-04-03'])
            self.assertTrue(all(r['B']>0 and r['XP']>0 and r['T']>0 for r in out))
            self.assertTrue(all(r['ready_T']for r in out))
            reference=[r.copy()for r in out]
            changed=self.raw.copy();changed.loc[changed.date>=pd.Timestamp('2015-04-03'),'rv']=1e40
            with patch.object(source,'read_before',side_effect=lambda c:changed[changed.date<pd.Timestamp(c)].copy()):
                out2=teacher.issue('2015-04-03','2015-04-01')
            self.assertEqual(reference,out2)

if __name__=='__main__':unittest.main()
