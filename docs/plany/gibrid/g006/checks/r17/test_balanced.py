"""Exact order-change replay; all data generated in-memory."""
import gzip
from pathlib import Path
import unittest
from fractions import Fraction as Q
from account_r17 import mean_diagnostics
from numeric import binary
from test_accounting import sample

class BalancedTests(unittest.TestCase):
    def test_exact_replay_all_six(self):
        scope={'__name__':'old_r17_account'}
        source=gzip.open(Path(__file__).parent/'ACCOUNT_PRE_BALANCED.py.gz','rt').read()
        exec(compile(source,'preserved_independent_r17','exec'),scope)
        rows,_=sample()
        for j in range(5):
            rr=[]
            for i,r in enumerate(rows):
                v=dict(r);v['B']=1+(i+1)/(2**(j+4));v['XP']=1+(i+3)/(2**(j+5));v['Y']=.25+(i+1)/(2**(j+3));rr.append(v)
            for k in range(3):self.assertEqual(scope['mean_diagnostics'](rr,k),mean_diagnostics(rr,k))
    def test_empty(self):
        self.assertEqual(set(mean_diagnostics([],0).values()),{Q(0)})

if __name__=='__main__':unittest.main()
