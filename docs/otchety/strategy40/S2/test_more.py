"""Synthetic panels for the second half of the plan."""
import numpy as np
from test_book import fixture
from book import Scenario,exit_slot


def test_separate_exit_times():
    import rules79
    p=fixture()
    p.market=np.full((122,54,4),100.)
    p.market[120,5:7,3]=[99,98]
    p.close[120,0,5:9]=[96,94,97,101]
    r=rules79.rules(p)
    def slot(k):
        return exit_slot(p,120,0,r[k],4,Scenario())[0]
    assert [slot(k) for k in 'ABCD']==[9,7,8,19]
    p.market[120,5,3]=np.nan
    assert slot('B')==slot('C')==19
