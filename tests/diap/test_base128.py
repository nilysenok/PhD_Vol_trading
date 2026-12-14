"""Generated R-like trades only."""
from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from base128_author import classify


def fixture():
    return pd.DataFrame([
        ('A',1,'2018-12-01','2018-12-02',-1),
        ('B',2,'2018-12-01','2018-12-01',0),
        ('A',3,'2019-01-03','2019-01-03',2),
        ('B',4,'2019-01-04',None,-2)
    ],columns=['ticker','trade_id','vhod','vyhod','rezultat'])


def test_cohorts():
    a,b = [classify(s,fixture(),pd.Series([3]),1) for s in ('S5','S6')]
    assert a['S5/multi/R1']==[2,1,2,0,-1,-1]
    assert a['S5/loss/R2']==[1,1,1,1,2,0]
    assert a['S5/nonloss/R2']==b['S6/other/R2']==[1,1,1,0,-2,-2]
    assert b['S6/day/R1']==[1,1,1,0,0,0]
    assert a['S5/first/R2']==[0]*6


@pytest.mark.parametrize('bad',[None,'2019-01-03','2019-01-04'])
def test_overlap(bad):
    t = fixture()
    t.loc[0,'vyhod'] = bad
    with pytest.raises(ValueError,match='reuse'):
        classify('S5',t,pd.Series([3]),1)


@pytest.mark.parametrize('ids',[[3,3],[8],[]])
def test_bad_ids(ids):
    with pytest.raises(ValueError,match='removed'):
        classify('S6',fixture(),pd.Series(ids,dtype=int),1)
