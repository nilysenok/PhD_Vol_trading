from pathlib import Path
import sys
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from support129_author import groups

D = pd.Timestamp('2016-01-04')


def data(x):
    labels = list('ABC'[:len(x)])
    t = pd.DataFrame(dict(ticker=labels,vhod=D,vyhod=D+pd.Timedelta(days=1)))
    d = pd.DataFrame(dict(den=D,ticker=labels,net=x))
    e = pd.DataFrame(dict(source_id=[1,2],ticker='A',bar=[1,2],signal_date=D,reason=['day','ready'],
                          signal_time=[D+pd.Timedelta(minutes=i) for i in [700,1070]]))
    a = e.rename(columns={'signal_time':'decision_time'})
    l = pd.DataFrame(dict(source_id=1,ticker='A',x=[1,0],
                          timestamp=[D+pd.Timedelta(minutes=i) for i in [700,1080]]))
    return t,d,e,a,l


@pytest.mark.parametrize('x,y,z',[( [1,-1],0,1),([1,0],0,0),([1,1,-1],1,0),([1,1,-3],0,0)])
def test_groups(x,y,z):
    g=groups(*data(x))
    assert len(g['B_YES'])==y and len(g['B_EDGE'])==z
    assert g['C_YES']==[['A',str(D.date())]]


def test_cutoff():
    t,d,e,a,l=data([1])
    l.loc[1,'timestamp']-=pd.Timedelta(seconds=1)
    assert not groups(t,d,e,a,l)['C_YES']
    assert groups(t,d,e.iloc[:1],a.iloc[:1],l.iloc[:1])['C_NO']
    with pytest.raises(ValueError):groups(t,d,e,a.iloc[:1],l)
