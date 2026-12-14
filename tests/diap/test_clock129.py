"""Hand-built phases at a missing session, a first-open exit and year boundary."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from clock129_author import split_paper,summarize,drawdowns,publish


def example():
    time = pd.to_datetime(['2018-12-28 18:20','2019-01-03 10:00','2019-01-04 10:10',
                           '2019-01-08 11:10','2019-01-08 12:00','2019-01-09 18:20'])
    b = pd.DataFrame(dict(vremya=time,position=[1.,1,0,1,0,1],open=[100,101,110,110,111,100],
                          close=[101,110,50,111,200,100],div=0.))
    days = pd.DataFrame(dict(den=time.normalize().unique(),eksp=1.,
        net=[np.log(1.01)-.0005,np.log(110/101),-.0005,np.log(111/110)-.001,-.0005]))
    deals = pd.DataFrame(dict(trade_id=[1,2,3],vhod=time[[0,3,5]],vyhod=[time[2],time[4],pd.NaT],
        rezultat=[np.log(1.1)-.001,np.log(111/110)-.001,-.0005]))
    return b,days,deals,dict(start='2018-12-28',end='2019-01-04'),{1}


def test_clock():
    z = summarize(list(split_paper(*example())))
    assert z['R1/H'][:5]==[1,1,0,1,1]
    assert z['R1/M+-'][5:11]==[-.0005,0.,-.0005,0.,0.,0.]
    assert z['R2/E'][:2]==[1,0] and z['R2/D'][:2]==[1,1]
    assert z['R1/M'][12]==-.0005 and z['R2/D'][11]==.2


@pytest.mark.parametrize('bad',['money','overlap','fraction','calendar'])
def test_bad(bad):
    b,d,t,dd,w=example()
    if bad=='money':t.loc[0,'rezultat']=0.
    if bad=='overlap':t.loc[1,'vhod']=t.loc[0,'vyhod']
    if bad=='fraction':b.loc[0,'position']=.5
    if bad=='calendar':d=d.iloc[1:]
    with pytest.raises(ValueError):
        list(split_paper(b,d,t,dd,w))


def test_dd_no_start():
    z = drawdowns(pd.DataFrame(dict(A=[-1.,0.,-.5,.5,-.5]),index=pd.date_range('2018-01-01',periods=5)))
    assert z['A']['dd']==-.5 and z['A']['start']=='2018-01-01' and z['A']['end']=='2018-01-03'


def test_no_overwrite(tmp_path):
    p = tmp_path/'saved.json'
    with pytest.raises(ZeroDivisionError):publish(p,lambda:1/0)
    with pytest.raises(FileExistsError):publish(p,lambda:2)
    assert [json.loads(x)['status'] for x in p.with_suffix('.jsonl').read_text().splitlines()]==['START','ERROR']
