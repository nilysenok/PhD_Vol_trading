from math import log
from fractions import Fraction as Q
import pandas as pd
import pytest

from study04 import runner
from study04.flow import losses,flat
from study04.graph import verify
from study04.relationships import delay,adjust
from study04.quota import total_previous,release_limit,MIB
from study.summary import front
from s504.settle import Observation,effect
from s504.schema import NAMES
from r05_adapter import PAPERS


def test_cohort_budget():
    def terminal(used,prior):
        return dict(event='SUCCESS',calls=0,charged=used*MIB,total=(used+prior)*MIB)
    full=[terminal(16,0),terminal(16,16),terminal(16,32)]
    assert release_limit(full,14*MIB,2*MIB,3)==64*MIB
    assert release_limit(full[:1],14*MIB,2*MIB,1)==32*MIB
    with pytest.raises(ValueError,match='study quota'):
        release_limit([*full[:2],terminal(17,32)],14*MIB,2*MIB,3)
    with pytest.raises(ValueError,match='incomplete studies'):
        release_limit(full[:1],14*MIB,2*MIB,3)
    with pytest.raises(ValueError,match='release quota'):
        release_limit(full,14*MIB,2*MIB+1,3)
    with pytest.raises(ValueError,match='cumulative'):
        total_previous(full[::-1])
    with pytest.raises(ValueError,match='unfinished'):
        total_previous([dict(full[0],event='ERROR')])


def test_no_filled_missing_calendar():
    data=[(str(y),p,1.0,2.0) for y in range(2015,2019) for p in PAPERS]
    panel=pd.DataFrame(data,columns='year t net xs'.split())
    with pytest.raises(ValueError,match='incomplete'):
        list(losses([],{'A':panel.iloc[1:],'AT':panel.iloc[1:]},'R1','A','AT'))
    a=list(losses([],{'A':panel,'AT':panel},'R1','A','AT'))
    assert len(a)==21 and a[0]['net']==0.
    assert all(x['num'] is None and x['status']=='INSUFFICIENT' for x in a)


def test_sign():
    def case(day,yes,x):
        return Observation(day,'SBER',16,(1,1),yes,x,1.,Q(1))
    a=case('2019-01-09',True,1.)
    b=case('2019-01-10',False,1.)
    assert flat(effect([a]))['den'] is None
    zero=flat(effect([a,b]))
    assert (zero['num'],zero['den'],zero['sign'])==('0','1',0)
    for money,sign in ((1.-2**-53,1),(1.+2**-52,-1)):
        z=case(b.date,False,money)
        v=flat(effect([a,z]))
        assert v['sign']==sign and v['exact_sign']==0 and not v['agreement']


@pytest.mark.parametrize('ts',['12:40','15:20'])
def test_delay_from_known_to_target(ts):
    t=pd.Timestamp('2016-01-06 '+ts)
    step=pd.Timedelta(minutes=10)
    r=pd.DataFrame([['SBER',False,t,t+step,t+step,'CLOSED'],['AFLT',False,t,t+step,pd.NaT,'EXPIRED']],
                 columns='ticker night known target entry result'.split())
    f=pd.DataFrame([['SBER',t-step,100.,101.],['SBER',t,104.,105.],
                    ['SBER',t+step,102.,99.],['AFLT',t-step,105.,106.]],
                    columns='ticker vremya open close'.split())
    r['due']=pd.Timestamp('2016-01-06 17:20')
    for j,key in enumerate(('ON_TIME','AT_1730','AT_1740','AT_1750','AFTER_NIGHT_DECISION')):
        r['exit']=r.due+j*step
        out=delay(dict(requests=r,positions=f))
        assert list(out.paid)==[1,0] and pd.isna(out.logsum.iat[1])
        assert out.logsum.iat[0]==pytest.approx(log(102/101)) and out.sale.iat[0]==key
    r.loc[0,'entry']=t
    with pytest.raises(ValueError):
        delay(dict(requests=r,positions=f))


def test_front_same_edge_changed_component():
    def scores(a):
        return front([dict(book=k,sh=float(i),annual=a if k=='B' else 1.,dd=-float(i),days=45.)
                      for i,k in enumerate(NAMES)])
    one=scores(1.)
    two=scores(1.+2**-52)
    docs=dict(author=dict(scores=one),independent=dict(scores=one))
    assert len(verify(docs))==288
    docs['independent']['scores']=two
    with pytest.raises(ValueError,match='coordinate order'):
        verify(docs)


def test_holm_and_counter():
    s=dict(n=[6,1,2],nmax=[8,3,4],masks=16)
    out=adjust(s,20796)
    assert out['holm']==[6/16,3/16,4/16] and out['guard']==[1.,1.,1.]
    assert adjust(s,None)['guard']==[None]*3


def test_act_pin(monkeypatch,tmp_path):
    root=tmp_path.resolve()
    monkeypatch.setattr(runner,'HOME',root)
    record=dict(round='S504',mode='R',attempt='01',audit='01',approval='GO',calls=0,
                 proof=runner.PIN,pair='1'*64,pair_grant='2'*64,count='3'*64,
                 runs=dict(author='4'*64,independent='5'*64),grants=dict(author='6'*64,independent='7'*64),
                 witness=dict(num='01',cash='8'*64,positive='9'*64,matrix='a'*64))
    def write(doc):
        raw=runner.packed(doc)
        (root/'act01.json').write_bytes(raw)
        return runner.digest(raw)
    pin=write(record)
    assert runner.grant('01',pin)==(record,pin)
    with pytest.raises(ValueError,match='approval SHA'):
        runner.grant('01','f'*64)
    with pytest.raises(ValueError):
        runner.grant('01',write(dict(record,calls=1)))
    with pytest.raises(ValueError):
        runner.grant('01',write(dict(record,runs=dict.fromkeys(runner.ROLES,'1'*64))))
    with pytest.raises(ValueError):
        runner.grant('01',write(dict(record,witness=dict(num='01',positive='a'*64))))
