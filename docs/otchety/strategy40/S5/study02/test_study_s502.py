from math import log
import pandas as pd
import pytest

import study02.runner as runner
from study02.relationships import delay,adjust
from study02.flow import votes,losses,flat,previous,eligibility
from candidate.support import Case
from s502.schema import Snapshot,Result,label
from s502.exact import matched
from r05_adapter import PAPERS


def test_voter_bounds():
    assert votes(511,65408,2,7,7)==(9,9)
    assert votes(511,511,9,0,0)==(9,9)
    with pytest.raises(ValueError):
        votes(511,65408,1,8,8)
    with pytest.raises(ValueError):
        votes(65536,0,0,0,1)


def test_no_filled_missing_calendar():
    prev = pd.DataFrame([('2016-01-04',2,3,7,False),('2016-01-05',0,0,0,False)],
                        columns='date previous_n previous_first previous_last previous_flat'.split())
    assert previous(prev).dates.sum()==2
    with pytest.raises(ValueError):
        previous(pd.concat([prev,prev.assign(previous_n=1)]))
    rows = [('R1',str(y),p,1.0,2.0) for y in range(2015,2019) for p in PAPERS]
    panel = pd.DataFrame(rows,columns='part year t net xs'.split())
    with pytest.raises(ValueError,match='incomplete'):
        list(losses([],panel.iloc[1:],'R1'))
    success = list(losses([],panel,'R1'))
    assert len(success)==21 and success[0]['net']==3
    assert all(x['num'] is None and x['status']=='INSUFFICIENT' for x in success)


def test_matched_missing_exact_and_one_ulp():
    a=Case('2019-01-09','SBER',4,(1,1),True,1.)
    b=Case('2019-01-10','SBER',4,(1,1),False,1.)
    assert flat(matched([a]))['den'] is None
    zero=flat(matched([a,b]))
    assert (zero['num'],zero['den'],zero['sign'])==('0','1',0)
    for money,sign in ((1.-2**-53,1),(1.+2**-52,-1)):
        z=Case(b.date,b.paper,b.slot,b.layers,b.allowed,money)
        assert flat(matched([a,z]))['sign']==sign


def test_delay_from_known_to_target():
    t=pd.Timestamp('2016-01-06 10:40')
    step=pd.Timedelta(minutes=10)
    r=pd.DataFrame([['SBER',False,t,t+step,t+step,'CLOSED'],['AFLT',False,t,t+step,pd.NaT,'EXPIRED']],
                 columns='ticker night known target entry result'.split())
    f=pd.DataFrame([['SBER',t-step,100.,101.],['SBER',t,104.,105.],
                    ['SBER',t+step,102.,99.],['AFLT',t-step,105.,106.]],
                    columns='ticker vremya open close'.split())
    out=delay(dict(requests=r,positions=f))
    assert list(out.paid)==[1,0] and pd.isna(out.logsum.iat[1])
    assert out.logsum.iat[0]==pytest.approx(log(102/101))
    r.loc[0,'entry']=t
    with pytest.raises(ValueError):
        delay(dict(requests=r,positions=f))


def test_holm_and_counter():
    s=dict(n=[6,1,2],nmax=[8,3,4],masks=16)
    out=adjust(s,20672)
    assert out['holm']==[6/16,3/16,4/16] and out['guard']==[1.,1.,1.]
    assert adjust(s,None)['guard']==[None]*3


def test_act_pin(monkeypatch,tmp_path):
    root=tmp_path.resolve()
    monkeypatch.setattr(runner,'HOME',root)
    record=dict(round='S502',mode='R',attempt='01',audit='01',approval='GO',calls=0,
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


def test_absent_votes_still_have_schema():
    from study02.flow import materialize
    empty=materialize({'support':[{'status':'INSUFFICIENT'}]})
    assert empty['votes'].empty and len(empty['votes'].columns)==16
    assert 'overlap' in empty['votes'] and 'right_net' in empty['votes']
    with pytest.raises(ValueError,match='votes schema'):
        materialize({'votes':[dict(n=0)]})
    assert 'votes' in runner.TABLES and len(runner.TABLES)==28
