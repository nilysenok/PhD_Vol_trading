from math import log
import pandas as pd
import pytest

import study03.runner as runner
from study03.relationships import delay,adjust
from study03.flow import losses,flat,occupied
from candidate.support import Case
from s503.schema import Snapshot,Result
from s503.coverage import matched
from r05_adapter import PAPERS


def test_no_filled_missing_calendar():
    rows = [('R1',str(y),p,1.0,2.0) for y in range(2015,2019) for p in PAPERS]
    panel = pd.DataFrame(rows,columns='part year t net xs'.split())
    with pytest.raises(ValueError,match='incomplete'):
        list(losses([],panel.iloc[1:],'R1'))
    success = list(losses([],panel,'R1'))
    assert len(success)==21 and success[0]['net']==3
    assert all(x['num'] is None and x['status']=='INSUFFICIENT' for x in success)


def test_matched_missing_exact_and_one_ulp():
    a=Case('2019-01-09','SBER',40,(1,1),True,1.)
    b=Case('2019-01-10','SBER',40,(1,1),False,1.)
    assert flat(matched([a]))['den'] is None
    zero=flat(matched([a,b]))
    assert (zero['num'],zero['den'],zero['sign'])==('0','1',0)
    for money,sign in ((1.-2**-53,1),(1.+2**-52,-1)):
        z=Case(b.date,b.paper,b.slot,b.layers,b.allowed,money)
        assert flat(matched([a,z]))['sign']==sign


def test_delay_from_known_to_target():
    t=pd.Timestamp('2016-01-06 16:40')
    step=pd.Timedelta(minutes=10)
    r=pd.DataFrame([['SBER',False,t,t+step,t+step,'CLOSED'],['AFLT',False,t,t+step,pd.NaT,'EXPIRED']],
                 columns='ticker night known target entry result'.split())
    f=pd.DataFrame([['SBER',t-step,100.,101.],['SBER',t,104.,105.],
                    ['SBER',t+step,102.,99.],['AFLT',t-step,105.,106.]],
                    columns='ticker vremya open close'.split())
    r['due']=t+4*step
    r['exit']=t+4*step
    out=delay(dict(requests=r,positions=f))
    assert list(out.paid)==[1,0] and pd.isna(out.logsum.iat[1])
    assert out.logsum.iat[0]==pytest.approx(log(102/101))
    r.loc[0,'entry']=t
    with pytest.raises(ValueError):
        delay(dict(requests=r,positions=f))


def test_holm_and_counter():
    s=dict(n=[6,1,2],nmax=[8,3,4],masks=16)
    out=adjust(s,20744)
    assert out['holm']==[6/16,3/16,4/16] and out['guard']==[1.,1.,1.]
    assert adjust(s,None)['guard']==[None]*3


def test_act_pin(monkeypatch,tmp_path):
    root=tmp_path.resolve()
    monkeypatch.setattr(runner,'HOME',root)
    record=dict(round='S503',mode='R',attempt='01',audit='01',approval='GO',calls=0,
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



def test_day_first_and_last():
    from study03.paths import windows,classify
    assert classify('HLDLH','H','L')==(False,True,2,2,False,False)
    assert classify('HDLZZ','H','L')==(True,False,1,1,True,False)
    assert classify('HDLZD','H','L')==(True,False,1,1,True,True)
    base=dict(ticker='SBER',date='2015-03-16',t=20,w10='FLAT',w20='Q',w30='Q',w40='Q',zero=9,
              diff_depth=False,diff_state=True,diff_record=False,diff_zone=True,diff_window=True)
    view=windows(pd.DataFrame([base]))
    assert list(view.state)==['FLAT','Q','LATER_Q','LATER_Q'] and view.zero_bars.sum()==2
    assert view.day_diff_window.sum()==1
    with pytest.raises(ValueError):
        windows(pd.DataFrame([dict(base,t=30)]))


def test_false_record_or_order():
    from study03.paths import validate
    from s503.author import rules
    from dataclasses import replace
    f=Snapshot(30,2,2,'DHLZM',True,'BOTH',0)
    v=Result(f,rules(f,2),('FLAT','MISSING','Q','Q'))
    assert set(validate(v))==set('ABC')
    with pytest.raises(ValueError):
        validate(replace(v,facts=replace(f,grid='GRID_MISS')))
    with pytest.raises(ValueError):
        validate(replace(v,facts=replace(f,word='LHDZM')))


def test_exit_on_decision_still_blocks():
    from study03.flow import cache
    ts=pd.Timestamp('2016-02-01 17:50')
    q=pd.DataFrame([('NVTK',ts-pd.Timedelta(hours=1),ts-pd.Timedelta(minutes=40),ts)],
             columns=['ticker','known','entry','exit'])
    x=cache(dict(requests=q))
    assert occupied(x,'NVTK',ts)
    assert not occupied(x,'NVTK',ts+pd.Timedelta(nanoseconds=1))


def test_foreign_table_forbidden():
    assert len(runner.TABLES)==29 and {'windows','orders','crossing','record'}<=runner.TABLES
    from study03.relationships import SETS,PAIRS
    assert len(set(SETS))==len(SETS) and PAIRS==dict(A='AR',B='BR',C='CR')
    for p in ('','E_'):
        for idea in PAIRS:
            assert all((p+idea,p+k) in SETS for k in (idea+'R',idea+'P','Q'))


def test_repeated_visit_partition():
    from study03.paths import diagnostics
    from s503.author import rules
    from s503.schema import NAMES
    key=pd.Timestamp('2016-02-01').date(),'NVTK'
    f=Snapshot(10,1,2,'HDLZM',False,'NEVER_BIN',0)
    item=Result(f,rules(f,2),('Q','MISSING','FLAT','MISSING'))
    z=diagnostics({key:item},dict.fromkeys(NAMES,{}))
    assert set(z['orders'].book)=={'A','E_A','B','E_B'}
    assert len(z['crossing'])==2 and z['crossing'].orders.eq('ABC').all()
    assert z['record'].grid.eq('NEVER_BIN').all() and (z['record'].CP_n==0).all()


def test_late_sale_at_evening():
    from study03.relationships import release
    ts=pd.Timestamp('2016-02-01 17:20')
    assert release(ts,ts)=='ON_TIME'
    assert release(ts,ts+pd.Timedelta(minutes=10))=='LATE'
    assert release(ts,ts+pd.Timedelta(minutes=30))=='SAME_STAMP'
    assert release(ts,ts+pd.Timedelta(minutes=40))=='AFTER_NIGHT_DECISION'
    assert release(ts,ts+pd.Timedelta(hours=17))=='NEXT_DATE'
    assert release(ts,pd.NaT)=='RIGHT_EDGE'
    with pytest.raises(ValueError):
        release(ts,ts-pd.Timedelta(minutes=10))
