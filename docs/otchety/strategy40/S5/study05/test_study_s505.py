from math import log
from fractions import Fraction as Q
import pandas as pd
import pytest

from study05 import runner
from study05.flow import flat
from study05.graph import verify
from study05.relationships import adjust
from study05.quota import total_previous,release_limit,MIB
from study.summary import front
from s505.coverage import Case,matched
from s505.schema import NAMES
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
    out=adjust(s,20888)
    assert out['holm']==[6/16,3/16,4/16] and out['guard']==[1.,1.,1.]
    assert adjust(s,None)['guard']==[None]*3


def test_act_pin(monkeypatch,tmp_path):
    root=tmp_path.resolve()
    monkeypatch.setattr(runner,'HOME',root)
    record=dict(round='S505',mode='R',attempt='01',audit='01',approval='GO',calls=0,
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


def test_interaction():
    import json
    from datetime import date
    def cells(values):
        return [Case(date(2018,1,1+i),'SBER',5,'X',1,1,i,x,0.,Q(0)) for i,x in enumerate(values)]
    a=flat(matched('C_XX',cells([0.,4.,5.])))
    assert a['sign'] is None and a['means'] is None and a['weight']==0
    z=flat(matched('C_XX',cells([0.,4.,5.,6.])))
    assert z['weight']==1 and [x['signs'][0] for x in json.loads(z['contrasts'])]==[1,1,1,-1]
    assert not z['agreement'] and z['fresh']==z['exact']==0 and z['sign']==1
    assert flat(matched('A',cells([1.,1.])))['sign']==0
    for shift,sign in ((1.-2**-53,-1),(1.+2**-52,1)):
        assert flat(matched('A',cells([1.,shift])))['sign']==sign


def example():
    from s505.reserve import attach
    from candidate.liquidity import rows
    records=[]
    trades=[]
    def add(day,kind,state,outcome,price):
        start=pd.Timestamp('2016-01-0'+str(day)+' '+{'FIRST':'10:50','AGAIN':'12:40','NIGHT':'17:50'}[kind])
        stamp=start+pd.Timedelta(minutes=20)
        stop=stamp+pd.Timedelta(minutes=40)
        r=dict(ticker='SBER',known=start,kind=kind,state=state,result=outcome,accepted=True,
             entry=pd.NaT,exit=pd.NaT,release=stamp,activation='')
        if price:
            r.update(entry=stamp,exit=stop)
            trades.append(dict(ticker='SBER',vhod=stamp,vyhod=stop,cena_vhoda=100.,cena_vyhoda=price,
                               rezultat=log(price/100.)-.001))
        records.append(r)
    for i in [4,5]:
        add(i,'FIRST','','CLOSED',100.)
        add(i,'AGAIN','Y','CLOSED',100.)
    add(6,'FIRST','','CANCEL',None)
    add(6,'AGAIN','X','CLOSED',100.)
    add(6,'NIGHT','','CLOSED',100.)
    data=pd.DataFrame(trades)
    return dict(trades=data,requests=attach(pd.DataFrame(records),data),cash=rows(data))


@pytest.mark.parametrize('role',['author','independent'])
def test_reserve(role):
    from study05.paths import cash_checks
    tables=example()
    data=cash_checks(tables,role)
    y=data.loc[(data.kind=='AGAIN')&(data.state=='Y')].iloc[0]
    x=data.loc[(data.kind=='AGAIN')&(data.state=='X')].iloc[0]
    assert (y.wanted,y.eligible,y.wanted_lost,y.own_denial)==(2,1,1,1)
    assert (x.wanted,x.eligible,x.wanted_lost,x.own_denial)==(1,0,1,0)
    assert data.strict.sum()==1 and data.first_lost.sum()==2
    assert data.loc[data.kind=='NIGHT','reserve_deficit'].iat[0]==float(Q(2,2001))
    tables['cash'].loc[0,'after']=1.
    with pytest.raises(ValueError,match='cash end'):
        cash_checks(tables,role)


def test_keys_and_ranks():
    from study05.orders import positions,change
    x=example()
    assert len(positions(x)[0])==7
    y={k:v.copy() for k,v in x.items()}
    y['requests'].loc[1,'entry']=pd.NaT
    y['trades']=y['trades'].drop(index=1)
    changes=change({'x':x,'y':y},'x','y')
    assert set(changes.kind)=={'FIRST','AGAIN','NIGHT'}
    assert changes.out_a_5.sum()==changes.out_b_5.sum()==1
    assert changes[changes.state=='ADDED'].n.sum()==1
    assert changes.net.sum()==pytest.approx(-.001/17)
    y['requests'].loc[1,'kind']='FIRST'
    with pytest.raises(ValueError,match='duplicate order'):
        positions(y)
