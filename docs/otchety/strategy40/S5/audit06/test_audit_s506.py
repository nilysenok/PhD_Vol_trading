from copy import deepcopy
from fractions import Fraction
import json
import pytest

from audit06.aggregate import LEGS,calendar,cash_rows,chronology,conditional,group,load,read,run


def same(x,y):
    assert x==y


def example():
    return dict(n=1,sale='RIGHT_EDGE',early=0,holding_n=0,holding_sum=None,
        **{k+s:v for k in LEGS+['closing','before','net','positive']
            for s,v in [('_n',1),('_sum',0)]})


def time():
    return dict(n=1,at_start=1,same_o=1,at_core=0,same_p=1,prev_minutes_n=1,prev_minutes_sum=60,
                opening_minutes_n=1,opening_minutes_sum=0,wait_minutes_n=1,wait_minutes_sum=10,
                hold_minutes_n=0,missed_n=0)


@pytest.mark.parametrize('bad',[dict(holding_sum=0),dict(holding_n=1),dict(sale='CLOSED'),
                                dict(before_sum=1),dict(early=1),dict(net_n=0)])
def test_right_edge(bad):
    chronology([example()],[time()],same)
    with pytest.raises(AssertionError):
        chronology([{**example(),**bad}],[time()],same)


@pytest.mark.parametrize('bad',[dict(same_o=0),dict(at_core=1),dict(wait_minutes_sum=0),
                                dict(opening_minutes_sum=10),dict(missed_n=1)])
def test_price_vs_time(bad):
    with pytest.raises(AssertionError):
        chronology([example()],[{**time(),**bad}],same)


def test_two_ledgers():
    left=[dict(n=4,accepted=4,kind='DAY',sale='ON_TIME',reason='CLOSED'),
          dict(n=2,accepted=2,kind='DAY',sale='NOT_FILLED',reason='EXPIRED')]
    reserve=[dict(**left[0],wanted=4,strict=3,denied=1,need_full=2,reserve_denied=1,
                  full_deficit=1,reserve_deficit=1,retained_net=-1),
             dict(**left[1],wanted=0,strict=0,denied=0,need_full=0,reserve_denied=1,
                  full_deficit=0,reserve_deficit=1,retained_net=0)]
    cash_rows([],[],[])
    cash_rows(left,reserve,left[:1])
    for key in ('wanted','denied','strict','reserve_denied','retained_net'):
        altered=deepcopy(reserve)
        altered[1][key]=2 if key!='reserve_denied' else 0
        with pytest.raises(AssertionError):
            cash_rows(left,altered,left[:1])


def sample():
    return dict(sides=2,weight=0,cells=0,common=0,status='INSUFFICIENT',
        **{a+str(i)+'_'+k:0 for a in ('raw','matched') for i in (0,1) for k in ('n','dates','tickers')},
        **{k:None for k in 'means contrasts contrast agreement prefix within sign fresh exact'.split()})


@pytest.mark.parametrize('k','sign fresh exact contrast agreement'.split())
def test_no_evidence(k):
    conditional(sample())
    with pytest.raises(AssertionError):
        conditional({**sample(),k:0})


def test_small_positive():
    x=sample()
    for a in ('raw','matched'):
        for i in (0,1):
            for k,n in [('n',20),('dates',20),('tickers',5)]:
                x[a+str(i)+'_'+k]=n
    f=Fraction(1,2**69)
    d=dict(signs=[1,0,0],ratios=[['1',str(f.denominator)],['0','1'],['0','1']],agreement=False)
    x.update(weight=20,common=5,cells=5,status='SUPPORTED',contrast=float(f),sign=1,fresh=0,exact=0,
             means=json.dumps([['0']*3,[str(f),'0','0']]),prefix=json.dumps(['0',str(f)]),
             within=json.dumps(['0','0']),agreement=False,contrasts=json.dumps([d]))
    conditional(x)
    for k,v in [('agreement',True),('common',0),('matched0_dates',19),('sign',0),('fresh',1),
                ('contrast',0),('prefix',json.dumps(['0','0']))]:
        with pytest.raises(AssertionError):
            conditional({**x,k:v})


def test_bindings(tmp_path):
    with pytest.raises(AssertionError):
        load('R','',0)
    with pytest.raises(ValueError):
        run('02')
    f=tmp_path/'own'
    f.write_bytes(b'wrong')
    with pytest.raises(AssertionError):
        read(f,'0'*64)
    with pytest.raises(AssertionError):
        group([{'x':1}]*2,'x')


def test_overlapping_masks():
    labels='calendar own_e own_f core_e core_f prior opening prefix local ban'.split()
    parts=['R1','R2']
    t=dict(windows=[dict(part=r,ticker=j,n=913,free12=0,seen12=913,ban=913) for r in parts for j in range(17)],
           opportunity=[dict(part=r,book=j,n=15521,permitted=0,tickers=17,dates=913)
                        for r in parts for j in range(12)],
           barriers=[dict(part=r,mask=513,n=15521) for r in parts],gap=[],
           funnel=[dict(part=r,step=i,cause=k,total=15521,failures=15521*(i in (0,9)),lost=15521*(i==0),
                        left=0) for r in parts for i,k in enumerate(labels)])
    calendar(t)
    t['funnel'][-1]['lost']=15521
    with pytest.raises(AssertionError):
        calendar(t)
