from copy import deepcopy
from fractions import Fraction
import json
import pytest

from audit06.aggregate import conditional,group,read
from audit07.calendar_check import LEGS,cash_rows,chronology
from audit07.files import load
from audit07.aggregate import run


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
        run('02','')
    f=tmp_path/'own'
    f.write_bytes(b'wrong')
    with pytest.raises(AssertionError):
        read(f,'0'*64)
    with pytest.raises(AssertionError):
        group([{'x':1}]*2,'x')


import gzip
import io
import zlib
from decimal import Decimal as D
from audit07.files import unpack,digest,decode
from audit07.calendar_check import masks as losses,LABELS
from audit07.aggregate import masks,FAMILY


def fixture(raw,n):
    out=io.BytesIO()
    with gzip.GzipFile(filename='',fileobj=out,mode='wb',mtime=0,compresslevel=9) as f:
        f.write(raw)
    blob=out.getvalue()
    return blob,dict(sha=digest(blob),bytes=len(blob),plain_bytes=len(raw),plain_sha=digest(raw),rows=n)


@pytest.mark.parametrize('bad',['rows','bytes','plain_bytes','sha','plain_sha','surplus','small','zero','trailer'])
def test_release(bad):
    raw=b'{"columns":["price","label"],"rows":2}\n[[3.5,"y"],[0,null]]\n'
    blob,c=fixture(raw,2)
    assert unpack(blob,c)==[{'price':D('3.5'),'label':'y'},{'price':0,'label':None}]
    if bad in c:
        c[bad]='0'*64 if bad.endswith('sha') else c[bad]+1
    elif bad in ('surplus','trailer'):
        blob=blob+blob if bad=='surplus' else blob[:-1]
        c.update(bytes=len(blob),sha=digest(blob))
    else:
        c['plain_bytes']=2 if bad=='small' else 0
    with pytest.raises((AssertionError,zlib.error)):
        unpack(blob,c)


@pytest.mark.parametrize('raw',[b'{"columns":["a","a"],"rows":1}\n[[1,2]]\n',
                                b'{"columns":["a"],"rows":1}\n[[1,2]]\n',
                                b'{"columns":["a"],"rows":1}\n[[NaN]]\n',
                                b'{"columns":["a"],"rows":1,"rows":1}\n[[1]]\n'])
def test_substitution(raw):
    with pytest.raises((AssertionError,ValueError)):
        unpack(*fixture(raw,1))


def test_calendar():
    periods={0:30,2048:5,2049:20,1:10}
    rows={i:dict(total=65,cause=k,failures={0:30,11:25}.get(i,0),lost={0:30,11:5}.get(i,0),
            left=35 if i<11 else 30) for i,k in enumerate(LABELS)}
    assert losses(periods,rows,65)==(35,5)
    rows[11]['lost']=25
    with pytest.raises(AssertionError):
        losses(periods,rows,65)


def test_tied_masks():
    annual={(k,'year',str(y)):dict(net=D('0.0025'),dates=10) for k in [*FAMILY,*FAMILY.values()]
        for y in range(2015,2022)}
    ref=[dict(masks=c,book=k,observed=0,n=c,nmax=c,attempts=None,guard=None,holm=1)
        for k in FAMILY for c in (16,128)]
    table=dict(maxT=ref,adjustment=[dict(q,raw=1,maxT=1,N=None,search=None,binary=None) for q in ref])
    masks(table,annual,same)
    for k in ('n','nmax','search','binary','N','observed','raw','holm','maxT'):
        changed=deepcopy(table)
        changed['adjustment'][1][k]=2
        with pytest.raises(AssertionError):
            masks(changed,annual,same)
    for k in FAMILY:
        for y in range(2015,2022):
            annual[k,'year',str(y)]['net']=D('.0035')
    for key in ('maxT','adjustment'):
        for row in table[key]:
            v=row['masks']
            row.update(n=1,nmax=1,observed=D('.0001'),holm=D(3)/v)
            if key=='adjustment':
                row.update(raw=D(1)/v,maxT=D(1)/v)
    masks(table,annual,lambda x,y:float(x)==float(y) or pytest.fail('wrong signed average'))
