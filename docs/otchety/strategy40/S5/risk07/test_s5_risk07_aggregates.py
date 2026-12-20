"""Invented aggregates only. No inputs or project receipts are opened."""
from collections import defaultdict
from decimal import Decimal as D
from itertools import combinations
import pytest
from risk07 import holdings as h,units as u,runner as v

TICKERS=['FAKE'+str(i) for i in range(17)]


def level(n):
    return dict(observations=17,dates=1,label=str(n),loss=D(-n))


def losses(n):
    return [dict(left=x,right=y,dates=int(max(i,j)<n),pair_loss=-2*int(max(i,j)<n))
            for (i,x),(j,y) in combinations(enumerate(TICKERS),2)]


@pytest.mark.parametrize('n',range(18))
def test_pair_density(n):
    r=h.co_loss(TICKERS,losses(n),[level(n)])
    assert r[0]==n*(n-1)//2 and (r[1]=='—')==(n<2)


@pytest.mark.parametrize('field,bad',[('left','wrong'),('right','wrong'),('dates',0),('pair_loss',-4)])
def test_bad_partner(field,bad):
    xs=losses(3)
    xs[0][field]=bad
    with pytest.raises(AssertionError):
        h.co_loss(TICKERS,xs,[level(3)])


def one(n,r):
    return dict(n=n,nominal=n*u.SLOT,unit_net=r,net=n*u.SLOT*(r or 0),
                unit_x=r,x=n*u.SLOT*(r or 0))


@pytest.mark.parametrize('r',['0','1','-1','1e-14','-0.1234567893','0.005','-0.000216905'])
def test_scale(r):
    assert u.unit(one(3,D(r)),'net')==u.fmt(D(r)*10000,6)


@pytest.mark.parametrize('field,value',[('n',0),('nominal',5),('unit_x',D('.1')),('x',0)])
def test_changed_units(field,value):
    x=one(72,D('.00001'))
    x[field]=value
    with pytest.raises(AssertionError):
        u.unit(x,'x')


def test_empty():
    assert u.unit(one(0,None),'net')=='—'
    with pytest.raises(AssertionError):
        u.unit(one(0,0),'net')


def dates():
    for part in ('R','R1','R2'):
        for i,k in enumerate(('AJ','A')):
            d=one(i,D('-0.000216905') if i else None)
            yield dict(part=part,axis='entry',a='A',b='AJ',kind='DAY',state='COMMON',
                       reason_left='FILLED',reason_right='NO_ORDER',side=i,book=k,keys=1,
                       rights=i,accepted=i,dates=i,papers=i,minutes=15*i,share=None,strict=i,
                       bars=i,rolled=0,censored=0,occupied_dates=i,gross=d['net'],fee=0,
                       rf=0,marginal=0,**d)


def fixture():
    t=defaultdict(list)
    push=lambda key,**kv:t[key].append(kv)
    t['margins']=list(dates())
    for name in TICKERS:
        push('units',ticker=name)
    for k in h.BOOKS:
        for x in losses(0):
            push('loss_pairs',book=k,**x)
        push('dd',book=k,t='EW',dd=0,sync=0,other=0)
        push('slices',book=k,group='total',label='R',net=0,dates=1)
        push('slices',book=k,group='losses',net=0,**level(0))
        for p in h.PARTS:
            push('slices',book=k,group='part',label=p,net=0)
            push('clock',book=k,part=p,net=0,entry_net=0,k=0,reduced=0,x=0,n=0,
                 funding=0,entry_out=0,financial_out=0)
        for i in (1,5,10):
            push('tail',book=k,top=i,n=0,removed=0,left=0)
        for name in TICKERS:
            z=dict(book=k,buy=0,fee=D(0),net=0,xs=0,rf=0)
            push('slices',group='t',label=name,**z)
            for y in h.YEARS:
                push('ticker_year',year=y,t=name,**z)
    for k in h.DAYS:
        for name in TICKERS:
            for j in ('DAY','NIGHT'):
                push('composition',section='sleeve',book=k,kind=j,ticker=name,
                     rights=0,submitted=0,buys=0,sales=0,net=0,turn=0,
                     solo_rights=0,solo_submitted=0,solo_buys=0,solo_sales=0,solo_net=0,solo_turn=0)
        for r in ('R','R1','R2'):
            for z in ('entire','joint_loss','dd_day','dd_night','dd_joint'):
                push('risk',section='sleeve',book=k,scope=z,part=r,n=0,joint_days=0,
                     day=0,night=0,joint=0,rf_gap=0,entry_out=0,financial_out=0)
    for a,b in combinations(h.BOOKS,2):
        for p in ('R','R1','R2'):
            for basis in h.BASES:
                push('risk',section='base',a=a,b=b,basis=basis,part=p,
                     n=0,corr=None,joint_losses=0,loss_a=0,loss_b=0)
            for x,y in ((a,b),(b,a)):
                push('differences',a=x,b=y,part=p,k=0,entry_net=0,clean=0,reduced=0)
    return t


def test_print_all():
    t=fixture()
    sha={k:u.digest(blob) for p in ('R','R1','R2') for k,blob in u.marginal(t,p).items()}
    pages=v.pages(t,sha)
    assert len(pages)==7
    assert all(u.WARNING in raw.decode() and len(raw.splitlines())<=500 for raw in pages.values())
    assert '−2,169050/—' in pages['UNIT_R.md'].decode()


def test_reject_other_sha():
    with pytest.raises(AssertionError):
        u.corrected(dict(margins=list(dates())),'R',{'MARGIN_R_1.md':'0'*64})


@pytest.mark.parametrize('name,col,fn',[('clock','funding','shared'),('slices','dates','risk'),
    ('ticker_year','fee','names'),('composition','turn','ranks'),('risk','day','shared'),
    ('dd','sync','risk'),('tail','removed','ranks')])
def test_failure(name,col,fn):
    t=fixture()
    for row in t[name]:
        if col in row:
            row[col]+=1
    with pytest.raises(AssertionError):
        getattr(h,fn)(t)


def test_removing_negative_positive():
    assert h.extremes(-1,dict(A=0,B=-2,C=1))[:2]==['1/0/2','C']
