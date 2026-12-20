"""Fictional 84-month grids and controls. No file access."""
from itertools import product

import pytest

from peer606.charges import check_trade,compare_days,verify_amounts
from peer606.invariants import Compare
from peer606.mock_packet import fake
from peer606.public_checks import validate, verify_count, PREVIOUS, COUNT, check_calendar
from peer606.reconcile import TICKERS
from peer606.test_charges_s606 import books, example
from peer606.universe import BOOKS, arrange


def counter():
    return dict(event='PASS',previous=PREVIOUS,current=dict(S5=9743,S6=11287),
                N=COUNT,publications=[dict(role=r,strategy='S6',files=613,charged=n,
                ids=[r+str(j) for j in range(26)]) for r,n in [('author',508600320),
                ('independent',575717376)]])


def filled():
    d=fake(True)
    for row in d['masks']:
        row.update(N=str(COUNT),corrected=row['L'])
    original={(r['p'],r['field']):r for r in d['days']}
    for p in BOOKS:
        def add(f,v):
            row=dict.fromkeys(original[p,f],'0')
            row.update(p=p,field=f,key=v)
            d['days'].append(row)
        for k in range(2,13):
            add('month',str(k))
        for y in range(2015,2022):
            for m in range(1,13):
                if m!=2:
                    add('period',f'{y}-{m:02}')
            for n in range(2,5):
                add('quarter',f'{y}Q{n}')
    for i,t,y,n in product(range(25),TICKERS,range(2015,2022),range(2,5)):
        row=dict.fromkeys(d['ticker_quarter'][0],'0')
        row.update(p=BOOKS[i],i=str(i),t=t,quarter=f'{y}Q{n}')
        d['ticker_quarter'].append(row)
    for row in d['support']:
        if row['center'][-1]=='C':
            row.update(dates=20,tickers=5,status='PASS')
    for row in d['tests']:
        if row['center']=='C':
            row['stage']='REJECT'
    return d


@pytest.mark.parametrize('bad',['prior','id','n','sum','role','charged','count','size'])
def test_bad_chain(bad):
    c=counter()
    if bad=='prior':
        c['previous']='e'*64
    elif bad=='id':
        c['publications'][1]['ids'][1]=c['publications'][0]['ids'][0]
    elif bad=='n':
        c['N']+=1
    elif bad=='sum':
        c['current']['S5']+=1
        c['current']['S6']-=1
    elif bad=='role':
        c['publications'].reverse()
    elif bad=='charged':
        c['publications'][0]['charged']+=4096
    elif bad=='count':
        c['publications'].pop()
    else:
        c['publications'][1]['files']-=1
    with pytest.raises(ValueError):
        verify_count(c)


def test_all_periods():
    data=filled()
    r=validate(data,counter())
    assert r['calendar']==(84,28) and len(r['tests'])==124
    assert r['decisions']['C']['stage']=='REJECT'
    assert r['decisions']['A']['stage']=='INSUFFICIENT'
    assert len(r['decisions']['A']['absent'])==1
    assert r['day']['B/R']['buys']==14
    assert r['night']['E_C/R']['buys']==7 and r['costs']['E_CU/R']['buys']==14
    assert len(r['pairs'])==86 and len(r['costs'])==75
    data['masks'][0]['N']='20978'
    with pytest.raises(ValueError,match='search count'):
        validate(data,counter())


def test_shifted_quarter():
    d=arrange(filled())
    d['days']['C','quarter','2014Q4']=d['days'].pop(('C','quarter','2021Q4'))
    with pytest.raises(ValueError,match='R coverage'):
        check_calendar(d)


def test_entry_carried_and_open():
    rows,e,daily=books()
    check=Compare()
    for part,change in [('R1',-.01),('R2',.01)]:
        for term in ('b','net','xs'):
            rows['A',part,'all']['daily_'+term]+=change
            daily['A',part][term]+=change*17
    compare_days(rows,daily,check)
    verify_amounts(rows,check)
    row=example(3,1)
    assert check_trade(row,check,'open')['cost']==pytest.approx(25/3)
    row['sides']=6
    with pytest.raises(ValueError,match='actual sides'):
        check_trade(row,check,'unrealized')
