"""Artificial labels and ledger numbers only, without invoking any book."""
from collections import Counter,defaultdict
from dataclasses import replace
from datetime import date
from fractions import Fraction as Q
import math
import pytest

from capital05_money import WEIGHT
from r05_adapter import PAPERS
from s507.coverage import (MANDATORY,LABELS,MONEY,WIDE,Case,memberships,matched,
                           folds,check_folds,totals)
from s507.examples import assignment,dates
from s507.schema import DAY
from s507.test_calendar_s507 import D,D2,event


def trial():
    # The two Wednesdays differ only for the monthly levels. Both roles must agree.
    examples={(i,n):event(n,d) for i,d in enumerate((D,D2)) for n in range(1,18)}
    groups=defaultdict(list)
    for y in range(2015,2022):
        buys=Counter()
        for m in range(1,12,2):
            for i,d in enumerate(dates(y,m)):
                assert d.weekday()==2
                for j,p in enumerate(PAPERS):
                    s=examples[i,assignment(y,m,j)]
                    buys.update(s.decisions)
                    for key,base,k,length,side in memberships(s):
                        assert base in s.decisions
                        amount=-.001*WEIGHT
                        groups[1 if y<=2018 else 2,key].append(Case(
                            d,p,False,k,length,side,True,amount,amount,Q(amount),0.,-amount,0.))
        assert tuple(buys[k] for k in DAY)==(180,48,24,156,84,60,72,12,42,144,12,168)
    assert len(groups)==40 and len(MANDATORY)==14 and len(LABELS)==20
    assert (len(MONEY),len(WIDE))==(25,16)
    return groups


def test_support():
    seen=defaultdict(list)
    groups=trial()
    for (part,label),records in groups.items():
        full=matched(label,records)
        assert all(r.complete for r in records)
        others={k:matched(label,v) for k,v in folds(records,part)}
        check_folds(full,others,part)
        for k,r in [('all',full),*others.items()]:
            assert r['status']=='SUPPORTED' and r['deltas'][0]['signs']==[0,0,0]
            bucket='all' if k=='all' else 'year' if k.isdigit() else 'name'
            for s in r['groups']:
                assert s['weighted']['mass']==str(r['weight'])
                assert s['before']['n']==s['kept']['n']+s['lost']['n']
                seen[part,bucket].append((r['weight'],s['kept']['dates'],s['kept']['tickers']))
    minima={k:tuple(map(min,zip(*v))) for k,v in seen.items()}
    assert minima=={(1,'all'):(40,48,16),(2,'all'):(30,36,15),
                    (1,'year'):(30,36,11),(2,'year'):(20,24,10),
                    (1,'name'):(36,42,15),(2,'name'):(28,32,14)}
    assert sum(map(len,seen.values()))==1720  # 860 records * 2 sides, one simulated mode


def make(index,group,bp=0,paper=0):
    day=date(2016,1,4+index)
    income=float(bp*WEIGHT/10000)
    return Case(day,PAPERS[paper],False,4,0,group,True,income,income,Q(income),
                income+0.001*WEIGHT,0.001*WEIGHT,0.0001*WEIGHT)


def test_levels_and_signs():
    rows=[make(0,1,-1),make(1,1,-3),make(2,0,-4),make(3,0,-8)]
    r=matched('A_J',rows)
    assert r['status']=='INSUFFICIENT' and r['weight']==2
    assert r['deltas'][0]['signs']==[1,1,1]
    for g,x in zip(r['groups'],(-6,-2)):
        for t in ('before','kept','weighted'):
            assert math.isclose(10000*Q(g[t]['levels']['money']),x)
            assert math.isclose(10000*Q(g[t]['levels']['x']),x-1)
        assert g['lost']['levels'] is None
    t=matched('A_J',[make(0,1),replace(make(1,0),money=-1e-17,exact=Q(1,10**18))])
    assert t['deltas'][0]['signs']==[1,0,-1] and not t['deltas'][0]['agreement']


def test_missing_and_fractional():
    a,b,c,d=make(0,1,1),make(1,1,5),make(2,0,-1),make(3,0,3,1)
    for alter in [dict(p=PAPERS[1]),dict(day=date(2017,1,2)),dict(j=3),dict(early=True)]:
        r=matched('A_J',[a,replace(c,**alter)])
        assert r['weight']==0 and r['values'] is None and r['deltas'] is None
        assert totals(r)==(Q(),)*10
    assert matched('B_R',[replace(a,length=4),replace(c,length=5)])['weight']==0
    assert matched('B_R',[])['groups'][1]['weighted']['levels'] is None
    allrows=[a,replace(b,complete=False),c,d]
    usual=matched('A_J',allrows)
    partial=matched('A_J',[r for r in allrows if r.complete])
    assert usual['groups'][0]['lost']['n']==1 and usual['weight']==partial['weight']==1
    assert math.isclose(10000*Q(usual['values'][1][0]),3)
    assert math.isclose(10000*Q(partial['values'][1][0]),1)


def test_exclusion_bounds_and_mislabels():
    rows=[make(0,1),make(1,0)]
    full=matched('A_J',rows)
    others={k:matched('A_J',s) for k,s in folds(rows,1)}
    check_folds(full,others,1)
    for wrong in [dict(others,extra=full),dict(others,**{'2016':full}),
                  dict(others,**{PAPERS[0]:full})]:
        with pytest.raises(ValueError):
            check_folds(full,wrong,1)
    for bad in (rows*2,[replace(rows[0],length=3)], [replace(rows[0],group=2)],
                [replace(rows[0],fee=float('inf'))], [replace(rows[0],j=0)],
                [replace(rows[0],day=date(2019,1,1)),rows[1]]):
        with pytest.raises(ValueError):
            matched('A_J',bad)
    with pytest.raises(ValueError):
        list(folds(rows,2))
