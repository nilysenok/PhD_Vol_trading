from dataclasses import replace
from fractions import Fraction as Q
import math
import pandas as pd
import pytest

from r05_adapter import PAPERS,TRADE,END
from s506.coverage import Case, folds, matched
from s506.engine import recover, group, sparse
from s506.schema import Signal, Snapshot
from s506.test_calendar_s506 import D,event


def example():
    return [Case(d,p,False,0,1,j,0.,0.,Q(0))
            for i,d in enumerate(pd.bdate_range(D,periods=40).date)
            for p in PAPERS[:5] for j in (i%2,)]


def test_null_zero_and_signs():
    a=example()
    result=matched('A_T',a)
    assert result['status']=='SUPPORTED' and result['weight']==100
    assert result['deltas'][0]['signs']==[0,0,0]
    assert matched('A_T',a[::-1])==result
    for v in [-1,1]:
        b=[replace(r,money=math.nextafter(0.,float(v))) if r.group else r for r in a]
        diff,=matched('A_T',b)['deltas']
        assert diff['signs']==[v,0,0] and not diff['agreement']
    for b in ([],a[:5],[replace(r,early=bool(r.group)) for r in a]):
        m=matched('A_T',b)
        assert m['deltas'] is m['values'] is None and m['status']=='INSUFFICIENT'
    for k,b in folds(a,1):
        m=matched('A_T',b)
        assert (m['status']=='INSUFFICIENT')==(k in ['2015',*PAPERS[:5]])


def test_wrong_parts():
    a=example()
    with pytest.raises(ValueError):
        matched('B_G',a+[a[-1]])
    with pytest.raises(ValueError):
        matched('B_G',a+[replace(a[-1],day=D.replace(year=2020))])
    with pytest.raises(ValueError):
        list(folds(a,2))


def test_calendar_recovery():
    nil=Signal(Snapshot(missing=511),())
    yes=event(3)
    sample=[(d,p,yes if d==D else nil,nil) for d in pd.bdate_range(TRADE,END).date for p in PAPERS]
    context,plans=sparse(sample)
    recovered=recover(context,plans)
    assert len(recovered)==31042 and group(recovered)['B','IRAO']==(D,)
    # One row missing or altered, despite unchanged calendar length.
    idx=context.index[(context.date==str(D)) & (context.ticker=='IRAO')][0]
    plans['B'].at[idx,'permission']=False
    with pytest.raises(ValueError):
        recover(context,plans)
    plans['B'].at[idx,'permission']=True
    with pytest.raises(ValueError):
        recover(context,dict(plans,B=plans['B'].iloc[::-1]))
    with pytest.raises(ValueError):
        recover(context,dict(plans,B=plans['B'].iloc[1:]))
