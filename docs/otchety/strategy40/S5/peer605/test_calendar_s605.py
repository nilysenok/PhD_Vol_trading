"""Small groups constructed in memory. The observed years are intentionally sparse."""
import pytest
from peer605.matching import Checks,NAMES,STOCKS
from peer605.finance02 import grid,FIELDS


def calendar():
    days,by_ticker=[],[]
    for i,p in enumerate(NAMES):
        for y in range(2015,2022):
            for m in (1,9):
                q=f'{y}Q{1+(m-1)//3}'
                for kind,k in [('period',f'{y}-{m:02}'),('quarter',q)]:
                    days.append(dict(p=p,field=kind,key=k,**dict.fromkeys(FIELDS,'0'),dates='1',buy='0',sell='0'))
                for name in STOCKS:
                    by_ticker.append(dict(p=p,i=i,quarter=q,t=name,net='0'))
    return dict(days=days,ticker_quarter=by_ticker)


def apply(data):
    return grid(data,Checks().close,14)


def test_periods():
    assert apply(calendar())==dict(quarters=14,months=14,books=18,rows=4284)


@pytest.mark.parametrize('bad',['missing','swap','duplicate','column','month','ticker','amount','all'])
def test_bad_keys(bad):
    t=calendar()
    d,v=t['days'],t['ticker_quarter']
    if bad=='missing':
        del v[:17]
    if bad=='swap':
        for q in v[:17]:
            q['quarter']='2015Q2'
    if bad=='duplicate':
        v[0]=v[1]
    if bad=='column':
        d[1]['key']='2015Q2'
    if bad=='month':
        d[0]['key']='2015-04'
    if bad=='ticker':
        v.pop(0)
    if bad=='amount':
        d[0]['gn']='0.01'
    if bad=='all':
        del d[:2]
        del v[:17]
    with pytest.raises(ValueError):
        apply(t)
