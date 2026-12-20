from fractions import Fraction as Q
import itertools
import pytest
import netflow as n


def test_identical_trade_tape():
    tapes=[x for _,x in n.example()]
    assert len({tuple((p,v) for a,b,v,p in t) for t in tapes})==1
    x,y,z=map(n.totals,tapes)
    assert x['p']==[300,260,230] and y['p']==[-300,-260,-230]
    assert x['oi']==y['oi']==600 and z['oi']==0
    assert z['matched']==300 and z['p']==[0,0,0]
    assert x['turnover']==y['turnover']==z['turnover']==30000


def test_exact_extremes():
    for _,deals in n.example():
        a=n.totals(deals)
        r=n.validate(a['p'],a['oi'],a['vol'])
        assert sum(r['bands'])==0 and r['matched']==a['matched']


def test_signed_tie():
    # Two equal, opposite accounts lie at the boundary of the top thirty.
    t=[(i,100+i,3,100) for i in range(14)]+[(28,300,4,100),(29,30,1,100)]
    # Only the last two are tied below the 30th, so split the seller of four into four.
    t=t[:14]+[(28,1000+i,1,100) for i in range(4)]+[(29,30,1,100)]
    sw=[(30,29,1,100)]
    assert n.totals(t)['p'][0]==5 and n.totals(t[:-1]+sw)['p'][0]==3
    assert n.totals(t)['oi']==n.totals(t[:-1]+sw)['oi']


def test_pv_is_not_position_price():
    t=[(0,1,1,100),(1,0,1,105)]
    # Account 0 has traded for net cash with no change in shares.
    assert sum((1 if a==0 else -1)*v for a,b,v,p in t)==0
    assert sum((1 if a==0 else -1)*v*p for a,b,v,p in t)==-5


@pytest.mark.parametrize('bad',[([1,0,0],1,2),([1,0,0],0,2),([2,-2,2],8,10),
    ([1,1,1],4,1),([0,0,0],0,0),([True,0,0],2,10)])
def test_bad(bad):
    with pytest.raises(ValueError):
        n.validate(*bad)


def test_all_small_balances():
    pairs=list(itertools.permutations(range(3),2))
    for ledger in itertools.product(pairs,repeat=4):
        t=[(a,b,i+1,100) for i,(a,b) in enumerate(ledger)]
        x=n.totals(t)
        y=n.validate(x['p'],x['oi'],x['vol'])
        expected=sum(min(sum(v for a,_,v,_ in t if a==k),
                         sum(v for _,b,v,_ in t if b==k)) for k in range(3))
        assert y['matched']==expected
        assert y['inventory']==1-Q(expected,10)
