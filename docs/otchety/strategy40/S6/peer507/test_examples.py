"""Non-market cases for the distinction between avoided losses and realized premiums."""
from fractions import Fraction as F
from decimal import Decimal as D
from itertools import product
from math import exp, log
import pytest
from examples import trial, certify, resolve, CODES, WITNESS


def rules(p,w=104,t=99,m=102,r=104,v=99.75,n=104,j=101,prev=99.75,o=97):
    return resolve(p,w,t,m,r,v,n,j,prev,o)[0]


def test_trials():
    rows,diff = certify()
    assert diff==[("BR","B2")]
    assert len(rows)==40
    for start,limits in [(2015,[40,48,16,30,36,11,36,42,15]),(2019,[30,36,15,20,24,10,28,32,14])]:
        group=[r[2:] for r in rows if r[1]==start]
        assert list(map(min,zip(*group)))==limits
    for label in WITNESS:
        for period in (2015,2019):
            item,=[r for r in rows if r[0]==label and r[1]==period]
            assert item[3]>=20 and item[4]>=5


def test_panel_counts():
    allrows=list(trial())
    for y in range(2015,2022):
        sample = [z for d,t,n,v,(z,g) in allrows if d.year==y]
        assert [sum(z[k] for z in sample) for k in CODES]==[180,48,24,156,84,60,72,12,42,144,12,168]


@pytest.mark.parametrize("p,q,x,y",[
    ([101,99,99,103,103,103],0,1,0),([101,103,101,103,103,103],1,0,1),
    ([99,99,99,103,103,103],1,1,1),([99,99,99,101,101,102],1,0,0),([99]*6,0,0,0)])
def test_two_days(p,q,x,y):
    z=rules(p,j=102)
    assert (z["Q"],z["A2"],z["C2"])==(q,x,y)


@pytest.mark.parametrize("low,prev,side",[(94,99.75,"BR"),(96,99,"B2")])
def test_pivot(low,prev,side):
    v=F(104+low+prev)/3
    r=rules([98,99.5,99.5,103,103,103],v=v,prev=prev)
    assert r[side] and r["BR"]!=r["B2"]


@pytest.mark.parametrize("p,ar", [([99,99,99,103,103,103],False),([102,99,99,105,105,105],True)])
def test_shift(p,ar):
    r=rules(p,w=105)
    assert r["AR"]==ar and r["A2"]!=ar


@pytest.mark.parametrize("p,o,q,by,b", [
    ([101]*6,100,1,0,0),([99,99.5,101,101,101,101],101,0,0,0),
    ([99,101,101,101,101,101],97,1,1,0),([99,99.5,101,101,101,101],97,1,1,1),
    ([99,99,99,101,101,101],97,1,1,0),([99,99,99,99,99,101],97,0,0,0),
    ([99,99,99,99,101,100],97,0,0,0),([99,99,99,99,101,101],97,1,1,0)])
def test_edges(p,o,q,by,b):
    z=rules(p,o=o)
    assert (z["Q"],z["BY"],z["B"])==(q,by,b)


def test_logic():
    for path in product([99,100,101,102,103],repeat=6):
        z=rules(path,j=102)
        assert not z["Q"] or not z["A2"] or z["C2"]
        assert not z["CR"] or z["C2"]
        assert not z["B"] or z["BY"]
        assert not z["BY"] or z["Q"]
        assert not z["C"] or z["Q"]
        assert not z["A"] or z["AJ"]


@pytest.mark.parametrize("left,right",[(6,-4),(-1,-5),(15,0),(15,12)])
def test_conditional(left,right):
    # Gross in bps per unit. Center keeps one purchase; its control adds one.
    a,b = left-10,right-10
    assert a-(a+b)==-b
    assert a-b==left-right
    assert a-(a+b)==-right+10
    if left==6:
        assert a-b>0 and -b>0 and a<0
    if right==12:
        assert a>0 and a-b>0 and -b<0


def test_unmatched_changes_sign():
    # 5 names with 4 dates per side and one unpaired stratum. All net in bps.
    kept = [-1]*20
    omitted = [-3]*20
    extra = [25]*10
    assert sum(kept)>sum(omitted) and sum(kept)<0
    assert sum(kept+extra)>0 and sum(kept+extra)>sum(kept+extra+omitted)


def test_capacity():
    # Denied entry after a losing position destroys the initial nesting.
    debit = F(2000,2001)*(1+F(5,10000))
    assert debit==1
    assert 1-F(1,100)<debit<=1
    # In the previous period a superset had an extra losing daytime purchase.
    # For this period the extra prior loss can deny a shared profitable trade.
    def filled(cash, edges):
        net = F(0)
        live = []
        for i,edge in enumerate(edges):
            if edge is not None and cash>=debit:
                cash += edge
                net += edge
                live.append(i)
        return net,live
    select,sa = filled(F(1),[None,F(2,100)])
    broad,sb = filled(F(1),[-F(1,100),F(2,100)])
    assert sa==[1] and sb==[0] and select-broad==F(3,100)
    assert select-broad!=-broad


def test_diagnostic():
    assert D("0.018")*7*17*10000*2001/2000==D("21430.71")
    assert log(100.10/100)<0.001 and 100.10<100*exp(0.001)<100.11
    margin = [(12-10-1),(13-10-4)]
    assert max(margin)==margin[0] and margin[1]<0
    costs = [F(1,5),F(2,5)]
    assert max(1,sum(costs))<max(1,costs[0])+max(0,costs[1])


def test_marginal_funding():
    # Prior carry sets a floor of 1 in an evening book, 0 in a separate day book.
    before,overnight,morning = F(1),F(1,5),F(2,5)
    alone = max(0,morning)
    extra = max(before,overnight+morning)-max(before,overnight)
    assert extra==0 and alone==morning
    assert -alone<0 and -extra==0


@pytest.mark.parametrize("move",[-6,-1,0,1,6])
def test_one_more_day(move):
    # Finite group, negative fee kept explicit and integral in nominal bps.
    first,second,fee = 12,13,10
    a = [first-fee,second-fee]
    b = a+[move-fee]
    freq = F(len(a)-len(b),2)*(F(sum(a),len(a))+F(sum(b),len(b)))
    quality = F(len(a)+len(b),2)*(F(sum(a),len(a))-F(sum(b),len(b)))
    assert freq+quality==sum(a)-sum(b)==fee-move


@pytest.mark.parametrize("low,previous,c1,v,br,b2", [
    (94,99.75,98,99.5,1,0),(94,99.75,99.5,100,0,1),(94,99.75,99.25,99.75,1,0),
    (94,99.75,98,100,1,1),(94,99.75,98,99.25,0,0),
    (95.5,99,98,99.5,0,1),(96,99,98,99.5,0,1)])
def test_extension(low,previous,c1,v,br,b2):
    bars=[c1,v,v,103,103,103]
    sig=rules(bars,v=F(104+low+previous)/3,prev=previous)
    assert (sig["BR"],sig["B2"])==(br,b2)


def test_extension_cost():
    gross=[9,7,6,2]
    net=[z-10 for z in gross]
    delta=sum(net[:2])-sum(net)
    assert -sum(gross[2:])==-8 and delta==12
    assert F(20,delta)==F(5,3) and sum(net[:2])==-4
    assert (sum(net[:2])-sum(net[2:]))/2==4
    assert max(1,F(1,10)+F(7,10))-max(1,F(1,10))==0


def test_extension_weight():
    raw=[(2,4,1),(3,5,-2),(1,3,7)]
    weights=[min(a,b) for a,b,v in raw]
    top=[min(a,b)*v for a,b,v in raw]
    assert [sum(weights)-w for w in weights]==[4,3,5]
    assert [sum(top)-k for k in top]==[1,9,-4]
    assert sum(weights)==6 and sum(top)==3
