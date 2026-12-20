from datetime import date,timedelta
import math
import pytest

from capital05_money import WEIGHT
from s507.examples import stamp
from s507.limits import Load,Day,Bar,charges,choices,best,target

D=date(2018,12,31)
R=date(2019,1,2)
X=WEIGHT


def test_allocation():
    a,b,c=(True,stamp(D,51)),(False,stamp(R,8)),(True,stamp(R,51))
    day=Day(10,0.001)
    inputs={b:Load(0,7),a:Load(1,1)}
    split,cost,delta=charges(day,inputs,{a})
    assert split[b]==0. and split[a]==cost and math.isclose(delta,0.0003*X)
    assert charges(day,inputs,{b})[-1]==0.
    assert charges(day,inputs,{a,b})[-1]==cost
    assert list(charges(day,{**inputs,c:Load(0,2)},set())[0])==[a,c,b]
    with pytest.raises(ValueError):
        charges(day,{a:Load(1,1),c:Load(1,2)},{a})


def same(prices,base=Load(),rate=0.,sold=True,**kw):
    tape=[Bar(stamp(D,8+i),v,v) for i,v in enumerate(prices)]
    return list(choices(tape,{D:Day(47,rate,base)},sold,**kw))


def test_upper():
    out=best(same([100,100.09,100.1,100.1,99]))
    assert out['observed']==4 and out['price'].index==out['net'].index==2
    assert out['net'].amount.net<0 and out['net'].amount.ratio<1
    assert out['actual'].index==4 and out['hold'] is None
    assert best(same([100,100*math.exp(.00101)]))['net'].amount.net>0
    assert target(0,7,0.) is None
    for n in (100,1000):
        assert math.isclose(target(n,7,.001*X*n),10+21430.71/n)
        assert math.isclose(target(n,7,.001*X*n,0.126*17),10.)


def test_horizon():
    q=best(same([100],sold=False))
    assert q['observed']==0 and q['gross'] is q['net'] is q['x'] is None
    assert q['hold'].amount.net==-.0005*X
    tape=[Bar(stamp(D,8),100,104,999),Bar(stamp(D,45),102,105)]
    o=best(list(choices(tape,{D:Day(47,0.)},False)))
    assert not o['upper_gross'].sale and o['gross'].price==math.log(1.02)
    assert o['hold'].price==math.log(1.05) and o['hold'].dividend==0.


def test_ranking_and_netting():
    # 12 versus 13 bp. Mean use is one bar on D, incoming on R.
    tape=[Bar(stamp(D,8),100,100),Bar(stamp(D,9),100*math.exp(.0012),100),
          Bar(stamp(R,1),100*math.exp(.0013),100)]
    charges={D:Day(2,.0002),R:Day(47,.0002)}
    v=list(choices(tape,charges,True))
    o=best(v)
    assert o['gross'].index==2 and o['net'].index==2 and o['x'].index==1
    assert math.isclose(10000*v[0].amount.x/X,1.)
    assert math.isclose(10000*v[1].amount.x/X,-1.)
    expected=X*math.log(tape[1].opening/100)+X*math.log(100/tape[1].opening)
    assert v[0].parts[1].gross==0 and v[1].parts[0].gross==expected
    assert best(v,1)['gross'].index==1 and best(v,2)['gross'].index==2
    assert math.isclose(v[1].amount.rf,X*.0004)
    for before,after,fee in [(True,False,0.),(False,True,0.),(True,True,-.001)]:
        other=same([100,102],prior=before,following=after)
        assert math.isclose(other[-1].amount.fee,fee*X)
    assert same([100,102],Load(1,4),rate=.001)[-1].amount.rf==0


def test_ex_date():
    tape=[Bar(stamp(D,8),100,100),Bar(stamp(D,45),103,101),
          Bar(stamp(R,1),102,110,.03)]
    v=list(choices(tape,{D:Day(47,0.),R:Day(47,.0001)},True))
    assert v[0].dividend==0. and v[1].dividend==(X*.87)*.03
    assert best(v)['price'].index==1 and best(v)['gross'].index==2
    assert math.isclose(v[1].parts[1].gross,X*math.log(102/101)+v[1].dividend)


@pytest.mark.parametrize('bad',[[],[Bar(stamp(D,8),100,100)],[Bar(stamp(D,8),0,100)]*2,
                                [Bar(stamp(D,8),100,100),Bar(stamp(R,1),100,100)]])
def test_bad_marks(bad):
    with pytest.raises(ValueError):
        list(choices(bad,{D:Day(47,0.)},True))
