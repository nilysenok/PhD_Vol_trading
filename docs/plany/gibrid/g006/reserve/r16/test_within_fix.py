"""R16-B synthetic only; direct per-security formula without project files."""
from decimal import Decimal,localcontext
from fractions import Fraction
from collections import defaultdict
from within_fix import name_within
from numeric import I,total


def fixture():
    rows=[]
    for j in range(17):
        n=1+(j%2)
        for k in range(n):
            rows.append(dict(ticker='T%02d'%j,tp='2016-02-%02d'%(4+k),
                             y=1.+j/7+k/9,W=0.8+j/31,R=1.9-j/29+k/6,
                             num='1',den=str(17*n)))
    return rows


def direct(rows):
    out=defaultdict(Decimal)
    with localcontext() as c:
        c.prec=120
        groups=defaultdict(list)
        for r in rows:
            groups[r['tp']].append(r)
        for values in groups.values():
            data=[]
            for r in values:
                w=Decimal(r['num'])/Decimal(r['den'])
                y=Decimal.from_float(r['y'])
                b,f=Decimal.from_float(r['W']),Decimal.from_float(r['R'])
                data.append((r['ticker'],w,y/b,y/f))
            mass=sum(w for name,w,zw,zr in data)
            bw=sum(w*zw for name,w,zw,zr in data)/mass
            br=sum(w*zr for name,w,zw,zr in data)/mass
            for name,w,zw,zr in data:
                a,b=zw/bw,zr/br
                out[name]+=w*((a-a.ln()-1)-(b-b.ln()-1))
    return out


def test_full_per_name_direct_formula():
    rows=fixture()
    v=name_within(rows,'W','R')
    expected=direct(rows)
    for k in v:
        assert v[k].lo < expected[k] < v[k].hi


def test_linear_part_is_nonzero_per_name():
    from expression import evaluate
    rows=fixture()
    values=name_within(rows,'W','R')
    with localcontext() as c:
        c.prec=120
        group=[r for r in rows if r['tp']=='2016-02-04']
        w=[Fraction(int(r['num']),int(r['den'])) for r in group]
        q=lambda x:Fraction.from_float(x)
        bw=sum(a*q(r['y'])/q(r['W']) for a,r in zip(w,group))/sum(w)
        br=sum(a*q(r['y'])/q(r['R']) for a,r in zip(w,group))/sum(w)
        r=group[0]; a=w[0]
        ratio=(q(r['y'])/q(r['R'])/br)/(q(r['y'])/q(r['W'])/bw)
        log_only=evaluate(0,[(a,ratio)])
        assert values['T00'].hi < log_only.lo or log_only.hi < values['T00'].lo


def test_sum_and_same_forecast():
    rows=fixture()
    value=name_within(rows,'W','R')
    expected=direct(rows)
    with localcontext() as c:
        c.prec=120
        e=sum(expected.values())
    v=total(value.values())
    assert v.lo < e < v.hi
    for r in rows:r['R']=r['W']
    assert all(v.sign()==0 for v in name_within(rows,'W','R').values())


def test_power_two_scaling_and_shared_price_factor():
    rows=fixture()
    original=name_within(rows,'W','R')
    scaled=[dict(r,y=r['y']*8,W=r['W']*8,R=r['R']*8) for r in rows]
    result=name_within(scaled,'W','R')
    for k in result:
        assert result[k].bounds()==original[k].bounds()
    for r in rows:r['R']=r['W']*2
    assert all(v.sign()==0 for v in name_within(rows,'W','R').values())
