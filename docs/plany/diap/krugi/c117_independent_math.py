"""Literal enumeration of exact integer pair/triple weights, no native arithmetic."""
from fractions import Fraction
from itertools import combinations
import json,math


def threshold(q):
    if type(q) is not tuple or len(q)!=2 or any(type(v) is not int for v in q) or q not in ((0,1),(-1,10),(1,10)):
        raise ValueError('Unknown fixed q')
    return Fraction(*q)


def statistics(raw,bars,mechanism):
    if type(mechanism) is not int or mechanism not in (1,2,3):raise ValueError('Unknown mechanism')
    if len(bars)<(2 if mechanism==1 else 3):raise ValueError('Short shape')
    prices=[];volumes=[]
    for i in bars:
        row=raw.iloc[i];h,l,c,v=(float(row[z]) for z in ('high','low','close','volume'))
        p=((h+l)+c)/3.
        if not math.isfinite(p) or p<=0 or not math.isfinite(v) or v<=0:raise ValueError('Bad typical price/volume')
        prices.append(p);volumes.append(v)
    pairs=[v.as_integer_ratio() for v in volumes];scale=max(b for a,b in pairs)
    weights=[a*(scale//b) for a,b in pairs];mass=score=0;degree=2 if mechanism==1 else 3
    for idx in combinations(range(len(bars)),degree):
        first,last=idx[0],idx[-1]
        if degree==3:
            middle=prices[idx[1]]
            if not (middle<min(prices[first],prices[last]) if mechanism==2 else middle>max(prices[first],prices[last])):continue
        weight=math.prod(weights[j] for j in idx);mass+=weight
        score+=weight*((prices[last]>prices[first])-(prices[last]<prices[first]))
    return dict(M=str(Fraction(mass,scale**degree)),S=str(Fraction(score,scale**degree)),
        bars=[int(i) for i in bars],prices=[p.hex() for p in prices],weights=[v.hex() for v in volumes])


def admitted(stats,q=(0,1)):
    q=threshold(q);m,s=(Fraction(stats[k]) for k in ('M','S'))
    return bool(m>0 and s>q*m)


def canonical(stats):return json.dumps(stats,sort_keys=True,separators=(',',':'),allow_nan=False)
