"""Literal exact binary-rational turnover comparisons, independent of source/book."""
from fractions import Fraction
import json
import math


def threshold(q):
    if type(q) is not tuple or len(q)!=2 or any(type(v) is not int for v in q) or q not in ((3,5),(1,2),(7,10)):
        raise ValueError('Unknown fixed q')
    return Fraction(*q)


def statistics(raw,bars,level,close):
    if len(bars)<2:raise ValueError('Need two positive-volume observations')
    prices=[];weights=[]
    for i in bars:
        row=raw.iloc[i]
        high,low,c,v=(float(row[k]) for k in ('high','low','close','volume'))
        price=((high+low)+c)/3.
        if not math.isfinite(price) or price<=0 or not math.isfinite(v) or v<=0:raise ValueError('Invalid typical price/volume')
        prices.append(price);weights.append(Fraction.from_float(v))
    k=len(bars)//2;left=sum(weights[:k],Fraction());right=sum(weights[k:],Fraction())
    belowclose=sum((v for p,v in zip(prices,weights) if p<close),Fraction())
    belowlevel=sum((v for p,v in zip(prices,weights) if p<level),Fraction())
    pair=sum((weights[i]*weights[j] for i in range(k) for j in range(k,len(bars)) if prices[i]<prices[j]),Fraction())
    return dict(V=str(left+right),F=str(left),G=str(right),D=str(belowclose),L=str(belowlevel),P=str(pair),
        bars=[int(i) for i in bars],prices=[p.hex() for p in prices])


def admitted(stats,close,level,mechanism,q=(3,5)):
    q=threshold(q)
    if type(mechanism) is not int or mechanism not in (1,2,3):raise ValueError('Unknown mechanism')
    v,f,g,d,l,p=(Fraction(stats[k]) for k in ('V','F','G','D','L','P'))
    return bool(d>q*v if mechanism==1 else p>q*f*g if mechanism==2 else l>q*v and close>level)


def canonical(stats):return json.dumps(stats,sort_keys=True,separators=(',',':'),allow_nan=False)
