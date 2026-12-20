"""Yesterday's range and today's return. All comparisons use integer distances."""
from fractions import Fraction
from math import isfinite
from units01 import require

BRANCHES = "ALL IN BOUNCE EARLY A UPPER B BASE EQ C".split()
INDICES = "j last_only inside middle above first_q first_z".split()


def inspect(tape,start,prefix):
    grid = range(start,1070,10)
    bars = {}
    prev = start-10
    for at,o,h,l,c,v in tape:
        require(type(at) is int and prev+10<=at<=1060,"start or overlap")
        require(all(isfinite(x) for x in (o,h,l,c,v)) and
                0<l<=min(o,c)<=max(o,c)<=h and v>=0,"OHLCV")
        prev = at
        if at in grid:
            bars[at] = o,h,l,c,v
    missing = [i for i,t in enumerate(grid) if t not in bars]
    empty = [i for i,t in enumerate(grid) if t in bars and not bars[t][-1]]
    fields = {prefix+"missing":len(missing),prefix+"zero":len(empty),
              prefix+"first_bad":min(missing+empty,default=-1)}
    return fields,list(bars.values()) if not missing and not empty else []


def scaled(values):
    ratios = [float(x).as_integer_ratio() for x in values]
    base = max(d for _,d in ratios)
    return [n*(base//d) for n,d in ratios],base


def solve(yesterday,today):
    y,previous = inspect(yesterday,900,"e_")
    d,current = inspect(today,600,"")
    result = dict.fromkeys(BRANCHES,False)
    result.update(**y,**d,state="NOT_READY")
    detail = []
    if not previous or not current:
        return result,detail
    f,u = min(x[2] for x in previous),max(x[1] for x in previous)
    result.update(F=f,U=u)
    if f==u:
        result.update(state="FLAT")
        return result,detail
    o,h,l,c,v = zip(*current)
    values,scale = scaled((*h,*l,*c,f,u))
    peaks,lows,closing = values[:47],values[47:94],values[94:141]
    lo,hi = values[-2:]
    end = closing[-1]
    j = next((i for i,x in enumerate(closing[:-1]) if x<lo),-1)
    inside = lo<=end<=hi
    high = inside and 2*end>=hi+lo
    b = inside and j>=0
    early = b and j==0
    result.update(ALL=True,IN=inside,BOUNCE=b,EARLY=early,A=early and o[0]<f,
                  UPPER=high,B=high and b,state="READY",j=j,gap=o[0]<f,lower=c[0]<f,
                  last_only=46 if j<0 and end<lo else -1,
                  quarter=min(3,(end-lo)*4//(hi-lo)) if inside else -1,
                  distance=str(Fraction(end-lo,hi-lo)))
    if j<0:
        return result,detail
    for name,predicate in (("inside",lambda x:lo<=x<=hi),("middle",lambda x:2*x>=hi+lo),
                           ("above",lambda x:x>hi)):
        result[name] = next((i for i in range(j+1,47) if predicate(closing[i])),-1)
    weights,basis = scaled(v)
    area = cost = total = 0
    low_count = high_count = 0
    for i in range(j,47):
        value = peaks[i]+lows[i]+closing[i]
        area += weights[i]
        cost += weights[i]*value
        total += value
        low_count += value<3*lo
        high_count += value>3*hi
        if i==j:
            result["BASE"] = b and value<3*lo
        q = int(cost>3*hi*area)-int(cost<3*lo*area)
        z = int(total>3*hi*(i-j+1))-int(total<3*lo*(i-j+1))
        if not q:
            result.setdefault("first_q",i)
        if not z:
            result.setdefault("first_z",i)
        detail.append((i,str(Fraction(value,3*scale)),str(Fraction(weights[i],basis)),q,z))
    result.update(C=result["BASE"] and not q,EQ=result["BASE"] and not z,
                  q_side=q,z_side=z,q_exact=str(Fraction(cost,3*scale*area)),
                  z_exact=str(Fraction(total,3*scale*(47-j))),
                  max_share=str(Fraction(max(weights[j:]),area)),below=low_count,over=high_count)
    return result,detail
