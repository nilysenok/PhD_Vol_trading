"""Separate reference algorithm using exact rational prices and a streaming path."""
from collections import Counter
from fractions import Fraction
from math import ceil,isfinite


def solve(series):
    answers = dict(ALL=False,N=False,MA=False,A=False,TT=False,TZ=False,
                   BT=False,BZ=False,RC=False,C=False)
    grid = [None]*47
    next_start = 600
    for minute,start,high,low,finish,volume in series:
        if type(minute)!=int or minute<next_start or minute+10>1070:
            raise ValueError("time order")
        next_start = minute+10
        if not all(map(isfinite,(start,high,low,finish,volume))):
            raise ValueError("finite values")
        if not (low>0 and low<=finish<=high and low<=start<=high and volume>=0):
            raise ValueError("bar bounds")
        if minute%10==0:
            grid[(minute-600)//10] = tuple(Fraction(float(x)) for x in (high,low,finish,volume))
    invalid = [j for j,q in enumerate(grid) if q is None or q[3]==0]
    answers.update(missing=grid.count(None),zero=len(invalid)-grid.count(None),
                   first_bad=invalid[0] if invalid else -1)
    if invalid:
        return {**answers,"state":"NOT_READY"},[]
    upper = max(q[0] for q in grid[:12])
    lower = min(q[1] for q in grid[:12])
    answers.update(U=float(upper),F=float(lower))
    width = (upper-lower)/2
    if not width:
        return {**answers,"state":"FLAT"},[]
    right = grid[-1][2]>upper
    answers.update(state="READY",ALL=True,N=right)
    detail = []
    count,area = {},{}
    votes = 0
    ninth = -1
    first = last = release = -1
    attempts = 0
    peak = None
    prior = False
    for idx,bar in enumerate(grid):
        if idx<12:
            continue
        high,low,close,mass = bar
        group = "M" if idx<30 else "L"
        quote = (high+low+close)/3
        payment = quote*mass
        pair = tuple(ceil((price-upper)/width) for price in (quote,close))
        detail.append((idx,*pair,str(payment)))
        for location,cell in zip("TZ",pair):
            key = location+"_"+group
            count.setdefault(key,Counter())[cell] += 1
            area.setdefault(key,Counter())[cell] += payment
        above = close>upper
        if idx>=30 and above:
            votes += 1
            if votes==9:
                ninth = idx
        if above and not prior:
            last = idx
            attempts += 1
            if first<0:
                first = idx
                peak = high
        if first>=0 and release<0:
            if above:
                peak = max(peak,high)
            else:
                release = idx
                answers["E"] = float(peak)
        prior = above
    for code,data in (("T",count),("B",area)):
        for key,frequencies in data.items():
            ordered = sorted(frequencies,key=lambda k:(-frequencies[k],k))
            answers[code+key] = ordered[0]
            answers[code+key+"_ties"] = list(frequencies.values()).count(frequencies[ordered[0]])
        for suffix in "TZ":
            name = code+suffix
            answers[name] = right and answers[name+"_M"]<1 and answers[name+"_L"]>=1
    a,b = sorted((q[2] for q in grid[12:30]),reverse=True)[8:10]
    median = sorted((q[2] for q in grid[-17:]),reverse=True)[8]
    answers.update(M9=float(b),M10=float(a),L9=float(median),distance=float(median-upper),
                   votes=votes,vote9=ninth,last_vote=ninth==len(grid)-1,MA=right and votes>=9,
                   A=right and votes>=9 and (a+b)/2<=upper)
    recovery = right and 12<release<46
    answers.update(i=first,last=last,k=release,up=attempts,RC=recovery,
                   C=recovery and grid[-1][2]>peak)
    return answers,detail
