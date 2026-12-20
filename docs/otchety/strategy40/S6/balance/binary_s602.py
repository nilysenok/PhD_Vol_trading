"""One paper and date. Integer arithmetic after normalizing binary64 units."""
from fractions import Fraction
from math import isfinite
from units01 import require

SLOTS = range(600,1070,10)
BRANCHES = "ALL N MA A TT BT TZ BZ RC C".split()


def ceiling(a,b):
    return -((-a)//b)


def scaled(values):
    ratios = [float(x).as_integer_ratio() for x in values]
    base = max(d for _,d in ratios)
    return [n*(base//d) for n,d in ratios],base


def winners(offsets,jumps,cash,d,group):
    amounts = {}
    counts = {}
    for i in offsets:
        cell = jumps[i]
        amounts[cell] = amounts.get(cell,0)+cash[i]
        counts[cell] = counts.get(cell,0)+1
    fields = {}
    for code,totals in (("T",counts),("B",amounts)):
        top = max(totals.values())
        ties = [k for k in totals if totals[k]==top]
        prefix = code+d+"_"+group
        fields[prefix] = min(ties)
        fields[prefix+"_ties"] = len(ties)
    return fields


def solve(tape):
    """Return one decision and exact placements for the 35 post-morning bars."""
    raw = {}
    prev = 590
    for at,o,h,l,c,v in tape:
        require(type(at) is int and prev+10<=at<=1060,"start or overlap")
        require(all(isfinite(x) for x in (o,h,l,c,v)) and
                0<l<=min(o,c)<=max(o,c)<=h and v>=0,"OHLCV")
        prev = at
        if at in SLOTS:
            raw[at] = h,l,c,v
    missing = [i for i,t in enumerate(SLOTS) if t not in raw]
    empty = [i for i,t in enumerate(SLOTS) if t in raw and not raw[t][3]]
    out = dict.fromkeys(BRANCHES,False)
    out.update(state="NOT_READY",missing=len(missing),zero=len(empty),
               first_bad=min(missing+empty,default=-1))
    if missing or empty:
        return out,[]
    hi,lo,c,v = zip(*raw.values())
    u,f = max(hi[:12]),min(lo[:12])
    out.update(U=u,F=f)
    if f==u:
        out.update(state="FLAT")
        return out,[]
    out.update(ALL=True,state="READY",N=c[-1]>u)
    middle = sorted(c[12:30])
    late = sorted(c[30:])
    ninth = [i for i in range(30,47) if c[i]>u]
    m9,m10 = middle[8:10]
    out.update(M9=m9,M10=m10,L9=late[8],distance=late[8]-u,votes=len(ninth),
               vote9=ninth[8] if len(ninth)>8 else -1,MA=out["N"] and late[8]>u)
    out["last_vote"] = out["vote9"]==46
    values,scale = scaled((*hi,*lo,*c))
    peaks,lows,closing = values[:47],values[47:94],values[94:]
    top,bottom = max(peaks[:12]),min(lows[:12])
    out["A"] = out["MA"] and sum(sorted(closing[12:30])[8:10])<=2*top
    weight,basis = scaled(v)
    total = [h+l+x for h,l,x in zip(peaks,lows,closing)]
    cash = [p*y for p,y in zip(total,weight)]
    jt = [ceiling(2*(p-3*top),3*(top-bottom)) for p in total]
    jz = [ceiling(2*(x-top),top-bottom) for x in closing]
    evidence = [(i,jt[i],jz[i],str(Fraction(cash[i],3*scale*basis))) for i in range(12,47)]
    for tag,cells in (("T",jt),("Z",jz)):
        out.update(winners(range(12,30),cells,cash,tag,"M"))
        out.update(winners(range(30,47),cells,cash,tag,"L"))
        for code in ("T"+tag,"B"+tag):
            out[code] = out["N"] and out[code+"_M"]<=0<out[code+"_L"]
    crossings = [i for i in range(12,47) if c[i-1]<=u<c[i]]
    i = crossings[0] if crossings else -1
    k = next((idx for idx in range(i+1,47) if c[idx]<=u),-1) if i>=0 else -1
    out.update(i=i,k=k,last=crossings[-1] if crossings else -1,up=len(crossings))
    if k>=0:
        out.update(E=max(hi[i:k]),RC=out["N"] and k<46)
        out["C"] = out["RC"] and c[46]>out["E"]
    return out,evidence
