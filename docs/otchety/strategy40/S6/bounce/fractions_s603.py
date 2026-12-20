"""Independent streaming calculation with exact rational prices and masses."""
from fractions import Fraction
from math import isfinite


def window(series,n):
    grid = [None]*n
    first = lower = 1070-10*n
    for m,*values in series:
        if type(m)!=int or not lower<=m<=1060:
            raise ValueError("time order")
        if not all(map(isfinite,values)):
            raise ValueError("finite values")
        op,h,l,c,v = values
        if not (l>0 and l<=op<=h and l<=c<=h and v>=0):
            raise ValueError("bar bounds")
        if m%10==0:
            grid[(m-first)//10]=tuple(Fraction(float(x)) for x in values)
        lower=m+10
    absent = grid.count(None)
    unusable = [i for i,x in enumerate(grid) if x is None or x[-1]==0]
    return grid,(absent,len(unusable)-absent,unusable[0] if unusable else -1)


def solve(earlier,now):
    out = dict(ALL=False,IN=False,BOUNCE=False,EARLY=False,A=False,
               UPPER=False,B=False,BASE=False,EQ=False,C=False,state="NOT_READY")
    past,(a,b,c) = window(earlier,17)
    grid,(x,y,z) = window(now,47)
    out.update(e_missing=a,e_zero=b,e_first_bad=c,missing=x,zero=y,first_bad=z)
    trace = []
    if c>=0 or z>=0:
        return out,trace
    bottom = min(row[2] for row in past)
    top = max(row[1] for row in past)
    out.update(F=float(bottom),U=float(top))
    if bottom==top:
        return {**out,"state":"FLAT"},trace
    out.update(ALL=True,state="READY",gap=grid[0][0]<bottom,lower=grid[0][3]<bottom)
    depth = top-bottom
    j = -1
    paid = volume = plain = 0
    quantities = []
    below = over = 0
    for i,(_,h,l,close,size) in enumerate(grid):
        if j<0:
            if close>=bottom or i==46:
                continue
            j=i
        elif i>j:
            if bottom<=close<=top:
                out.setdefault("inside",i)
            if close>=bottom+depth/2:
                out.setdefault("middle",i)
            if close>top:
                out.setdefault("above",i)
        price = (h+l+close)/3
        quantities.append(size)
        paid += price*size
        volume += size
        plain += price
        q,z = paid/volume,plain/len(quantities)
        below += price<bottom
        over += price>top
        if bottom<=q<=top:
            out.setdefault("first_q",i)
        if bottom<=z<=top:
            out.setdefault("first_z",i)
        def category(p):
            return -1 if p<bottom else 0 if p<=top else 1
        trace.append((i,str(price),str(size),category(q),category(z)))
    last = grid[-1][3]
    ratio = (last-bottom)/depth
    out.update(j=j,last_only=46 if j==-1 and ratio<0 else -1,quarter=-1,distance=str(ratio))
    if j!=-1:
        for field in ("inside","middle","above"):
            out.setdefault(field,-1)
        out.update(q_exact=str(q),z_exact=str(z),q_side=category(q),z_side=category(z),
                   max_share=str(max(quantities)/volume),below=below,over=over)
    if 0<=ratio<=1:
        cell = sum(ratio>=Fraction(t,4) for t in (1,2,3))
        out.update(quarter=cell,IN=True,UPPER=cell>=2)
        if trace:
            out.update(BOUNCE=True,B=out["UPPER"],EARLY=out["lower"],A=out["gap"] and out["lower"])
            if trace[0][3]<0:
                out.update(BASE=True,EQ=bottom<=z<=top,C=bottom<=q<=top)
    return out,trace
