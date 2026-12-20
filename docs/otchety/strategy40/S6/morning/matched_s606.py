"""Recompute the overlap after every deletion on actual daytime control purchases."""
from collections import Counter,defaultdict
from fractions import Fraction as Q
from itertools import groupby
from math import isfinite
from coverage_s606 import MATCHES,PARTS,require,STEP
from screen01 import SYMBOLS


def measure(rows):
    return dict(buys=len(rows),dates=len({r[1] for r in rows}),papers=len({r[0] for r in rows}))


def integer_total(items,idx):
    values=[r[idx].as_integer_ratio() for r in items]
    scale=max(d for _,d in values)
    return Q(sum(n*(scale//d) for n,d in values),scale)


def by_cells(rows):
    key=lambda r:(r[0],r[2])
    amounts=[[Q() for i in range(3)] for side in range(2)]
    cells={}
    for k,g in groupby(sorted(rows,key=key),key):
        group=list(g)
        sides=[[r for r in group if r[3]==s] for s in (0,1)]
        m=min(map(len,sides))
        if m:
            cells[k]=[len(sides[0]),len(sides[1]),m]
            for i,items in enumerate(sides):
                for v in range(3):
                    amounts[i][v]+=integer_total(items,v+4)*m/len(items)
    return cells,amounts


def by_purchase(rows):
    sizes=Counter(r[:4:2]+(r[3],) for r in rows)
    amounts=[[Q(),Q(),Q()],[Q(),Q(),Q()]]
    cells={}
    for r in rows:
        t,_,c,s=r[:4]
        n=sizes[t,c,0],sizes[t,c,1]
        m=min(n)
        if m:
            cells[t,c]=[*n,m]
            for v,value in enumerate(r[4:7]):
                amounts[s][v]+=Q(value)*m/n[s]
    return cells,amounts


def summary(rows,role,details=False):
    cells,amounts={"author":by_cells,"independent":by_purchase}[role](rows)
    inv=[[t,c,*cells[t,c]] for t,c in sorted(cells)]
    mass=sum(r[-1] for r in inv)
    data=dict(inventory=inv,weight=mass)
    for i,tag in enumerate(("left","right")):
        source=[r for r in rows if r[3]==i]
        kept=[r for r in source if (r[0],r[2]) in cells]
        data["all_"+tag]=measure(source)
        data[tag]=measure(kept)
        data[tag]["enough"]=data[tag]["dates"]>=20 and data[tag]["papers"]>=5
        if details:
            data["boundary_"+tag]=breakdown(source,cells)
    signs=[]
    for j,key in enumerate(("original","fresh","exact")):
        a,b=[part[j]*10000/mass if mass else None for part in amounts]
        gap=a-b if mass else None
        sign=None if gap is None else int(gap>0)-int(gap<0)
        data[key]=dict(m1=float(a) if mass else None,m2=float(b) if mass else None,
                       D=float(gap) if mass else None,sign=sign,
                       num=str(gap.numerator) if mass else None,den=str(gap.denominator) if mass else None)
        signs.append(sign)
    data["sign"]=signs[0]
    data["stable"]=len(set(signs))==1 if mass else None
    return data


def breakdown(rows,cells):
    bins=defaultdict(list)
    for r in rows:
        for name in ("all",*r[7]):
            bins[name].append(r)
    out={}
    for k,g in bins.items():
        kept=[r for r in g if (r[0],r[2]) in cells]
        weights=[Q(cells[r[0],r[2]][2],cells[r[0],r[2]][r[3]]) for r in kept]
        mass=sum(weights,Q())
        out[k]=dict(before=measure(g),kept=measure(kept),weight=str(mass),
                    mean=float(sum(Q(r[4]) for r in g)/len(g)),
                    after=float(sum(Q(r[4])*w for r,w in zip(kept,weights))/mass) if mass else None)
    return out


def boundaries(r,letter):
    if letter=="A":
        return ("H_le_L" if r.H<=r.L else "H_gt_L","F_ge_L" if r.F>=r.L else "F_lt_L")
    if letter=="B":
        require(3<=r.j<=8,"B control without breakout")
        return ("j8" if r.j==8 else "earlier","H_ge_U" if r.H>=r.U else "H_lt_U")
    return ("H_le_P" if r.H<=r.P else "H_gt_P","g_eq_u" if r.u==r.g else "g_ne_u",
            "before_P" if r.below_r else "other")


def extract(f,charges,center,control,part,role):
    tag=center[-1]
    cols=["ticker","den","H","F","L","U","P","j","u","g","k","r","below_r",center,tag+"_cell"]
    z=f[f["fill_"+control]&f.den.dt.year.isin(PARTS[part])][cols]
    trades=charges[(charges.path==control)&(charges.part==part)]
    if len(trades):
        trades=trades[trades.entry-trades.entry.dt.normalize()==70*STEP]
    require(len(z)==len(trades),"day count")
    result=[]
    if not len(z):
        return result
    money={(r.ticker,r.entry):r for r in trades.itertuples()}
    for row in z.itertuples(index=False):
        entry=row.den+70*STEP
        t=money.pop((row.ticker,entry))
        included=getattr(row,center)
        cell=getattr(row,tag+"_cell")
        require(1<=cell<=(6 if tag=="A" else 4) and isfinite(t.original),"stratum")
        result.append((row.ticker,row.den,cell,int(not included),
                       float(t.original),float(t.fresh),Q(t.exact),boundaries(row,tag)))
    require(not money,"extra purchase")
    return result


def match(f,charges,role):
    result={}
    for part,years in PARTS.items():
        for a,b in MATCHES:
            items=extract(f,charges,a,b,part,role)
            tests={"all":summary(items,role,True)}
            for y in years:
                tests[str(y)]=summary([r for r in items if r[1].year!=y],role)
            for name in SYMBOLS:
                tests[name]=summary([r for r in items if r[0]!=name],role)
            result[f"{a}~{b}:{part}"]=tests
    require(len(result)==24 and sum(map(len,result.values()))==516,"D inventory")
    return result
