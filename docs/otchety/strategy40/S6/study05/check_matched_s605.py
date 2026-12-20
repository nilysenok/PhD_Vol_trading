"""Reweight all active exclusions directly from individual saved purchases."""
from collections import defaultdict
from fractions import Fraction as Q
import pandas as pd
from envelope import require
from matched_s605 import MATCHES
from screen01 import SYMBOLS,PARTS

ARITH=("original","fresh","exact")


def assemble(role,a,b,part,source,rights):
    relevant=source[(source.path==b)&(source.part==part)]
    if relevant.empty:
        require(not rights.loc[rights.den.dt.year.isin(PARTS[part]),"fill_"+b].any(),"empty control")
        return {}
    if role=="author":
        joined=relevant.assign(den=relevant.entry.dt.normalize()).merge(
            rights.loc[rights["fill_"+b]],on=["ticker","den"],validate="one_to_one")
        require(len(joined)==len(relevant),"missing selection")
        pairs=((r,r) for r in joined.itertuples(index=False))
    else:
        ready={(r.den,r.ticker):r for r in rights.loc[rights["fill_"+b]].itertuples()}
        pairs=((z,ready[z.entry.normalize(),z.ticker]) for z in relevant.itertuples())
    cells=defaultdict(list)
    for z,r in pairs:
        h=Q(getattr(r,"h_"+a[0]))
        band=1+int(2*h>1)
        require(h>0 and band==getattr(r,"band_"+a[0]),"band")
        side=int(not getattr(r,a))
        cells[r.ticker,band].append((r.den,side,(Q(z.original),Q(z.fresh),Q(z.exact))))
    return cells


def evaluate(role,cells,skip,check):
    weight=0
    sizes=[]
    terms=[[Q() for _ in ARITH] for _ in range(2)]
    before=[set(),set()]
    after=[set(),set()]
    for (name,q),group in sorted(cells.items()):
        if skip==name:
            continue
        halves=[[],[]]
        for den,g,values in group:
            if skip!=str(den.year):
                halves[g].append((den,values))
                before[g].add((name,den))
        mass=min(map(len,halves))
        if mass==0:
            continue
        sizes.append([name,q,len(halves[0]),len(halves[1]),mass])
        weight+=mass
        for g,half in enumerate(halves):
            after[g].update((name,d) for d,_ in half)
            scale=Q(mass,len(half))
            if role=="author":
                for j,column in enumerate(zip(*(row for _,row in half))):
                    terms[g][j]+=sum(column,Q())*scale
            else:
                for _,values in half:
                    for j,v in enumerate(values):
                        terms[g][j]+=v*scale
    require(sizes==check["inventory"] and weight==check["weight"] and len(sizes)==check["cells"],"D cells")
    out=dict(weight=weight,cells=len(sizes))
    for j,k in enumerate(("left","right")):
        for group,key in ((before[j],"all_"+k),(after[j],k)):
            counts=dict(buys=len(group),dates=len({d for _,d in group}),papers=len({t for t,_ in group}))
            if key==k:
                counts["enough"]=counts["dates"]>=20 and counts["papers"]>=5
            require(counts==check[key],"D support")
        out.update({k+"_"+field:v for field,v in counts.items()})
    signs=[]
    for j,mode in enumerate(ARITH):
        u,v=(side[j]*10000/weight if weight else None for side in terms)
        delta=u-v if weight else None
        sign=(int(delta>0)-int(delta<0)) if weight else None
        out[mode]=float(delta) if weight else None
        out[mode+"_ratio"]=str(delta) if weight else None
        out[mode+"_sign"]=sign
        signs.append(sign)
        if j==0:
            for field,value in zip(("D","m1","m2","sign"),(out[mode],u,v,sign)):
                require(check[field]==(None if not weight else float(value)),"D level "+field)
    out.update(stable=len(set(signs))==1 if weight else None,
               prefix=signs[0]!=signs[1] if weight else None,within=signs[1]!=signs[2] if weight else None)
    return out


def reconstruct(role,money,rights,family):
    results=[]
    for a,b in MATCHES:
        for part,years in PARTS.items():
            items=assemble(role,a,b,part,money,rights)
            check=family["match"]["_".join((a,b,part))]
            names=["all",*map(str,years),*SYMBOLS]
            require(set(names)==set(check),"D universe")
            for key in names:
                record=evaluate(role,items,key,check[key])
                results.append(dict(a=a,b=b,part=part,skip=key,**record))
    require(len(results)==301,"D total")
    return pd.DataFrame(results)
