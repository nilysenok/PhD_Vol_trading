"""Within-control differences by entry half, paper and final quarter (CARD03 §4)."""
from collections import defaultdict
from fractions import Fraction
from itertools import groupby
from math import isfinite,lcm
from screen01 import SYMBOLS,PARTS,require

CONTROLS={"A":"EARLY","B":"UPPER","C":"BASE"}


def counts(rows):
    return dict(buys=len(rows),dates=len({r[1] for r in rows}),papers=len({r[0] for r in rows}),
                below=sum(r[5]==-1 for r in rows),above=sum(r[5]==1 for r in rows))


def summary(rows,used,cells,weight,values):
    out=dict(cells=cells,weight=weight)
    for i,tag in enumerate(("left","right")):
        out["all_"+tag]=counts([r for r in rows if r[3]==i])
        out[tag]=counts([r for r in used if r[3]==i])
        info=out[tag]
        info["enough"]=info["dates"]>=20 and info["papers"]>=5
    if not weight:
        require(not used and not cells,"empty match")
        return dict(**out,m1=None,m2=None,D=None,sign=None)
    a,b=values
    delta=(a-b)*10000
    return dict(**out,m1=float(a*10000),m2=float(b*10000),D=float(delta),
                sign=int(delta>0)-int(delta<0))


def author(rows):
    """Use one binary unit per stratum and the LCM of the two group sizes."""
    cells=weight=0
    sums=[Fraction(),Fraction()]
    used=[]
    def label(r):
        return r[0],r[2]
    for _,items in groupby(sorted(rows,key=label),key=label):
        pair=list(items)
        ratios=[[r[4].as_integer_ratio() for r in pair if r[3]==i] for i in (0,1)]
        m=min(map(len,ratios))
        if not m:
            continue
        den=max(d for side in ratios for _,d in side)
        factor=lcm(*map(len,ratios))
        for i,side in enumerate(ratios):
            num=sum(n*(den//d) for n,d in side)
            sums[i]+=Fraction(m*num*(factor//len(side)),den*factor)
        used.extend(pair)
        cells+=1
        weight+=m
    return summary(rows,used,cells,weight,[v/weight for v in sums] if weight else [])


def independent(rows):
    """Assign the contribution of every purchase separately, without sorting."""
    freq=defaultdict(int)
    for name,_,q,group,_,_ in rows:
        freq[name,q,group]+=1
    common={(name,q):min(n,freq.get((name,q,1-i),0)) for (name,q,i),n in freq.items()}
    active={key:w for key,w in common.items() if w}
    total=sum(active.values())
    sums=[Fraction(),Fraction()]
    retained=[]
    for row in rows:
        name,_,q,g,value,_=row
        key=name,q
        if key in active:
            sums[g]+=Fraction.from_float(value)*active[key]/(total*freq[name,q,g])
            retained.append(row)
    return summary(rows,retained,len(active),total,sums)


def rows_author(f,ranks,a,control,part):
    """Join all control purchases before using candidate predicates."""
    t=ranks[(ranks.path==control)&(ranks.part==part)].copy()
    if len(t):
        t["den"]=t.vhod.dt.normalize()
    else:
        t["den"]=f.den.iloc[:0]
    z=f[f["fill_"+control]&f.den.dt.year.isin(PARTS[part])]
    linked=z.merge(t[["ticker","den","value"]],on=["ticker","den"],validate="one_to_one")
    require(len(linked)==len(z)==len(t),"control coverage")
    out=[]
    for r in linked.itertuples(index=False):
        if a=="C" and r.C==r.EQ:
            continue
        losing=(r.z_side if r.C else r.q_side) if a=="C" else 0
        out.append((r.ticker,r.den,r.quarter,int(not getattr(r,a)),float(r.value),losing))
    return out


def rows_peer(f,ranks,a,control,part):
    data={(x.ticker,x.den):x for x in f.itertuples(index=False)
          if x.den.year in PARTS[part] and getattr(x,"fill_"+control)}
    out=[]
    for r in ranks.itertuples(index=False):
        if r.part!=part or r.path!=control:
            continue
        key=r.ticker,r.vhod.normalize()
        require(key in data,"missing or duplicate campaign")
        rec=data.pop(key)
        losing=0
        if a=="C":
            if rec.C and not rec.EQ:
                side,losing=0,rec.z_side
            elif rec.EQ and not rec.C:
                side,losing=1,rec.q_side
            else:
                continue
        elif a=="B":
            side=int(rec.j<0)
            require(rec.B==(side==0),"upper selection")
        else:
            side=int(rec.O0>=rec.F)
            require(rec.A==(side==0),"opening")
        out.append((r.ticker,key[1],rec.quarter,side,float(r.value),losing))
    require(not data,"extra control fill")
    return out


def match(f,ranks,role):
    materialize,reducer={"author":(rows_author,author),"independent":(rows_peer,independent)}[role]
    result={}
    for part,years in PARTS.items():
        for center,control in CONTROLS.items():
            items=materialize(f,ranks,center,control,part)
            require(all(q in range(2 if center=="B" else 0,4) and isfinite(value)
                        and (loss in (-1,1) if center=="C" else loss==0)
                        for _,_,q,_,value,loss in items),"invalid stratum")
            tests={"all":reducer(items)}
            for y in years:
                tests[str(y)]=reducer([r for r in items if r[1].year!=y])
            for name in SYMBOLS:
                tests[name]=reducer([r for r in items if r[0]!=name])
            result[center+"_"+part]=tests
    require(len(result)==6 and sum(map(len,result.values()))==129,"removals")
    return result
