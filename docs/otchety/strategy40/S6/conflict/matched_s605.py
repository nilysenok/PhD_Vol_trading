"""CARD05 §5. Compare bought controls, using disjoint match cells per part."""
from collections import Counter
from fractions import Fraction as Q
from itertools import groupby
from math import isfinite,lcm
from screen01 import SYMBOLS,PARTS,require

MATCHES=(("A","AJ"),("A","AF"),("B","BF"),("C","CF"),("C","CG"),("C","CS"),("CG","CF"))
FEATURES=("h","old","new","delta_X","delta_Y")


def counts(rows):
    return dict(buys=len(rows),dates=len({r[1] for r in rows}),papers=len({r[0] for r in rows}))


def distribution(rows,units):
    n=sum(units,Q())
    total=sum((Q(r[4])*u for r,u in zip(rows,units)),Q())
    losses=sum((min(0,Q(r[4]))*u for r,u in zip(rows,units)),Q())
    features={}
    for i,k in enumerate(FEATURES):
        v=sum((Q(r[6][i])*u for r,u in zip(rows,units)),Q())
        features[k]=float(v/n) if n else None
    return dict(**counts(rows),mass=float(n),net=float(total),loss=float(losses),
                mean=float(total/n) if n else None,**features)


def detail(rows,index,side):
    own=[r for r in rows if r[3]==side]
    weight=[Q(index[(r[0],r[2])][2],index[(r[0],r[2])][side])
            if (r[0],r[2]) in index else Q() for r in own]
    report={}
    for key,code in (("all",None),("plus",2),("minus",-2),("other",0)):
        keep=[(r,w) for r,w in zip(own,weight) if code is None or r[5]==code]
        retained=[r for r,w in keep if w]
        removed=[r for r,w in keep if not w]
        def full(z):
            return distribution(z,[1]*len(z))
        report[key]=dict(before=full([r for r,w in keep]),kept=full(retained),lost=full(removed),
                         weighted=distribution(retained,[w for r,w in keep if w]))
    return report


def summary(rows,used,index,weight,values,verbose):
    inventory=[[s,q,*index[s,q]] for s,q in sorted(index)]
    require(sum(v[-1] for v in inventory)==weight,"mass")
    out=dict(inventory=inventory,cells=len(index),weight=weight)
    for i,tag in enumerate(("left","right")):
        out["all_"+tag]=counts([r for r in rows if r[3]==i])
        out[tag]=counts([r for r in used if r[3]==i])
        info=out[tag]
        info["enough"]=info["dates"]>=20 and info["papers"]>=5
        if verbose:
            out["breakdown_"+tag]=detail(rows,index,i)
            group=out["breakdown_"+tag]["all"]["weighted"]
            require(group["mass"]==weight and group["mean"]==(float(values[i]) if weight else None),
                    "weighted decomposition")
    if not weight:
        require(not used and not index,"empty match")
        return dict(**out,m1=None,m2=None,D=None,sign=None)
    a,b=values
    delta=(a-b)*10000
    return dict(**out,m1=float(a*10000),m2=float(b*10000),D=float(delta),
                sign=int(delta>0)-int(delta<0))


def author(rows,verbose=False):
    """Integer sums on the common power of two within each stratum."""
    index={}
    weight=0
    sums=[Q(),Q()]
    used=[]
    def label(r):
        return r[0],r[2]
    for key,items in groupby(sorted(rows,key=label),key=label):
        pair=list(items)
        ratios=[[r[4].as_integer_ratio() for r in pair if r[3]==i] for i in (0,1)]
        m=min(map(len,ratios))
        if not m:
            continue
        den=max(d for side in ratios for _,d in side)
        factor=lcm(*map(len,ratios))
        for i,side in enumerate(ratios):
            num=sum(n*(den//d) for n,d in side)
            sums[i]+=Q(m*num*(factor//len(side)),den*factor)
        used.extend(pair)
        index[key]=[len(ratios[0]),len(ratios[1]),m]
        weight+=m
    return summary(rows,used,index,weight,[v/weight for v in sums] if weight else [],verbose)


def independent(rows,verbose=False):
    """Weight purchases individually, without ordering or a common binary unit."""
    freq=Counter((r[0],r[2],r[3]) for r in rows)
    active={}
    for name,q,g in freq:
        if g==0 and freq[name,q,1]:
            sizes=[freq[name,q,0],freq[name,q,1]]
            active[name,q]=[*sizes,min(sizes)]
    total=sum(v[2] for v in active.values())
    sums=[Q(),Q()]
    retained=[]
    for row in rows:
        name,_,q,g,value=row[:5]
        key=name,q
        if key in active:
            sums[g]+=Q.from_float(value)*active[key][2]/(total*freq[name,q,g])
            retained.append(row)
    return summary(rows,retained,active,total,sums,verbose)


def rows_author(f,ranks,a,control,part):
    t=ranks[(ranks.path==control)&(ranks.part==part)].copy()
    t["den"]=t.vhod.dt.normalize() if len(t) else f.den.iloc[:0]
    z=f[f["fill_"+control]&f.den.dt.year.isin(PARTS[part])]
    linked=z.merge(t[["ticker","den","value"]],on=["ticker","den"],validate="one_to_one")
    require(len(linked)==len(z)==len(t),"control coverage")
    out=[]
    k=a[0]
    for r in linked.itertuples(index=False):
        side=getattr(r,"side_"+k)
        x=(getattr(r,"h_"+k),r.old,r.new,r.delta_X,r.delta_Y)
        out.append((r.ticker,r.den,getattr(r,"band_"+k),int(not getattr(r,a)),float(r.value),
                    side if abs(side)==2 else 0,x))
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
        k=a[0]
        code=getattr(rec,"side_"+k)
        included=code in (2,-2)
        if control=="AF":
            included=rec.AU and rec.AD
        elif a=="C":
            included=included and Q(rec.new)<Q(rec.old)
        require(included==getattr(rec,a),"selection")
        features=(getattr(rec,"h_"+k),rec.old,rec.new,rec.delta_X,rec.delta_Y)
        dist=Q(features[0])
        out.append((r.ticker,key[1],1 if 2*dist<=1 else 2,int(not included),
                    float(r.value),code if code in (-2,2) else 0,features))
    require(not data,"extra control fill")
    return out


def match(f,ranks,role):
    materialize,reducer={"author":(rows_author,author),"independent":(rows_peer,independent)}[role]
    result={}
    for part,years in PARTS.items():
        for center,control in MATCHES:
            items=materialize(f,ranks,center,control,part)
            require(all(q in (1,2) and Q(feats[0])>0 and q==1+int(2*Q(feats[0])>1)
                        and isfinite(value) and orientation in (-2,0,2)
                        for _,_,q,_,value,orientation,feats in items),"invalid stratum")
            tests={"all":reducer(items,True)}
            for y in years:
                tests[str(y)]=reducer([r for r in items if r[1].year!=y])
            for name in SYMBOLS:
                tests[name]=reducer([r for r in items if r[0]!=name])
            result[center+"_"+control+"_"+part]=tests
    require(len(result)==14 and sum(map(len,result.values()))==301,"removals")
    return result
