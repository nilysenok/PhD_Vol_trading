"""Only real purchases of the controls. Both methods rebuild the intersection after each drop."""
from math import isfinite
from bounce.matched_s603 import author,independent
from screen01 import SYMBOLS,PARTS,require

CONTROLS={"A":"LO","B":"HI","C":"BOX","W":"Q"}


def rows_author(f,ranks,a,control,part):
    t=ranks[(ranks.path==control)&(ranks.part==part)].copy()
    t["den"]=t.vhod.dt.normalize() if len(t) else f.den.iloc[:0]
    z=f[f["fill_"+control]&f.den.dt.year.isin(PARTS[part])]
    linked=z.merge(t[["ticker","den","value"]],on=["ticker","den"],validate="one_to_one")
    require(len(linked)==len(z)==len(t),"control coverage")
    out=[]
    for r in linked.itertuples(index=False):
        if a=="W" and (not r.both_internal or r.HB==r.ZB):
            continue
        selected=r.HB if a=="W" else getattr(r,a)
        out.append((r.ticker,r.den,r.quarter,int(not selected),float(r.value),0))
    return out


def rows_peer(f,ranks,a,control,part):
    cols=["ticker","den","quarter","both_internal","HB","ZB","HA","HC","fill_"+control]
    data={(x.ticker,x.den):x for x in f[cols].itertuples(index=False)
          if x.den.year in PARTS[part] and getattr(x,"fill_"+control)}
    out=[]
    for r in ranks.itertuples(index=False):
        if r.part!=part or r.path!=control:
            continue
        key=r.ticker,r.vhod.normalize()
        require(key in data,"missing campaign")
        rec=data.pop(key)
        if a=="W":
            if not (rec.both_internal and (rec.HB ^ rec.ZB)):
                continue
            group=int(rec.ZB)
        else:
            group=int(not getattr(rec,"H"+a))
        out.append((r.ticker,key[1],rec.quarter,group,float(r.value),0))
    require(not data,"extra control fill")
    return out


def match(f,ranks,role):
    materialize,reducer={"author":(rows_author,author),"independent":(rows_peer,independent)}[role]
    result={}
    for part,years in PARTS.items():
        for center,control in CONTROLS.items():
            items=materialize(f,ranks,center,control,part)
            require(all(q in (1,2,3) and isfinite(value) for _,_,q,_,value,_ in items),"invalid stratum")
            tests={"all":reducer(items)}
            for y in years:
                tests[str(y)]=reducer([r for r in items if r[1].year!=y])
            for name in SYMBOLS:
                tests[name]=reducer([r for r in items if r[0]!=name])
            result[center+"_"+part]=tests
    require(len(result)==8 and sum(map(len,result.values()))==172,"removals")
    return result
