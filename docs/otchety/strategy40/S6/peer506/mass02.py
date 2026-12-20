"""Cell weights reconstructed by leaving out one ticker at a time."""
from collections import defaultdict
from fractions import Fraction as Q
from published506 import decode,require


def amounts(row):
    w=row["weight"]
    require(type(w)==int and w>=0,"mass")
    if w==0:
        require(row["means"] is row["contrasts"] is None,"empty weighted sum")
        return (Q(0),)*9
    sides=decode(row["means"])
    item,=decode(row["contrasts"])
    deltas=[Q(int(x),int(y)) for x,y in item["ratios"]]
    require(len(sides)==2 and len(sides[0])==len(sides[1])==len(deltas)==3,"three amounts")
    return tuple(w*Q(x) for x in (*sides[0],*sides[1],*deltas))


def mass(row,sizes,omissions,symbols,years):
    by_key={str(r["excluded"]):r for r in omissions}
    require(len(by_key)==len(omissions) and len(symbols)==17 and
            set(by_key)==set(symbols)|set(years),"exclusions")
    weights={}
    cells=defaultdict(lambda:[0,0])
    count=defaultdict(int)
    seen=set()
    for r in sizes:
        t,early,s=r["ticker"],r["early"],r["side"]
        require(t in symbols and (t,early,s) not in seen and s in (0,1) and type(early)==bool,"bucket")
        seen.add((t,early,s))
        require(r["total"]==r["common"]+r["excluded"] and min(r["common"],r["excluded"])>=0,"loss")
        cells[t,early][s]=r["common"]
        count[t,"raw"+str(s)+"_n"]+=r["total"]
        count[t,"matched"+str(s)+"_n"]+=r["common"]
    aggregated=[min(both) for both in cells.values() if max(both)>0]
    require(all(v>0 for v in aggregated),"unpaired common")
    w=row["weight"]
    require(len(aggregated)<=row["common"]<=w<=sum(aggregated),"coarse bounds")
    if len(aggregated)==row["common"]:
        require(w==sum(aggregated),"no additional cells")
    totals=[Q(0)]*9
    for t in sorted(symbols):
        dropped=by_key[t]
        low=sum(min(cells[t,x])>0 for x in (False,True))
        upper=sum(min(cells[t,x]) for x in (False,True))
        common=row["common"]-dropped["common"]
        weights[t]=w-dropped["weight"]
        require(low<=common<=weights[t]<=upper,"ticker bounds")
        if common==low:
            require(weights[t]==upper,"one cell per bucket")
        for idx,x in enumerate(amounts(dropped)):
            totals[idx]+=x
        for key in ("raw0","raw1","matched0","matched1"):
            n=key+"_n"
            require(row[n]-dropped[n]==count[t,n],"ticker count")
            a=key+"_tickers"
            require(row[a]-dropped[a]==int(count[t,n]>0),"active tickers")
    for n in ("raw0_n","raw1_n","matched0_n","matched1_n"):
        require(row[n]==sum(count[t,n] for t in symbols),"side size")
    require(sum(weights.values())==w and sum(by_key[t]["weight"] for t in symbols)==16*w,"total weight")
    require(totals==[16*q for q in amounts(row)],"leave-one-out numerator")
    annual=sum(by_key[t]["weight"] for t in years)
    require(annual<=(len(years)-1)*w and all(0<=by_key[y]["weight"]<=w for y in years),"year bound")
    return dict(bucket_count=len(aggregated),common=row["common"],weight=w,upper=sum(aggregated),
                tickers=weights,annual=annual,annual_bound=(len(years)-1)*w)


if __name__=="__main__":
    raise SystemExit("Library for the single peer check")
