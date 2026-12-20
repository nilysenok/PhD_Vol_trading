"""Reconstruct Holm and the search-count bound from the published mask numerators."""
from aggregate_s604 import require
from check_totals import EXPECTED

FAMILIES=(("B7",128),("B4",16))


def adjust(pairs,total):
    require(type(total) is int and total>0,"trading count")
    result=[]
    wanted={(a,b,p) for a,b in EXPECTED for p in ("R1","R2")}
    require(len(pairs)==50 and {(r["a"],r["b"],r["part"]) for r in pairs}==wanted,"mask families")
    for tag,size in FAMILIES:
        items=[]
        for r in pairs:
            floor=(8 if r["part"]=="R1" else 16) if size==128 else 4
            for metric in ("X","K"):
                key=metric+"_"+tag
                n,m=(int(r[key+"_"+field]) for field in ("n","nmax"))
                require(floor<=n<=m<=size and n%floor==0,"mask bound")
                items.append((n,r["a"]+"~"+r["b"]+":"+r["part"]+":"+metric,m))
        holm=0
        for rank,(n,key,m) in enumerate(sorted(items),1):
            holm=min(size,max(holm,(101-rank)*n))
            result.append(dict(group=tag,key=key,rank=rank,size=size,n=n,nmax=m,holm=holm,
                               N=total,adjusted=min(size,total*n)))
    return result


if __name__=="__main__":
    from aggregate_s604 import published,save
    import sys
    n,=sys.argv[1:]
    raw=adjust(published()["pairs"],int(n))
    require(len(raw)==200 and all(r["adjusted"]==r["holm"]==r["size"] for r in raw),"floor")
    save("masks",raw)
