"""Bind the immutable 14 rows to their controls without overwriting the monetary body b."""
from decimal import Decimal as D
from aggregate_s605 import MATCH,BOTH,one,require

ORDER=tuple((a,b,p) for a,line in MATCH.items() for b in line for p in BOTH)


def keys(data):
    def signature(r):
        return r["a"],r["b"],r["part"]
    complete=[r for r in data["sensitivity"] if r["skip"]=="all"]
    require(tuple(map(signature,complete))==ORDER,"sensitivity order")
    grouped=data["orientation"]
    require(len(grouped)==448 and all(signature(r)==ORDER[j//32] for j,r in enumerate(grouped)),
            "orientation order")
    require(len(data["matched"])==14,"matched size")
    result=[]
    for i,(a,b,part) in enumerate(ORDER):
        item=data["matched"][i]
        x=complete[i]
        require("control" not in item and item["a"]==a and item["part"]==part,"matched order")
        m=int(item["weight"])
        require(str(m)==x["weight"] and m>=0,"matched weight")
        for j,side in enumerate(("left","right"),1):
            t=grouped[32*i:32*i+32]
            h=one(t,side=side,stage="weighted",orientation="all")
            require(h["buys"]==x[side+"_buys"] and D(h["mass"])==m,"side support")
            if m:
                require(abs(D(h["bp"])-D(item["m"+str(j)]))<D("2e-10"),"side mean")
            else:
                require(h["bp"]==item["m"+str(j)]=="","absent mean")
        if m:
            v=D(item["D"])
            require(v==D(x["original"]) and D(x["original_sign"])==int(v>0)-int(v<0),"D sign")
            charge=sum(D(item[k]) for k in ("b","gi","gn","dv"))-D(item["fee"])
            require(abs(charge-v)<D("2e-8") and abs(charge-D(item["net"]))<D("2e-8"),"D charges")
        else:
            require(item["D"]==x["original"]==x["original_sign"]==item["b"]=="","empty campaign")
        result.append(dict(item,control=b))
    return result
