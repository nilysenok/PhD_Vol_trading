"""Audit support, D exposure, exact signs, omissions and multiplicity from issued aggregates."""
from collections import defaultdict
from matched_keys import keys
from decimal import Decimal as D
from fractions import Fraction as Q
from aggregate_s605 import PAIRS,BOTH,MATCH,require,one


def orientation(data,same):
    require(len(data["orientation"])==448 and len(data["matched"])==14,"strata")
    for item in keys(data):
        key=dict(a=item["a"],b=item["control"],part=item["part"])
        m=int(item["weight"])
        rows=[r for r in data["orientation"] if all(r[k]==v for k,v in key.items())]
        for j,side in enumerate(("left","right"),1):
            t=[r for r in rows if r["side"]==side]
            for stage in ("before","kept","lost","weighted"):
                all_items=one(t,stage=stage,orientation="all")
                groups=[one(t,stage=stage,orientation=q) for q in ("plus","minus","other")]
                for k in ("buys","mass","net","loss"):
                    same(all_items[k],sum(D(r[k]) for r in groups))
                if D(all_items["mass"]):
                    same(1,sum(D(row["share"]) for row in groups))
                    same(all_items["bp"],sum(D(row["bp"]) for row in groups))
                else:
                    require(not any(r["bp"] or r["share"] for r in [*groups,all_items]),"undefined share")
                for row in [*groups,all_items]:
                    require(bool(row["mean"])==bool(D(row["mass"])),"empty coverage")
                    if row["mean"]:
                        same(D(row["mass"])*D(row["mean"]),row["net"])
            for q in ("plus","minus","other","all"):
                start,kept,lost,weighted=[one(t,stage=k,orientation=q) for k in ("before","kept","lost","weighted")]
                for k in ("buys","net","mass","loss"):
                    same(start[k],D(kept[k])+D(lost[k]))
                require(weighted["buys"]==kept["buys"],"lost support")
            same(weighted["mass"],m)
            if m:
                same(weighted["bp"],item["m"+str(j)])
        if m:
            same(D(item["m1"])-D(item["m2"]),item["D"])
            for delta in (D(item["D"])-D(item["net"]),D(item["net"])-D(item["rf"])-D(item["xs"]),
                          sum(D(item[k]) for k in ("gn","gi","b","dv"))-D(item["fee"])-D(item["net"])):
                require(abs(delta)<D("2e-8"),"D attribution")
        else:
            require(not any(item[k] for k in ("D","net","m1","m2","gn","gi","b","dv","fee","xs","rf")),"empty D")


def precision(data):
    items=data["sensitivity"]
    require(len(items)==301 and len(data["support"])==948,"count")
    require(sum(r["mandatory"]=="True" for r in data["support"])==200,"gates")
    for r in data["support"]:
        n,d,s=(int(r[k]) for k in ("keys","dates","tickers"))
        require(n>=max(d,s) and 0<=s<=17 and d>=0 and ((s*d==0)==(n==0)) and
                r["status"]==("PASS" if d>=20 and s>=5 else "INSUFFICIENT"),"support")
    matched=keys(data)
    seen=set()
    for r in items:
        key={k:r[k] for k in ("a","b","part")}
        ident=(*key.values(),r["skip"])
        m=int(r["weight"])
        require(ident not in seen and key["b"] in MATCH[key["a"]] and m>=int(r["cells"])>=0,"match")
        seen.add(ident)
        for side in ("left","right"):
            require(int(r[side+"_buys"])>=m,"side size")
            if r["skip"]=="all":
                group=one(data["support"],center=r["a"],control=r["b"],part=r["part"],group="D_"+side)
                for k,field in zip(("buys","dates","papers"),("keys","dates","tickers")):
                    require(group[field]==r[side+"_"+k],"post-match coverage")
        signs=[]
        for k in ("original","fresh","exact"):
            if not m:
                require(not any(r[k+suffix] for suffix in ("","_sign","_ratio")),"null D")
                continue
            value=Q(r[k+"_ratio"])
            sign=int(value>0)-int(value<0)
            require(D(r[k+"_sign"])==sign and float(value)==float(r[k]),"D sign")
            signs.append(sign)
        if not m:
            require(not any(r[k] for k in ("stable","prefix","within")),"undefined")
        else:
            require(r["stable"]==str(len(set(signs))==1) and r["prefix"]==str(signs[0]!=signs[1]) and
                    r["within"]==str(signs[1]!=signs[2]),"sensitivity")
        if r["skip"]=="all":
            orig=one(matched,a=r["a"],control=r["b"],part=r["part"])
            require(r["weight"]==orig["weight"] and (float(r["original"])==float(orig["D"]) if m else orig["D"]==""),"original D")
    years=range(2015,2022)
    tickers={x["t"] for x in data["ticker_year"]}
    require(len(tickers)==17 and seen=={(a,b,p,key) for a,items in MATCH.items() for b in items for p in BOTH
        for key in ["all",*tickers,*[str(y) for y in years if (y<2019)==(p=="R1")]]},"exclusions")


def sign(x):
    return int(x>0)-int(x<0)


def greater(left,right):
    u,x=left
    v,y=right
    a,b=sign(u),sign(v)
    return a>b if a!=b else a*sign(u*u*y-v*v*x)>0


def multiplicity(data,same):
    groups=defaultdict(list)
    om=defaultdict(list)
    for r in data["omissions"]:
        om[tuple(r[k] for k in ("a","b","part","metric"))].append(r)
    for r in data["masks"]:
        key=tuple(r[k] for k in ("a","b","part","metric"))
        groups[r["grid"],key].append(r)
    expected={(a,b,p,x) for a,b in PAIRS for p in BOTH for x in ("K","X")}
    require(set(om)==expected and len(groups)==2*len(expected),"axis keys")
    tickers={x["t"] for x in data["ticker_year"]}
    for key,rows in om.items():
        a,b,part,metric=key
        require(len(rows)==24 and {r["key"] for r in rows if r["axis"]=="P"}==tickers and
                {r["key"] for r in rows if r["axis"]=="Y"}==set(map(str,range(2015,2022))),"omission names")
        pair=one(data["pairs"],a=a,b=b,part=part)
        for r in rows:
            active=r["axis"]=="P" or (int(r["key"])<2019)==(part=="R1")
            require(str(active)==r["active"] and (active or D(r["effect"])==0),"inactive")
            same(r["original"],D(r["remainder"])+D(r["effect"]))
            same(D(r["original"])*100,pair["delta_"+metric])
            require(str(sign(D(r["original"]))!=sign(D(r["remainder"])))==r["change"],"flip")
    for tag,n in (("B7",128),("B4",16)):
        tests={}
        ranks=[]
        for key in expected:
            rec=groups[tag,key]
            require(len(rec)==n and [int(r["mask"]) for r in rec]==list(range(n)),"mask order")
            samples=[(int(r["U"]),int(r["D"])) for r in rec]
            tests[key]=samples
            u0,d0=samples[0]
            cnt=sum(not greater((u0,d0),item) for item in samples)
            ranks.append((cnt,key))
            limit=4 if tag=="B4" else 8 if key[2]=="R1" else 16
            require(cnt%limit==0 and all(d==d0 for _,d in samples),"grid floor")
        best=[]
        for i in range(n):
            winner=next(iter(expected))
            for key in expected:
                if greater(tests[key][i],tests[winner][i]):
                    winner=key
            best.append(tests[winner][i])
        holm=0
        for position,(cnt,key) in enumerate(sorted(ranks)):
            top=sum(not greater(tests[key][0],item) for item in best)
            holm=min(n,max(holm,(len(ranks)-position)*cnt))
            for i,r in enumerate(groups[tag,key]):
                saved=int(r["win_U"]),int(r["win_D"])
                N=int(r["N"]) if r["N"] else 0
                require((int(r["L"]),int(r["n"]),int(r["nmax"]),int(r["holm"]))==(n,cnt,top,holm) and
                        not greater(best[i],saved) and not greater(saved,best[i]) and
                        (int(r["corrected"])==min(n,N*cnt) if N else not r["corrected"]),"mask value")
