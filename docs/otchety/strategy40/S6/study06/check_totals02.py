"""Audit 02. Independent list of books and exhaustive ordered keys, including E_CU."""
from itertools import combinations
from check_totals import (D,Index,require,integer,matching,one,total,PAIRS,EXTRA,BOTH,WEIGHT,
                          conditional,corrections,gates)

DAY="Q T RH Z AD A BZ B CP CF CU C".split()
NAMES=("REF",*DAY,*("E_"+x for x in DAY))
KINDS=("entry","exit","only_a","only_b","same")


def inventory(data):
    require(len(set(NAMES))==len(NAMES)==25 and NAMES[23:]==("E_CU","E_C"),"names")
    require([r["p"] for r in data["scores"] if r["view"]=="primary"]==list(NAMES),"primary order")
    require({x for pair in PAIRS+EXTRA for x in pair}==set(NAMES),"used names")
    for table in ("ticker_year","ticker_quarter","drawdown"):
        require({(integer(r["i"],0,24),r["p"]) for r in data[table]}==set(enumerate(NAMES)),
                table+" index")
    keys=sorted((NAMES.index(a),NAMES.index(b),p,k) for a,b in PAIRS+EXTRA
                for p in (1,5,10) for k in KINDS)
    got=[(integer(r["a"],0,24),integer(r["b"],0,24),integer(r["p"]),r["kind"]) for r in data["V"]]
    require(len(set(keys))==645 and keys==got,"ordered V")
    require([(integer(r["i"]),integer(r["p"])) for r in data["S"]]==
            [(i,p) for i in range(25) for p in (1,5,10)],"ordered S")


def audit(data):
    data={name:Index(group) for name,group in data.items()}
    inventory(data)
    errors=[]
    def same(a,b):
        err=abs(D(a)-D(b))
        require(err.is_finite() and err<=D("2e-10"),f"amount {a} versus {b}")
        errors.append(err)
    require(len(data)==39 and len(data["pairs"])==86 and len(data["support"])==290
            and len(data["P"])==8100 and len(data["O"])==900 and len(data["V"])==645,"inventory")
    for i,name in enumerate(NAMES):
        d=one(data["days"],p=name,field="all")
        cost=one(data["C"],i=i,period="R")
        moves=matching(data["time"],path=name)
        trades=matching(data["trades"],p=name,field="all")
        amount=one(data["amounts"],path=name,part="R",group="all")
        require(len(trades)==int(D(d["buy"])>0),"empty book")
        same(d["net"],sum(D(d[k]) for k in ("gn","gi","b","dv"))-D(d["fee"]))
        same(d["xs"],D(d["net"])-D(d["rf"]))
        same(d["fee"],D(d["u"])*D("0.0005"))
        require(total(moves,"filled")==D(d["buy"])==total(trades,"n")==D(amount["buys"]),"purchases")
        require(total(moves,"filled")-total(moves,"unclosed")==D(d["sell"]),"sales")
        require(total(moves,"selected")==D(one(data["reservation"],path=name,part="R")["requests"]),"reserves")
        for key in ("net","fee","xs"):
            same(d[key],cost[key])
            same(d[key],total(trades,key))
            same(d[key],D(amount[key])*17)
        for field in ("year","t","quarter","period","month","regime","vol","liq","losses","phase"):
            amounts=matching(data["days"],p=name,field=field)
            same(total(amounts,"net"),d["net"])
            require(total(amounts,"n")==D(d["n"]),"calendar length")
            if field in ("year","quarter"):
                src=matching(data["ticker_"+field],p=name)
                require(len(src)==17*len(amounts),"financial periods")
                for row in amounts:
                    sub=matching(src,**{field:row["key"]})
                    require(len({x["t"] for x in sub})==17,"tickers")
                    for col in ("net","fee","xs","rf","b"):
                        same(total(sub,col),row[col])
        for pct in (1,5,10):
            rank=one(data["S"],i=i,p=pct)
            same(D(rank["k"])+D(rank["top"]),d["net"])
            if pct==5:
                same(rank["k"],total(trades,"k"))
        for part in BOTH:
            x=matching(moves,part=part)
            for table in ("execution","state"):
                h=matching(data[table],path=name,part=part)
                for key in ("n","filled","allowed","selected","unclosed","late","zero_v","changed"):
                    require(total(h,key)==total(x,key),"order status")
                same(total(h,"wait"),total(x,"wait"))
                same(total(h,"paid_wait"),total(x,"paid_wait"))
            item=one(data["amounts"],path=name,part=part,group="all")
            cp=one(data["days"],p=name,field="part",key=part)
            require(total(x,"filled")==D(item["buys"]),"entry inventory")
            for key in ("net","fee","xs","rf"):
                same(item["daily_"+key],D(cp[key])/17)
                for prefix in ("","daily_"):
                    same(item[prefix+key],sum(D(one(data["amounts"],path=name,part=part,group=g)[prefix+key])
                                             for g in ("DAY","NIGHT")))
            if name.startswith("E_"):
                e=one(data["evening"],path=name,part=part)
                ref=one(data["days"],p="REF",field="part",key=part)
                for k in ("net","fee","xs"):
                    same(D(e[k+"_day"])+D(e[k+"_night"]),e[k+"_delta"])
                    same(e[k+"_delta"],(D(cp[k])-D(ref[k]))/17)
                swaps=matching(data["replacement"],path=name,part=part)
                for n,k in [(name,"net"),("REF","ref")]:
                    same(total(swaps,k),one(data["amounts"],path=n,part=part,group="NIGHT")["net"])
            if name!="REF":
                s=matching(data["funnel"],path=name,part=part)
                session=matching(x,session="DAY")
                for row in s:
                    require(integer(row["dates"])<=integer(row["n"]) and
                            integer(row["papers"],0,17)<=integer(row["n"]),"step counts")
                for kind,col in [("all","n"),("submitted","selected"),("buy","filled"),("right","allowed")]:
                    require(D(one(s,stage=kind)["n"])==total(session,col),"funnel")
    compare_paths(data,same)
    conditional(data,same)
    corrections(data,same)
    gates(data)
    return len(errors),max(errors)


def compare_paths(data,same):
    for a,b in PAIRS+EXTRA:
        for part in BOTH:
            row=one(data["pairs"],a=a,b=b,part=part)
            split=matching(data["composition"],a=a,b=b,part=part)
            require(len(split)==5,"decomposition")
            for field in ("net","K","X"):
                change=D(row["delta_"+field])
                same(change,D(row[field+"_a"])-D(row[field+"_b"]))
                if field!="X":
                    same(change,total(split,field))
                else:
                    rf=[D(one(data["days"],p=p,field="part",key=part)["rf"]) for p in (a,b)]
                    same(change,D(row["delta_net"])-(rf[0]-rf[1])*WEIGHT)
                if field!="net":
                    status=("PASS" if change>0 else "REJECT") if (a,b) in PAIRS else ""
                    require(row["pass_"+field]==status,"status")
            for side,p in zip("ab",(a,b)):
                days=one(data["days"],p=p,field="part",key=part)
                for field,key in (("X","xs"),("net","net")):
                    same(row[field+"_"+side],D(days[key])*WEIGHT)
        for side,p in zip("ab",(a,b)):
            cost=one(data["C"],i=NAMES.index(p),period="R")
            for pct in (1,5,10):
                items=matching(data["V"],a=NAMES.index(a),b=NAMES.index(b),p=pct)
                rank=one(data["S"],i=NAMES.index(p),p=pct)
                require(len(items)==5 and total(items,"out_"+side)+total(items,"both")==D(rank["removed"]),
                        "excluded")
                same(total(items,"net_"+side),cost["net"])
                same(total(items,"k_"+side),rank["k"])
    by={}
    for r in data["P"]:
        key=(int(r["i"]),int(r["j"]),r["part"],r["field"])
        require(key not in by and 0<=int(r["loss"])<=int(r["n"]),"joint risks")
        by[key]=r
    for i,j in combinations(range(25),2):
        for field in ("gn","gi","b","dv","fee","net","xs","common","overlap"):
            for count in ("n","loss"):
                require(sum(int(by[i,j,part,field][count]) for part in BOTH)==int(by[i,j,"R",field][count]),
                        "risk coverage")
        same_name=matching(data["O"],i=i,j=j)
        for part in ("R",*BOTH):
            item=one(same_name,part=part)
            require(integer(item["dates"])<=integer(by[i,j,part,"overlap"]["n"]) and
                    integer(item["loss_dates"])<=integer(item["dates"])<=integer(item["keys"]),"ticker overlap")
        for field in ("keys","dates","losses","loss_dates","loss_i","loss_j"):
            same(one(same_name,part="R")[field],sum(D(one(same_name,part=p)[field]) for p in BOTH))
