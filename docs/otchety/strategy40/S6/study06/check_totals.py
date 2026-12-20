"""Audit signed aggregate rows. Pure Python, no replay of any trading function."""
from collections import defaultdict
from decimal import Decimal as D
from fractions import Fraction as Q
from itertools import combinations
from math import isfinite

NAMES="REF Q T RH Z AD A BZ B CP CF CU C E_Q E_T E_RH E_Z E_AD E_A E_BZ E_B E_CP E_CF E_C".split()
PRIMARY={"A":"Q T Z AD","B":"Q T RH Z BZ","C":"Q T CP CF CU"}
BOTH=("R1","R2")
PAIRS=[(p+a,p+b) for p in ("","E_") for a,items in PRIMARY.items() for b in items.split()]
PAIRS+=[("E_"+a,"REF") for a in PRIMARY]
EXTRA=[(p+a,p+b) for p in ("","E_") for a,b in (s.split("/") for s in "RH/T AD/Z BZ/RH BZ/Z CF/CP CU/CF".split())]
CONDITIONAL=[(p+a,p+b) for p in ("","E_") for a,b in (s.split("/") for s in "A/Z A/AD B/RH B/BZ C/CF C/CU".split())]
WEIGHT=D(100)/17
TICKERS="AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR".split()


def require(ok,what):
    if not ok:
        raise ValueError(what)


def integer(token,low=0,high=None):
    v=D(token)
    require(v.is_finite() and v==v.to_integral_value() and v>=low and (high is None or v<=high),"integer")
    return int(v)


class Index(list):
    def __init__(self,rows):
        super().__init__(rows)
        self.lookup={}

    def find(self,filters):
        keys=tuple(filters)
        if keys not in self.lookup:
            table=defaultdict(list)
            for x in self:
                table[tuple(x[k] for k in keys)].append(x)
            self.lookup[keys]=table
        return self.lookup[keys].get(tuple(map(str,filters.values())),[])


def matching(rows,**filters):
    if isinstance(rows,Index):
        return rows.find(filters)
    return [r for r in rows if all(r[k]==str(v) for k,v in filters.items())]


def one(rows,**filters):
    row,=matching(rows,**filters)
    return row


def total(rows,name):
    return sum((D(x[name]) for x in rows),D(0))


def audit(data):
    data={name:Index(group) for name,group in data.items()}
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


def conditional(data,same):
    require(len(data["sensitivity"])==516 and len(data["matched"])==24 and len(data["means"])==144,"D sizes")
    for a,b in CONDITIONAL:
        for part,years in (("R1",range(2015,2019)),("R2",range(2019,2022))):
            kw=dict(a=a,control=b,part=part)
            rows=matching(data["sensitivity"],**kw)
            allrow=one(rows,omission="all")
            require(len(rows)==18+len(years),"exclusion count")
            m=integer(allrow["weight"])
            agreement={}
            for r in rows:
                mass=integer(r["weight"],0,m)
                signs=[]
                for name in ("original","fresh","exact"):
                    sign=r[name+"_sign"]
                    if not mass:
                        require(not any(r[name+k] for k in ("","_sign","_num","_den","_m1","_m2")),"empty sign")
                        continue
                    v=Q(int(r[name+"_num"]),int(r[name+"_den"]))
                    signs.append(int(v>0)-int(v<0))
                    require(integer(sign,-1,1)==signs[-1] and float(v)==float(r[name]),"exact sign")
                    same(D(r[name+"_m1"])-D(r[name+"_m2"]),r[name])
                    agreement[r["omission"],name]=mass*v
                require(r["stable"]==(str(len(set(signs))==1) if mass else ""),"accumulation")
            tickers=[one(rows,omission=t) for t in TICKERS]
            annual=[one(rows,omission=y) for y in years]
            require(total(tickers,"weight")==16*m and total(annual,"weight")<=(len(years)-1)*m,"weight identity")
            for name in ("original","fresh","exact"):
                require(sum(agreement.get((t,name),0) for t in TICKERS)==16*agreement.get(("all",name),0),
                        "weighted sum identity")
            d=one(data["matched"],**kw)
            require(integer(d["weight"])==m,"matched mass")
            sides=[]
            for side,mean in (("left","m1"),("right","m2")):
                groups=matching(data["means"],side=side,**kw)
                g=one(groups,stage="weighted")
                cells=matching(data["strata"],side=side,**kw)
                cond=one(data["support"],center=a,control=b,part=part,group="D_"+side)
                require(D(g["mass"])==m==total(cells,"weight") and
                        integer(g["buys"])==integer(allrow[side+"_buys"])==integer(cond["keys"]),"weighted support")
                require(total(cells,"n")==D(one(groups,stage="before")["buys"]),"raw purchases")
                if m:
                    same(d[mean],g["net"])
                    same(total(cells,"contribution"),g["net"])
                    same(allrow["original_"+mean],g["net"])
                sides.append(g)
            if m:
                for k in ("net","gross","fee","rf","xs","gn","gi","b","dv"):
                    same(D(sides[0][k])-D(sides[1][k]),d[k])
                same(d["D"],d["net"])
                same(d["D"],allrow["original"])
            else:
                require(d["net"]==d["D"]==d["b"]=="","empty conditional")


def sign(x):
    return int(x>0)-int(x<0)


def greater(left,right):
    u,x=left
    v,y=right
    a,b=sign(u),sign(v)
    return a>b if a!=b else a*sign(u*u*y-v*v*x)>0


def corrections(data,same):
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
            y={int(r["key"]):round(Q.from_float(float(r["effect"]))*10**12)
               for r in om[key] if r["axis"]=="Y"}
            q=[y[k] for k in range(2015,2022)]
            if tag=="B4":
                q=[sum(q[j:j+2]) for j in range(0,7,2)]
            require(all(u==sum(-v if i>>j&1 else v for j,v in enumerate(q))
                        and d==sum(v*v for v in q) for i,(u,d) in enumerate(samples)),"signed grid")
            tests[key]=samples
            u0,d0=samples[0]
            cnt=sum(not greater((u0,d0),item) for item in samples)
            ranks.append((cnt,key))
            limit=4 if tag=="B4" else 8 if key[2]=="R1" else 16
            require(cnt%limit==0 and all(d==d0 for _,d in samples),"grid floor")
        ids={k:f"S6-06:{k[0]}~{k[1]}:{k[2]}:{k[3]}" for k in expected}
        winners=[]
        best=[]
        for i in range(n):
            winner=min(expected,key=ids.get)
            for key in sorted(expected,key=ids.get):
                if greater(tests[key][i],tests[winner][i]):
                    winner=key
            best.append(tests[winner][i])
            winners.append(ids[winner])
        holm=0
        for position,(cnt,key) in enumerate(sorted(ranks)):
            top=sum(not greater(tests[key][0],item) for item in best)
            holm=min(n,max(holm,(len(ranks)-position)*cnt))
            a,b,part,metric=key
            pair=one(data["pairs"],a=a,b=b,part=part)
            require(integer(pair[metric+"_"+tag+"_n"],1,n)==cnt and
                    integer(pair[metric+"_"+tag+"_nmax"],cnt,n)==top,"pair masks")
            for i,r in enumerate(groups[tag,key]):
                saved=int(r["win_U"]),int(r["win_D"])
                require(saved==best[i] and r["winner"]==winners[i],"winner identity")
                N=int(r["N"]) if r["N"] else 0
                require((int(r["L"]),int(r["n"]),int(r["nmax"]),int(r["holm"]))==(n,cnt,top,holm) and
                        not greater(best[i],saved) and not greater(saved,best[i]) and
                        (int(r["corrected"])==min(n,N*cnt) if N else not r["corrected"]),"mask value")


def gates(data):
    require(len(data["tests"])==202,"decision coverage")
    for row in data["support"]:
        n,d,t=[integer(row[k]) for k in ("keys","dates","tickers")]
        require(d<=n and t<=n and (not n)==(not d)==(not t) and
                row["status"]==("PASS" if d>=20 and t>=5 else "INSUFFICIENT"),"support")
    for center,ns,nt in (("A",86,62),("B",102,70),("C",102,70)):
        supports=[r for r in data["support"] if r["center"] in (center,"E_"+center)]
        cases=matching(data["tests"],center=center)
        require(len(supports)==ns and len(cases)==nt,"test count")
        expected={}
        unstable=0
        for part in BOTH:
            for a,b in PAIRS:
                if a[-1]!=center:
                    continue
                r=one(data["pairs"],a=a,b=b,part=part)
                for k in ("X","K"):
                    expected[f"S6-06:{a}~{b}:{part}:{k}"]=r["pass_"+k]=="PASS"
                if (a,b) in CONDITIONAL:
                    s=one(data["sensitivity"],a=a,control=b,part=part,omission="all")
                    unstable+=int(s["stable"]=="False")
                    token=s["original_sign"]
                    expected[f"D:{a}~{b}:{part}"]=integer(token,-1,1)>0 if token else None
            for p in (center,"E_"+center):
                for tag,group in (("day","DAY"),("prompt","prompt")):
                    info=one(data["amounts"],path=p,part=part,group=group)
                    for k,col in (("net","daily_net"),("X","daily_xs")):
                        expected[f"{p}:{part}:{tag}_{k}"]=D(info[col])>0
                if p!=center:
                    e=one(data["evening"],path=p,part=part)
                    expected[f"{p}:{part}:vs_REF"]=D(e["net_delta"])>0
        missing=sum(r["status"]!="PASS" for r in supports)
        require(set(expected)=={r["key"] for r in cases},"test keys")
        for r in cases:
            x=expected[r["key"]]
            require(r["passed"]==("" if x is None else str(x)) and
                    integer(r["missing"])==missing and integer(r["unstable"])==unstable,"test sign")
        price=one(data["scores"],p="E_"+center,view="primary")
        baseline=one(data["scores"],p="CTRL",view="normalized_cut_fullraw")
        years=all(price[str(y)] and D(price[str(y)])>0 for y in range(2015,2022))
        qualifies=(D(price["sharpe_ew"])>=D("1.5") and years and D(price["mera"])<=D(baseline["mera"]) and
                   D(price["prosadka_pct"])>=D(baseline["prosadka_pct"]) and D(price["without_best5"])>=1)
        stage="INSUFFICIENT" if missing else ("CONTINUE" if qualifies and
              not unstable and all(expected.values()) else "REJECT")
        require(all(r["stage"]==stage for r in cases),"decision")
