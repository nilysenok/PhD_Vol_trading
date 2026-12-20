"""Reconcile the authorized aggregate views without trading dependencies."""
from decimal import Decimal as D
from itertools import combinations

BOOKS = {
    "04": "REF Q LO HA HI ZB HB BOX HC A B C E_Q E_HA E_HB E_HC E_A E_B E_C",
    "05": "REF ALL AU AD AJ AF A BU BJ BF B CM CX CY CF CG CS C",
    "06": "REF Q T RH Z AD A BZ B CP CF CU C E_Q E_T E_RH E_Z E_AD E_A E_BZ E_B E_CP E_CF E_CU E_C"}
SCORES = dict(sh="sharpe_ew", year="dohodnost_pct", dd="prosadka_pct",
              days="dolya_pribylnyh_dnej_pct", exposure="ekspoziciya_pct")
PARTS = ("R", "R1", "R2")
PP = D(100) / 17
CASH = "gross fee net rf xs".split()


def require(ok, key):
    if not ok:
        raise ValueError(str(key))


def dec(x):
    v = D(x)
    require(v.is_finite(), "non-finite")
    return v


def integer(x):
    v = dec(x)
    require(0 <= v == int(v), "invalid count")
    return int(v)


def sub(rows, **key):
    return [r for r in rows if all(r[k] == str(v) for k,v in key.items())]


def one(rows, **key):
    g = sub(rows, **key)
    require(len(g) == 1, (key, len(g)))
    return g[0]


def total(rows, key):
    return sum((dec(r[key]) for r in rows), D(0))


class Checks:
    def __init__(self):
        self.n, self.error = 0, D(0)

    def __call__(self, x, y):
        gap = abs(dec(x)-dec(y))
        require(gap <= D("2e-10"), ("balance", x, y))
        self.n += 1
        self.error = max(self.error, gap)


def portfolio(row, eq):
    r = {k:dec(row[k]) for k in ("fee","net","rf","xs")}
    r["gross"] = sum(dec(row[k]) for k in ("gn","gi","b","dv"))
    eq(r["gross"], r["net"]+r["fee"])
    eq(r["net"]-r["rf"], r["xs"])
    eq(r["fee"], dec(row["u"])*D("0.0005"))
    n = integer(row["buy"])
    keys = integer(row["n"])
    eq(keys, 17*integer(row["dates"]))
    return dict(n=n, sales=integer(row["sell"]), dates=integer(row["dates"]),
                active=integer(row["active_dates"]), load=dec(row["exp"])*100/keys,
                freq=D(1000)*n/keys, **{k:v*PP for k,v in r.items()},
                bp={k:(v*10000/n if n else None) for k,v in r.items()})


def split(r, eq, fields):
    for k in fields:
        eq(r["R"][k], r["R1"][k]+r["R2"][k])


def by_book(data, names, eq):
    books = {}
    for i,name in enumerate(names):
        rows = sub(data["days"], p=name)
        m = one(data["scores"], p=name, view="primary")
        amounts = {p:portfolio(one(rows,field="all" if p=="R" else "part",key=p), eq) for p in PARTS}
        split(amounts,eq,["n","sales","dates","active",*CASH])
        metrics = {k:dec(m[v]) if m[v] else None for k,v in SCORES.items()}
        overall = amounts["R"]
        eq(overall["n"],m["vhodov"])
        ranks = {}
        for pct in ("1","5","10"):
            s = one(data["S"],i=i,p=pct)
            eq((dec(s["k"])+dec(s["top"]))*PP,overall["net"])
            ranks[pct] = dict(K=dec(s["k"])*PP, removed=integer(s["removed"]))
        books[name] = dict(**amounts, ranks=ranks, goals=metrics)
    return books


def contracts(rows, a, b, pct, books, eq):
    require(len(rows) == 5, "categories")
    out = {}
    for cat in ("same","entry","exit","only_a","only_b"):
        r = one(rows,kind=cat)
        out[cat] = dict(n=integer(r["n"]), left=dec(r["net_a"])*PP, right=dec(r["net_b"])*PP,
                        K=(dec(r["k_a"])-dec(r["k_b"]))*PP)
    eq(out["same"]["left"],out["same"]["right"])
    for side,book,skip in (("a",a,"only_b"),("b",b,"only_a")):
        rank = books[book]["ranks"][pct]
        eq(sum(x["n"] for k,x in out.items() if k != skip),books[book]["R"]["n"])
        eq(total(rows,"out_"+side)+total(rows,"both"),rank["removed"])
        eq(total(rows,"net_"+side)*PP,books[book]["R"]["net"])
        eq(total(rows,"k_"+side)*PP,rank["K"])
    return out


def contrasts(data, names, books, eq):
    out = {}
    for r in data["pairs"]:
        a,b,p = r["a"],r["b"],r["part"]
        info = out.setdefault(a+"/"+b,{})
        require(p in PARTS[1:] and p not in info,"paired key")
        info[p] = {}
        for k,field in (("net","net"),("X","xs"),("K","K")):
            delta = dec(r["delta_"+k])
            eq(dec(r[k+"_a"])-dec(r[k+"_b"]),delta)
            info[p][field] = delta
            for side,key in (("a",a),("b",b)):
                if field=="K":
                    if field in books[key][p]:
                        eq(books[key][p][field],r[k+"_"+side])
                    books[key][p][field]=dec(r[k+"_"+side])
                else:
                    eq(books[key][p][field],r[k+"_"+side])
    for key,v in out.items():
        a,b = key.split("/")
        require(len(v)==2,key)
        group = sub(data["V"],a=names.index(a),b=names.index(b))
        for pct in ("1","5","10"):
            details = contracts(sub(group,p=pct),a,b,pct,books,eq)
            if pct=="5":
                v["split"] = details
        for k in ("net","xs"):
            eq(v["R1"][k]+v["R2"][k], books[a]["R"][k]-books[b]["R"][k])
    require(len(data["V"])==15*len(out),"V")
    return out


def exposure(data,names,eq):
    out = {}
    groups = {}
    for r in data["P"]:
        groups.setdefault((integer(r["i"]),integer(r["j"])),[]).append(r)
    for i,j in combinations(range(len(names)),2):
        metrics = {}
        for p in PARTS:
            v = metrics[p] = {}
            for field in ("net","common","overlap"):
                r = one(groups[i,j],part=p,field=field)
                v[field] = integer(r["n"])
                v[field+"_loss"] = integer(r["loss"])
                require(v[field+"_loss"]<=v[field],"joint loss")
                v[field+"_corr"] = dec(r["corr"]) if r["corr"] else None
            if "O" in data:
                row = one(data["O"],i=i,j=j,part=p)
                for k in ("dates","keys","losses","loss_dates","tickers"):
                    v[k] = integer(row[k])
                require(v["dates"]<=v["overlap"],"same name")
                for k in ("loss_i","loss_j"):
                    v[k] = dec(row[k])*100
        split(metrics,eq,[k for k in metrics["R"] if not k.endswith("_corr") and k!="tickers"])
        if names[i]=="REF" or (names[i].strip("E_") in ("A","B","C")
                               and names[j].strip("E_") in ("A","B","C")):
            out[names[i]+"/"+names[j]] = metrics
    return out


def cash06(t,books,eq):
    out = {}
    for a in ("A","B","C","E_A","E_B","E_C"):
        details = out[a] = {}
        for p in PARTS:
            r = one(t["amounts"],path=a,part=p,group="DAY")
            d = details[p] = dict(buys=integer(r["buys"]), sides=integer(r["sides"]),
                                  dates=integer(r["dates"]))
            for k in ("unit","paid","hurdle","breakeven"):
                d[k] = dec(r[k]) if r[k] else None
            for k in ("net","xs","fee","rf"):
                d[k] = dec(r[k])*100
                d["daily_"+k] = dec(r["daily_"+k])*100
            if d["buys"]:
                eq(d["unit"]*d["buys"],(d["net"]+d["fee"])*1700)
                eq(d["hurdle"]*d["buys"],(d["fee"]+d["rf"])*1700)
            if not a.startswith("E_"):
                for k in ("net","xs","fee","rf"):
                    eq(books[a][p][k],d["daily_"+k])
                continue
            e = one(t["evening"],path=a,part=p)
            eq(e["day_buys"],d["buys"])
            for k in ("net","xs","fee","rf"):
                d[k+"_night"] = dec(e[k+"_night"])*100
                eq(dec(e[k+"_day"])*100,d["daily_"+k])
                eq(dec(e[k+"_delta"])*100,d[k+"_night"]+d["daily_"+k])
                eq(books[a][p][k]-books["REF"][p][k],d[k+"_night"]+d["daily_"+k])
            rows = sub(t["replacement"],path=a)
            if p!="R":
                rows = sub(rows,part=p)
            loss = ["failed_day","sold_day","held_day","chain_loss"]
            cases = d["cases"] = {}
            for name in [*loss,"common","chain_gain"]:
                g = sub(rows,case=name)
                cases[name] = dict(n=integer(total(g,"n")),pp=(total(g,"net")-total(g,"ref"))*100)
            eq(total([cases[k] for k in loss+["common"]],"n"),books["REF"][p]["n"])
            eq(cases["common"]["n"]+cases["chain_gain"]["n"]+d["buys"],books[a][p]["n"])
            eq(sum(u["pp"] for u in cases.values()),
               (dec(one(t["amounts"],path=a,part=p,group="NIGHT")["net"])-
                dec(one(t["amounts"],path="REF",part=p,group="NIGHT")["net"]))*100)
        split(details,eq,"buys sides net xs fee rf".split())
        for k in ("net","xs","fee","rf"):
            eq(details["R"][k],details["R"]["daily_"+k])
    return out


def bound(rows,eq):
    group = sub(rows,group="centers")
    weights = {"goals":("sh","year","dd","days"), "residual":("excess","k","dd","days")}
    result = {}
    for key,fields in weights.items():
        names = []
        for r in group:
            rulers = []
            for alt in group:
                gap = [dec(alt[k])-dec(r[k]) for k in fields]
                if min(gap)>=0 and max(gap)>0:
                    rulers.append(alt["name"])
            require(rulers==r["above_"+key].split(),"front")
            if not rulers:
                names.append(r["name"])
        result[key] = names
    return result


def review(data,edge):
    eq = Checks()
    output = {}
    for number,booklist in BOOKS.items():
        t = data[number]
        names = booklist.split()
        books = by_book(t,names,eq)
        pairs = contrasts(t,names,books,eq)
        risk = exposure(t,names,eq)
        effects = {}
        for p in ("A","B","C") if number=="05" else ("E_A","E_B","E_C"):
            result = {}
            for f in ("year","t","quarter"):
                g = sub(t["days"],p=p,field=f)
                h = sub(t["days"],p="REF",field=f)
                values = {}
                for r in g:
                    x = one(h,key=r["key"])
                    net = dec(r["net"])-dec(x["net"])
                    gross = net+dec(r["fee"])-dec(x["fee"])
                    values[r["key"]] = [gross,net,dec(r["xs"])-dec(x["xs"])]
                eq(sum(v[1] for v in values.values())*PP,books[p]["R"]["net"]-books["REF"]["R"]["net"])
                result[f] = dict(n=len(g), positive=[sum(row[k]>0 for row in values.values()) for k in range(3)],
                                 worst=min((v[1]*PP,s) for s,v in values.items()),
                                 best=max((v[1]*PP,s) for s,v in values.items()),
                                 best_omitted=(sum(v[1] for v in values.values())-min(v[1] for v in values.values()))*PP)
            effects[p] = result
        output[number] = dict(books=books, pairs=pairs, effects=effects, risk=risk)
    for field in (*CASH,"n","load"):
        for p in PARTS:
            for n in ("04","05"):
                eq(output[n]["books"]["REF"][p][field],output["06"]["books"]["REF"][p][field])
    out06 = output["06"]
    out06["morning"] = cash06(data["06"],out06["books"],eq)
    for row in sub(edge,group="paths"):
        book = out06["books"][row["name"]]
        for k,v in book["goals"].items():
            eq(v,row[k])
        eq(book["ranks"]["5"]["K"],row["k"])
        eq(book["R"]["xs"],row["excess"])
    return dict(studies=output,frontier=bound(edge,eq),checks=eq.n,error=eq.error)
