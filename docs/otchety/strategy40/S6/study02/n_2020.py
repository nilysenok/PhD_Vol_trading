"""Accounting only. Published yearly and monthly cells, no rerun or selection."""
from decimal import Decimal as D
from aggregate_s602 import published,require,WEIGHT


def audit(tables):
    def contrast(field,metric):
        sides={}
        for p in ("N","REF"):
            rows=[r for r in tables["days"] if r["p"]==p and r["field"]==field]
            sides[p]={r["key"]:D(r[metric]) for r in rows}
            require(len(rows)==len(sides[p]),"duplicate")
        require(set(sides["N"])==set(sides["REF"]),"grid")
        return {k:(v-sides["REF"][k])*(1 if metric=="buy" else WEIGHT) for k,v in sides["N"].items()}
    by={k:contrast("year",k) for k in ("gn","gi","b","dv","net","fee","xs","rf","buy")}
    x=by["xs"]
    require(len(x)==7,"years")
    total=sum(x.values())
    monthly=contrast("period","xs")
    require(len(monthly)==84 and abs(sum(monthly.values())-total)<D("2e-12"),"month summary")
    for year in x:
        require(abs(sum(v for k,v in monthly.items() if k[:4]==year)-x[year])<D("2e-12"),"year split")
    symbols=contrast("t","xs")
    require(len(symbols)==17 and abs(sum(symbols.values())-total)<D("2e-12"),"symbol grid")
    net={}
    for r in tables["ticker_year"]:
        if r["year"]=="2020" and r["p"] in ("N","REF"):
            cell=net.setdefault(r["t"],{})
            require(r["p"] not in cell,"duplicate paper")
            cell[r["p"]]=D(r["net"])*WEIGHT
    delta={k:v["N"]-v["REF"] for k,v in net.items()}
    require(len(delta)==17 and abs(sum(delta.values())-by["net"]["2020"])<D("2e-12"),"net")
    print("year X",x)
    print("all, 2020, all other years")
    for k,d in by.items():
        print(k,sum(d.values()),d["2020"],sum(d.values())-d["2020"])
    print("2020 share",x["2020"]/total)
    print("March, April, other months",monthly["2020-03"],monthly["2020-04"],
          x["2020"]-monthly["2020-03"]-monthly["2020-04"])
    print("2020 net below REF",sorted(k for k in delta if delta[k]<0))
    print("remaining X",total-max(symbols.values()),total-min(symbols.values()))


if __name__=="__main__":
    audit(published())
