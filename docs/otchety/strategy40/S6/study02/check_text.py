"""Verify printed table entries against the published S6-02 aggregates."""
from decimal import Decimal as D
from aggregate_s602 import HERE,one,published,NAMES,require,WEIGHT
from check_totals import matching,total


def matrices(name):
    result=[]
    for block in (HERE/name).read_text().split("\n\n"):
        if block.startswith("|"):
            result.append([[s.strip() for s in r.strip("|").split("|")] for r in block.splitlines()[2:]])
    return result


def same(got,want):
    number=D(got.replace(" ","").replace("−","-").replace(",","."))
    require(abs(number-D(want))<=D("0.5")*D("10")**number.as_tuple().exponent,(got,str(want)))


def check(row,expected):
    require(len(row)==len(expected),row)
    for x,y in zip(row,expected):
        same(x,y)
    return len(row)


def validate():
    t=published()
    counts,changed,contrasts=matrices("REPORT.md")
    cost,wait,scores,years,qs,exclusion,risk=matrices("REVISION.md")
    n=0
    flow={p:matching(t["time"],path=p) for p in NAMES}
    ranks={p:one(t["S"],i=i,p=5) for i,p in enumerate(NAMES)}
    money={p:one(t["C"],i=i,period="R") for i,p in enumerate(NAMES)}
    for p,*values in counts:
        rows=flow[p]
        n+=check(values,[total(rows,"allowed"),total(rows,"allowed")-total(rows,"selected"),
             total(rows,"selected"),total(matching(rows,own="div"),"n"),total(rows,"filled"),
             total(rows,"unclosed")])
    for name,left,right,x,y in changed:
        a,b=name.split(" / ")
        parts=matching(t["support"],center=a,control=b)
        for cell,side in zip((left,right),("left","right")):
            n+=check(cell.split(" и "),[one(parts,part=k,group="bought_"+side)["keys"] for k in ("R1","R2")])
        causes=matching(t["causes"],a=a,b=b)
        n+=check([x,y],[total(matching(causes,group=s+"_permit"),"net_"+s) for s in "ab"])
    for name,*cells in contrasts:
        a,b=name.split(" / ")
        rows=matching(t["pairs"],a=a,b=b)
        dates=min(int(v["dates"]) for v in matching(t["support"],center=a,control=b,mandatory=True))
        n+=check(cells,[one(rows,part=z)[k] for z in ("R1","R2") for k in ("delta_X","delta_K")]+[dates])
    for name,*cells in cost:
        a,b=name.split(" − ")
        n+=check(cells,[(D(table[a][k])-D(table[b][k]))*WEIGHT for table,k in
                        [(money,k) for k in ("gross","fee","rf","xs")]+[(ranks,"k")]])
    for p,*cells in wait:
        rows=flow[p]
        n+=check(cells,[total(rows,k)*WEIGHT for k in ("paid_wait","gap","exit_gap")]+
                 [money[p]["u"],D(money[p]["limit"])*10000,D(money[p]["xs"])*10000/total(rows,"filled")])
    for p,*cells in scores:
        record=one(t["scores"],p=p,view="normalized_cut_fullraw" if p=="CTRL" else "primary")
        n+=check(cells[:7],[record[k] for k in ("sharpe_ew","dohodnost_pct","prosadka_pct",
                 "dolya_pribylnyh_dnej_pct","mera","without_best5","ekspoziciya_pct")])
        if p!="CTRL":
            ctrl=one(t["scores"],p="CTRL",view="normalized_cut_fullraw")
            sh,ret,dd,pos,measure,w5=[D(record[k]) for k in ("sharpe_ew","dohodnost_pct","prosadka_pct",
                                       "dolya_pribylnyh_dnej_pct","mera","without_best5")]
            n+=check(cells[7:],[sum((sh>=D("1.5"),measure<=D(ctrl["mera"]),dd>=D(ctrl["prosadka_pct"]),
                 w5>=1,all(D(record[str(y)])>0 for y in range(2015,2022)))),
                 sum((sh>=D("2.06"),ret>=D("3.70"),dd>=D("-4.70"),pos>=D("61.4")))])
    for p,*cells in years:
        n+=check(cells,[D(one(t["days"],p=p,field="year",key=y)["xs"])*WEIGHT for y in range(2015,2022)])
    for p,*cells in qs:
        m=matching(t["quantiles"],p=p,field="all")
        n+=check(cells,[D(one(m,measure="net")[k])*100 for k in ("mean","q10","median","q90")]+
                 [D(one(m,measure=k)["median"])*100 for k in ("lo","hi","evening","first")])
    for p,*cells in exclusion:
        n+=check(cells,[D(one(t["S"],i=NAMES.index(p),p=k)["k"])*WEIGHT for k in (1,5,10)]+
                 [ranks[p]["removed"],D(ranks[p]["share"])*100])
    for pair,*cells in risk:
        a,b=pair.split(" / ")
        rows=matching(t["P"],i=NAMES.index(a),j=NAMES.index(b),part="R")
        n+=check(cells,[one(rows,field=f)[k] for f,keys in (("net",["corr"]),("common",["n","corr"]),
                        ("overlap",["n","corr","loss"])) for k in keys])
    return n


if __name__=="__main__":
    print(validate())
