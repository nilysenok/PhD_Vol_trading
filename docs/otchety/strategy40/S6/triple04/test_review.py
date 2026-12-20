"""Small fictional panels only. Do not start the reader."""
import json
from itertools import combinations
import pytest
from collect import decode, manifest, FILES, EXTRA, PINS
from measures import Checks, D, PP, integer, portfolio, review, BOOKS, SCORES, PARTS


def ledger(n):
    return dict(buy=str(n),sell=str(n),exp=str(n),u=str(2*n),gn="0",gi="0",b=str(D(".01")*n),
                dv="0",fee=str(n*D(".001")),net=str(n*D(".009")),rf=str(n*D(".001")),
                xs=str(n*D(".008")),n="34",dates="2",active_dates=str(n))


def fictional():
    data = {}
    edge = []
    for s,booklist in BOOKS.items():
        names = booklist.split()
        t = data[s] = {k:[] for k in FILES+EXTRA}
        for i,name in enumerate(names):
            t["scores"].append(dict(p=name,view="primary",vhodov="2",**{k:"1" for k in SCORES.values()}))
            dims = [("part","R1"),("part","R2"),("year","2015"),("year","2019"),("quarter","2015Q1"),
                    ("quarter","2019Q1"),("t","ALFA"),("t","BETA")]
            for field,key in dims:
                t["days"].append(dict(p=name,field=field,key=key,**ledger(1)))
            full = ledger(2)
            full.update(dates="4",n="68")
            t["days"].append(dict(p=name,field="all",key="R",**full))
            for pct in ("1","5","10"):
                t["S"].append(dict(i=str(i),p=pct,removed="1",top=".009",k=".009"))
            if s=="06":
                edge.append(dict(group="paths",name=name,k=str(PP*D(".009")),excess=str(PP*D(".016")),
                                 **{k:"1" for k in SCORES}))
            for part in PARTS:
                n = 2 if part=="R" else 1
                for group in ("DAY","NIGHT"):
                    k = n if (name=="REF")== (group=="NIGHT") else 0
                    v = ledger(k)
                    rows = {k2+f:str(D(v[f])/17) for f in ("net","rf","fee","xs") for k2 in ("","daily_")}
                    t["amounts"].append(dict(path=name,part=part,group=group,buys=str(k),sides=str(2*k),
                                             dates=str(k),unit="100",paid="10",hurdle="20",breakeven="45",**rows))
                if not i:
                    continue
                t["evening"].append(dict(path=name,part=part,day_buys=str(n),**{
                    f+"_"+lbl:str(D(v[f])*w/17) for f in ("net","rf","fee","xs")
                    for v in [ledger(n)] for lbl,w in (("day",1),("night",-1),("delta",0))}))
                if part=="R":
                    continue
                t["replacement"].append(dict(path=name,part=part,case="sold_day",n="1",ref=str(D(".009")/17),net="0"))
                t["pairs"].append(dict(a=name,b="REF",part=part,
                                   **{f+"_"+q:str(PP*D(y)) for f,y in (("net",".009"),("X",".008"),("K","0"))
                                      for q in "ab"},delta_X="0",delta_net="0",delta_K="0"))
            if i:
                for pct in ("1","5","10"):
                    for kind in ("same","exit","entry","only_a","only_b"):
                        k = int(kind=="entry")
                        t["V"].append(dict(a=str(i),b="0",p=pct,kind=kind,n=str(k*2),both=str(k),**{
                            f+"_"+q:str(D(w)*k) for f,w in (("net",".018"),("k",".009"),("out","0")) for q in "ab"}))
        for i,j in combinations(range(len(names)),2):
            for part in PARTS:
                for f in ("common","overlap","net"):
                    t["P"].append(dict(i=str(i),j=str(j),field=f,part=part,n="2" if part=="R" else "1",
                                       corr="",loss="0"))
                t["O"].append(dict(i=str(i),j=str(j),part=part,**{k:"0" for k in
                              ("keys","dates","losses","tickers","loss_i","loss_j","loss_dates")}))
    return data,edge


def test_full():
    data,edge = fictional()
    result = review(data,edge)
    assert result["checks"]>1000
    assert result["studies"]["06"]["morning"]["E_A"]["R"]["cases"]["sold_day"]["n"]==2


@pytest.mark.parametrize("table,col", [("days","net"),("scores","vhodov"),("S","top"),("V","both"),
                                        ("P","n"),("O","keys"),("pairs","delta_X")])
def test_mutation(table,col):
    data,edge = fictional()
    data["04"][table][0][col]="7"
    with pytest.raises(ValueError):
        review(data,edge)


def test_empty():
    assert portfolio(ledger(0),Checks())["bp"]["gross"] is None


@pytest.mark.parametrize("bad",["nan","-1","1.5","Infinity"])
def test_natural(bad):
    with pytest.raises(ValueError):
        integer(bad)


@pytest.mark.parametrize("bad",[b"a,a\n1,2",b"a,b\n1",b"a,b\n1,2,3",b"a,b\n"])
def test_bad_csv(bad):
    with pytest.raises(ValueError):
        decode(bad,1)


@pytest.mark.parametrize("s",list(PINS))
def test_scope(s):
    chosen = FILES+(EXTRA if s=="06" else ())
    allnames = list(chosen)+list(range(PINS[s][2]-len(chosen)))
    text = "\n".join(map(json.dumps,[dict(event="START",calls=0),
                         dict(event="SUCCESS",calls=0,files=dict.fromkeys(allnames,1))]))
    assert tuple(manifest(s,text))==chosen
    with pytest.raises(ValueError):
        manifest(s,text.replace('"calls": 0','"calls": 1'))
