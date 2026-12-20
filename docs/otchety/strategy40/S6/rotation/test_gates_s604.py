"""Sharp boundaries and missing coverage on generated rows only."""
from copy import deepcopy
import math
import sys
import pandas as pd
import pytest
from units01 import verify_sources
sys.path.insert(0,str(verify_sources()))
from gates_s604 import score,decide,PAIRS,PARTS,CONTROL,CENTERS,mandatory
from coverage_s604 import ACTIVE
from screen01 import YEARS
from gates_s6 import TARGET

GOOD=dict(mera=.4,without_best5=1.,years={str(y):.01 for y in YEARS},**TARGET)


def evaluate(scores):
    one,two=[score(scores,GOOD,role) for role in ("author","independent")]
    assert one==two
    return one


def test_equal():
    g=evaluate(GOOD)
    assert all(g["primary"].values()) and all(g["target"].values())
    assert evaluate(dict(GOOD,sharpe_ew=1.5))["primary"]["sharpe"]


@pytest.mark.parametrize("name",TARGET)
def test_goal(name):
    bad=dict(GOOD)
    bad[name]=math.nextafter(bad[name],-math.inf)
    assert not evaluate(bad)["target"][name]


@pytest.mark.parametrize("name,threshold,direction,key",[
  ("mera",.4,1,"measure"),("sharpe_ew",1.5,0,"sharpe"),
  ("prosadka_pct",-4.7,-5,"drawdown"),("without_best5",1.,0,"without_best5")])
def test_failure(name,threshold,direction,key):
    assert not evaluate(dict(GOOD,**{name:math.nextafter(threshold,direction)}))["primary"][key]


@pytest.mark.parametrize("v",[0.,-1.,math.nan])
def test_empty_year(v):
    scores=deepcopy(GOOD)
    scores["years"]["2018"]=v
    out=evaluate(scores)
    assert not out["primary"]["years"]
    assert out["undefined"]==(["2018"] if math.isnan(v) else [])


@pytest.mark.parametrize("v",[True,math.nan,math.inf,-math.inf])
def test_invalid(v):
    with pytest.raises(ValueError):
        evaluate(dict(GOOD,sharpe_ew=v))


def inputs():
    books={k:dict(primary=dict(metrics=GOOD)) for k in ACTIVE}
    books["CTRL"]={CONTROL:dict(metrics=GOOD)}
    groups=pd.DataFrame(sorted(mandatory()),columns=["center","control","part","group"])
    groups=groups.assign(dates=20,tickers=5,status="PASS")
    rows={f"S6-04:{a}~{b}:{p}:{k}":dict(pp=1.,money="PASS") for a,b in PAIRS for p in PARTS for k in ("X","K")}
    stats=dict(rows=rows,match={},early={},margin={},earnings={})
    for t in PARTS:
        for x in "ABCW":
            stats["match"][x+"_"+t]=dict(all=dict(sign=1))
        for x in ACTIVE:
            key=x+"_"+t
            for kind in ("margin","early"):
                stats[kind][key]=dict(all=dict(sign=1))
            stats["earnings"][key]=dict(positive=1,clean_positive=1,X_positive=1)
    return books,groups,stats


@pytest.mark.parametrize("role",["author","independent"])
def test_stages(role):
    books,g,s=inputs()
    got=decide(books,g,s,role)
    assert sum(len(v["money"]) for v in got.values())==162
    assert all(v["stage"]=="CONTINUE" for v in got.values())
    s["match"]["W_R1"]["all"]["sign"]=-1
    s["early"]["E_C_R2"]["all"]["sign"]=0
    g.loc[0,["dates","status"]]=[19,"INSUFFICIENT"]
    outcome=decide(books,g,s,role)
    assert [outcome[k]["stage"] for k in CENTERS]==["INSUFFICIENT","REJECT","REJECT"]
    g.loc[0,"dates"]=20
    with pytest.raises(ValueError):
        decide(books,g,s,role)


def test_keys():
    books,g,s=inputs()
    g.loc[0,"group"]="fake"
    with pytest.raises(ValueError):
        decide(books,g,s,"author")
