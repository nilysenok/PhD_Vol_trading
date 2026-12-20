"""Sharp boundaries and missing coverage on generated rows only."""
from copy import deepcopy
import math
import sys
import pandas as pd
import pytest
from units01 import verify_sources
sys.path.insert(0,str(verify_sources()))
from gates_s602 import score,decide,PAIRS,PARTS,CONTROL,CENTERS,YEARS,mandatory,TARGET,EXTRA,GROUPS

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


def example():
    data={a:{"primary":{"metrics":GOOD}} for a in CENTERS}
    data["CTRL"]={CONTROL:{"metrics":GOOD}}
    groups=[]
    rows={}
    for a,b in PAIRS+EXTRA:
        for part in PARTS:
            for k in GROUPS:
                groups.append(dict(center=a,control=b,part=part,group=k,mandatory=k in mandatory(a,b),
                                   keys=20,dates=20,tickers=5,status="PASS"))
            if (a,b) not in PAIRS:
                continue
            for metric in ("X","K"):
                rows[f"S6-02:{a}~{b}:{part}:{metric}"]=dict(money="PASS",pp=.001)
    return data,pd.DataFrame(groups),rows


def test_all_decisions():
    books,groups,rows=example()
    rows["S6-02:BT~TT:R1:K"].update(money="REJECT",pp=0.)
    groups.loc[0,["dates","status"]]=[19,"INSUFFICIENT"]
    both=[decide(books,groups,rows,r) for r in ("author","independent")]
    assert both[0]==both[1]
    assert [both[0][p]["stage"] for p in CENTERS]==["INSUFFICIENT","REJECT","CONTINUE","CONTINUE"]
    assert not both[0]["BZ"]["joint_B"] and not both[0]["BT"]["joint_B"]
    assert all(len(g["money"])==16 and g["all_targets"] for g in both[0].values())
    groups.loc[0,"dates"]=20
    with pytest.raises(ValueError):
        decide(books,groups,rows,"author")


def test_joint_support():
    books,groups,rows=example()
    assert decide(books,groups,rows,"author")["BZ"]["joint_B"]
    flag=(groups.center=="BZ")&groups.mandatory
    groups.loc[flag,["dates","status"]]=[19,"INSUFFICIENT"]
    assert not decide(books,groups,rows,"independent")["BT"]["joint_B"]
    groups.loc[flag,"mandatory"]=False
    with pytest.raises(ValueError):
        decide(books,groups,rows,"author")
