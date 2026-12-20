"""Sharp boundaries and missing coverage on generated rows only."""
from copy import deepcopy
import math
import sys
import pandas as pd
import pytest
from units01 import verify_sources
sys.path.insert(0,str(verify_sources()))
from gates_s605 import score,decide,PAIRS,PARTS,CONTROL,CENTERS,YEARS,mandatory,TARGET,EXTRA,GROUPS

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


from gates_s605 import needed,MATCHES


def example():
    data={a:{"primary":{"metrics":GOOD}} for a in CENTERS}
    data["CTRL"]={CONTROL:{"metrics":GOOD}}
    groups=[dict(center=a,control=b,part=part,group=k,mandatory=m,
                 keys=20,dates=20,tickers=5,status="PASS") for (a,b,part,k),m in needed().items()]
    rows={f"S6-05:{a}~{b}:{p}:{k}":dict(money="PASS",pp=.001)
          for a,b in PAIRS for p in PARTS for k in ("X","K")}
    ok=dict(buys=20,dates=20,papers=5,enough=True)
    stats={a+"_"+b+"_"+p:{"all":dict(sign=1,weight=20,left=ok.copy(),right=ok.copy())}
           for p in PARTS for a,b in MATCHES}
    absolute={a+":"+p+":"+k:.01 for p in PARTS for a in CENTERS for k in ("net","X")}
    return data,pd.DataFrame(groups),rows,stats,absolute


@pytest.mark.parametrize("role",["author","independent"])
def test_decision(role):
    data,g,z,m,x=example()
    result=decide(data,g,z,role,m,x)
    assert [len(r["money"]) for r in result.values()]==[32,26,42]
    assert set(r["stage"] for r in result.values())=={"CONTINUE"}
    assert g[g.mandatory].groupby("center").size().to_dict()==dict(A=64,B=52,C=84)
    x["A:R1:X"]=0.
    z["S6-05:B~BU:R1:K"].update(money="REJECT",pp=0.)
    m["C_CG_R1"]["all"]["sign"]=-1
    assert {r["stage"] for r in decide(data,g,z,role,m,x).values()}=={"REJECT"}
    g.loc[(g.center=="A")&(g.control=="orientation"),["dates","status"]]=[19,"INSUFFICIENT"]
    assert decide(data,g,z,role,m,x)["A"]["stage"]=="INSUFFICIENT"
    m["A_AJ_R2"]["all"]["left"]["dates"]=18
    with pytest.raises(ValueError):
        decide(data,g,z,role,m,x)


@pytest.mark.parametrize("stop,n,late",[("2020-03-07",0,False),("2020-03-15",5,False),
                                      ("2020-03-16 10:00",6,False),("2020-03-16 10:10",6,True),
                                      ("2020-03-17",7,True)])
def test_weekday(stop,n,late):
    from duration_s605 import duration
    for role in ("author","independent"):
        q=duration(pd.Timestamp("2020-03-06 18:20"),pd.Timestamp(stop),role)
        assert q==(pd.Timestamp("2020-03-16 10:00"),n,n>6,late)
