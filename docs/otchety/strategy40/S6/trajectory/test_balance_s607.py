"""Artificial cash postings, changes of calendar part and separately controlled claims."""
from fractions import Fraction
import math
import pandas as pd
import pytest
from balance_s607 import campaigns,calendar,payments,movement,combine,accumulated
from coverage_s607 import PAIRS,PARTS,MATCHES,ACTIVE
from gates_s607 import decide,mandatory,CONTROL
from screen_s607 import earnings
from fixture_s607 import DAY
from matched_s607 import summary
from screen01 import YEARS

ROLES=("author","independent")


def proof(role,sale=112,remaining=False,div=0.,cross=False):
    a=DAY if not cross else pd.Timestamp("2018-12-28")
    b=a if not cross else pd.Timestamp("2019-01-03")
    t=a+pd.Timedelta(hours=12,minutes=40)
    end=b+pd.Timedelta(hours=17,minutes=20)
    # The gap to the purchase and the body after the sale are deliberately very large.
    data=pd.DataFrame([(a+pd.Timedelta(hours=12),12.,22.,0.,.2),(t,112.,112.,1.,.1),
                       (end,float(sale),float(sale) if remaining else 200.,float(remaining),div)],
                      columns=["vremya","open","close","position","div"]).assign(ticker="AFLT")
    cash,cum,_,_=payments(data,role)
    change,acc=movement(data,role)
    assert cash[0]==change[0]==0 and change[1]==0 and cash[1]==-.0005
    assert math.isclose(acc[2],math.log(sale/112),abs_tol=1e-14)
    assert math.isclose(cum[2],math.log(sale/112)+.87*div-.0005*(2-remaining),abs_tol=1e-14)
    sold=pd.NaT if remaining else end
    trades=pd.DataFrame([("AFLT",t,sold,cum[2])],columns=["ticker","vhod","vyhod","rezultat"])
    source=dict(trades=trades,positions=data)
    marked=remaining or cross
    partial=cum[1] if cross else cum[2]
    rank=pd.DataFrame([("AFLT",t,part,partial,cum[2]-partial,a,marked) for part in ["R","R1"]],
                      columns=["ticker","vhod","part","value","carry","day","mark"])
    result=campaigns("A",source,rank,role,calendar({"A":source},role)).iloc[0]
    assert bool(result.crosses)==cross and bool(result.mark)==remaining
    assert result.fees==(.0005 if marked else .001)
    assert result.dividends==(0 if cross else .87*div)
    assert result["move"]==(0 if cross else acc[2])
    return result


@pytest.mark.parametrize("price",[111.72,112.,112.28])
@pytest.mark.parametrize("mark",[True,False])
@pytest.mark.parametrize("cross",[True,False])
@pytest.mark.parametrize("div",[0.,.03])
def test_flow(price,mark,cross,div):
    a,b=[proof(role,price,mark,div,cross) for role in ROLES]
    pd.testing.assert_series_equal(a,b,check_exact=True)


@pytest.mark.parametrize("accepted,excluded,sign",[(112,112,0),(112,111.72,1),(112.28,111.72,1)])
def test_net_and_movement(accepted,excluded,sign):
    for role in ROLES:
        yes,no=proof(role,accepted),proof(role,excluded)
        shifted=no.copy()
        shifted["path"]="AS"
        with pytest.raises(ValueError):
            combine([pd.DataFrame([shifted,shifted])])
        rows=[("AFLT",DAY+pd.Timedelta(days=i),3,i,x.original,x.fresh,Fraction(x.exact),(),
               x["move"],x.move_fresh,Fraction(x.move_exact)) for i,x in enumerate((yes,no))]
        s=summary(rows,role)
        for axis in ("net","move"):
            assert s[axis]["sign"]==sign and s[axis]["stable"]
        assert (yes.original>0)==(accepted>112)
        if not sign:
            assert yes.original==no.original==-.001 and yes["move"]==no["move"]==0


def test_same_price_larger_payout():
    for role in ROLES:
        a,b=proof(role,112,False,.01),proof(role)
        assert a.original>b.original and a["move"]==b["move"]
        shifted=a.copy()
        shifted["path"]="AS"
        with pytest.raises(ValueError,match="nonidentical"):
            combine([pd.DataFrame([b,shifted])])


def test_rate_and_carry():
    friday=pd.Timestamp("2018-12-28")
    thursday=pd.Timestamp("2019-01-03")
    trades=pd.DataFrame([("AFLT",friday+pd.Timedelta(hours=12,minutes=40),thursday+pd.Timedelta(hours=10))],
                        columns=["ticker","vhod","vyhod"])
    current=pd.DataFrame(dict(den=[friday,thursday],ticker="AFLT",net=[.01,.03],X=[.005,.028]))
    reference=current.assign(net=[0.,.025],X=[0.,.024])
    paths={p:dict(trades=trades) for p in ACTIVE}
    books={p:current for p in ACTIVE}
    books["REF"]=reference
    for role in ROLES:
        result=earnings(paths,books,role)
        for part,net,x in (("R1",.01,.005),("R2",.03,.028)):
            assert result["A:"+part]==dict(day_net=net/17,day_X=x/17,prompt_net=0,prompt_X=0)
        assert math.isclose(result["E_A:R2"]["vs_REF"],.005/17)


@pytest.mark.parametrize("role",ROLES)
def test_decision(role):
    metrics=dict(years={str(y):1. for y in YEARS},sharpe_ew=3.,dohodnost_pct=4.,prosadka_pct=-4.,
                 dolya_pribylnyh_dnej_pct=65.,mera=2.,without_best5=1.)
    books={p:{"primary":{"metrics":metrics}} for p in ACTIVE}
    books["CTRL"]={CONTROL:{"metrics":metrics}}
    groups=pd.DataFrame(sorted(mandatory()),columns=["center","control","part","group"])
    groups=groups.assign(status="PASS",dates=20,tickers=5)
    checks={f"S6-07:{a}~{b}:{p}:{k}":dict(pp=1.,money="PASS") for a,b in PAIRS
            for p in PARTS for k in ("X","K")}
    matched={f"{a}~{b}:{p}":dict(all={k:dict(stable=True,sign=1) for k in ("move","net")})
             for a,b in MATCHES for p in PARTS}
    positive=dict(day_net=.1,day_X=.05,prompt_net=.1,prompt_X=.05)
    day={c+":"+p:dict(positive,vs_REF=.1) if c.startswith("E_") else positive for c in ACTIVE for p in PARTS}
    stats=dict(rows=checks,match=matched,earnings=day)
    res=decide(books,groups,stats,role)
    assert [len(r["money"]) for r in res.values()]==[78,62,62]
    assert all(r["stage"]=="CONTINUE" for r in res.values())
    matched["A~AS:R1"]["all"]["move"]["sign"]=0
    matched["E_C~E_CH:R2"]["all"]["net"]["stable"]=False
    groups.loc[groups.center=="B",["dates","status"]]=[19,"INSUFFICIENT"]
    failed=decide(books,groups,stats,role)
    assert [r["stage"] for r in failed.values()]==["REJECT","INSUFFICIENT","REJECT"]
    assert failed["C"]["unstable"]==["D_net:E_C~E_CH:R2"]
    with pytest.raises(ValueError):
        decide(books,groups.iloc[1:],stats,role)
