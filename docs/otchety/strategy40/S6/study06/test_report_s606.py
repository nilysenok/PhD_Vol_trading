"""Small, independent examples of aggregate and display checks."""
import pytest
from aggregate_s606 import (D,dominates,records,NAMES,frontier,COLUMNS,TARGET,coordinates,screens,
                            CENTERS,one,PRIMARY)
from report_numbers import show,render,div,pp
from report_risk import overlap,extrema
from report_path import counts


def test_join():
    assert one(records(b'i,b\n1,0.5\n2,NA\n'),i=2)['b']=='NA'
    with pytest.raises(ValueError):
        one(records(b'i,b\n1,0.5\n1,0.2\n'),i=1)


@pytest.mark.parametrize('bad',[".3","-1.1","NaN","Inf"])
def test_integer(bad):
    with pytest.raises((ArithmeticError,ValueError)):
        show(bad,0)


@pytest.mark.parametrize('v,places,expected',[(1,0,"1"),("1.0",0,"1"),("",3,"—"),(None,3,"—"),
                          ("0",3,"0"),("-0.001",3,"−0,001"),("2.7e-18",3,"2,7000E−18")])
def test_show(v,places,expected):
    assert show(v,places)==expected


def test_ratios():
    assert pp("-0.005")=="−0,5000"
    assert div(2,0)=="—" and div(None,3)=="—" and div(-1,4,10000)=="−2500,000"
    assert counts(dict(n="1",dates="1",papers="1"))=="1/1/1"
    assert extrema([],"i",D(100))=="—"
    assert extrema([dict(net="0",i="x"),dict(net="-.2",i="a")],"i",D(1))=="a / −0,2000"


def test_table():
    assert render(["A","B"],[["n","1"]]).splitlines()[-1]=="| n | 1 |"
    with pytest.raises(ValueError):
        render(["a"],[["1","2"]])


def test_pareto():
    x,y=[dict(zip("abc",row)) for row in ((1,1,1),(1,2,0))]
    assert not dominates(x,y,"ab") and not dominates(y,x,"abc")
    assert dominates(y,x,"ab") and not dominates(x,x,"abc")


def scenario():
    m={val:"2" for val in COLUMNS.values()}
    m.update({str(i):"1.0" for i in range(2015,2022)})
    s=[dict(p="CTRL",view="normalized_cut_fullraw",**m)]
    s.extend(dict(p=name,view="primary",**m) for name in NAMES)
    c=[dict(i=str(i),period="R",xs="3") for i in range(25)]
    r=[dict(i=str(i),p="5",k="2") for i in range(25)]
    tests=[dict(center=a,missing="1",unstable="0",passed="True",stage="INSUFFICIENT") for a in PRIMARY]
    return dict(scores=s,C=c,S=r,tests=tests)


def test_fronts():
    t=scenario()
    ref=coordinates(t,"REF")
    old={"REF":dict(ref),**{"past"+str(i):dict(ref) for i in range(24)}}
    f=frontier(t,old)
    assert len(f)==63
    assert all(not row["above_goals"] and not row["above_residual"] for row in f)
    one(t["scores"],p="E_C")["sharpe_ew"]="2.01"
    for r in frontier(t,old):
        assert (r["above_goals"]=="E_C")==(r["name"]!="E_C")
    old["REF"]["sh"]=D(1)
    with pytest.raises(ValueError):
        frontier(t,old)


def test_votes():
    t=scenario()
    row=one(t["scores"],p="A")
    row["2015"]=""
    assert one(screens(t),name="A")["failed_years"]=="2015"
    assert one(screens(t),name="E_A")["stage"]=="INSUFFICIENT"
    assert one(screens(t),name="E_CU")["stage"]=="CONTROL"
    for key,v in TARGET.items():
        row[COLUMNS[key]]=str(v)
    assert one(screens(t),name="A")["goals"]==""


def test_overlapping_positions():
    key=dict(i="0",j="24",part="R1")
    t=dict(P=[dict(**key,field="overlap",n="3",loss="0"),dict(**key,field="common",n="4")],
           O=[dict(**key,dates="2",tickers="1",keys="2",losses="1",loss_i="-.1",loss_j="-.2")])
    r=overlap(t,"REF","E_C","R1")
    assert r[1:]==["4","3","0","2","1","2","1","−10,0000","−20,0000"]


def near(a,b):
    if abs(D(a)-D(b))>D("2e-10"):
        raise ValueError("amount")


def bill(closed):
    n=D(1+closed)
    fee=D(".0005")*n
    gross=D(".003")
    profit=gross-fee
    rf=D(".0004")
    x=profit-rf
    return dict(buys=1,closed=closed,sides=n,fee=fee/17,rf=rf/17,net=profit/17,xs=x/17,b=gross/17,
                dv=0,gi=0,gn=0,unit=30,paid=5*n,hurdle=5*n+4,breakeven=26/n,
                stress1=(x-n/10000)/17,stress5=(x-n*5/10000)/17)


@pytest.mark.parametrize("closed",[0,1])
@pytest.mark.parametrize("key","sides paid unit hurdle breakeven rf b net stress1 stress5".split())
def test_charge(closed,key):
    from audit_fields import units
    x=bill(closed)
    units(x,near)
    x[key]+=1
    with pytest.raises(ValueError):
        units(x,near)


def test_empty():
    from audit_fields import units
    z={k:0 for k in bill(1)}
    for k in ("unit","paid","breakeven","hurdle"):
        z[k]=""
    units(z,near)
    z["unit"]="0"
    with pytest.raises(ValueError):
        units(z,near)


def test_active_flows():
    from audit_fields import nights
    cases=[dict(path="E_B",part="R1",case=k,n="1",ref=str(ref),net=str(net)) for k,ref,net in
           (("common",2,2),("failed_day",4,0),("chain_gain",0,-1),("order_only",0,0))]
    amounts=[dict(path=a,group=g,part="R1",buys=str(n),net=str(v)) for a,g,n,v in
             (("REF","NIGHT",2,6),("E_B","NIGHT",2,1),("E_B","DAY",0,0),("B","DAY",1,3))]
    m=[dict(left="E_B",right="B",part="R1",fill_a="False",fill_b="True",n="1",net_left="0",net_right="3")]
    t=dict(morning=m,replacement=cases,amounts=amounts)
    nights(t,"E_B","R1",near)
    cases[-1]["case"]="failed_day"
    with pytest.raises(ValueError,match="night purchases"):
        nights(t,"E_B","R1",near)


def test_receipt_identity():
    from check_printed import gate
    gate('0'*9,'7'*64)
    for commit,pin in [('1'*8,'e'*64),('1'*41,'0'*64),('3'*9,'2'*63),('--bad-rev','9'*64),('e'*9,'b'*63+'x')]:
        with pytest.raises(ValueError):
            gate(commit,pin)
