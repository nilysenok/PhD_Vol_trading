"""Small signed-number and cash examples. No portfolio files."""
from decimal import Decimal as D
import pytest
from report_actions import evening,motion,flips
from report_numbers import show,scaled,divided


def fixture():
    rows=[dict(a="E_A",b="REF",session="NIGHT",group=k,n="1",net_a=x,net_b=y)
          for k,x,y in (("same","0.1","0.1"),("only_a","-0.1","0"),("only_b","0","-0.2"),
                        ("changed_exit","0.2","0.1"),("unfilled","0","0"))]
    return dict(causes=rows,time=[
        dict(path="E_A",session="DAY",hold="0.02",delay="-0.01",dividends="0.02",commission="0.01"),
        dict(path="REF",session="NIGHT",filled="3")],
        days=[dict(p=k,field="all",net=x) for k,x in (("A","0.03"),("E_A","0.22"),("REF","0"))])


def test_evening():
    n,v=evening(fixture(),"E_A")
    assert n==[1,1,1]
    assert v==tuple(map(D,[".02","-.2","-.1",".1",".22",".19"]))


@pytest.mark.parametrize("i,key,value",[(1,"net_a","0"),(2,"net_b","0"),(3,"n","0"),(4,"net_a",".01")])
def test_bad(i,key,value):
    t=fixture()
    t["causes"][i][key]=value
    with pytest.raises(ValueError):
        evening(t,"E_A")


def test_flips():
    rows=[dict(exclusion=x,sign=y) for x,y in (("all","1"),("prefix","0"),("MOEX",""),("2017","0"),("2015","-1.0"))]
    assert flips(rows,rows[0])=="2/2"
    assert flips(rows,rows[2])=="—"


def test_motion():
    r=dict(p="A",part="R1",field="move",key="later",n="2",before="12",delay="-23",after_fee="15")
    t=dict(motion=[r])
    assert motion(t,"A","R1")== (2,[0,2,0,0,0,0],[12,-23,15])
    assert motion(t,"A","R2")[0]==0
    r["delay"]="23"
    with pytest.raises(ValueError):
        motion(t,"A","R1")


@pytest.mark.parametrize("x",[-1,1])
def test_tiny(x):
    assert show(D(x)*D("0.00000000001")).endswith("E−11")
    assert show(-D(0))=="0"
    assert scaled(None)=="—" and scaled("0")=="0" and scaled("17")=="100,000"
    assert divided("0","0")=="—" and divided("0","1")=="0"
