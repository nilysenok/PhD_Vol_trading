"""Small hand-written numbers, including missing estimates and turnover."""
from decimal import Decimal as D
import pytest
from report_conflict import input_counts
from report_numbers import show,render,scaled,divided


def panel():
    a=dict(part="R1",field="side_A",key="2",keys="52",raw_A="12",bought_A="9")
    h=dict(part="R1",center="A",control="orientation")
    r=dict(h,group="right_plus",keys="12",dates="6",tickers="5")
    b=dict(h,group="buy_plus",keys="9",dates="5",tickers="5")
    return dict(signals=[a],support=[r,b],state=[dict(path="A",part="R1",state="READY",n="301")])


@pytest.mark.parametrize("arg,places,wanted",[(None,3,"—"),("",0,"—"),("0",3,"0"),("-0.00006",3,"−6,0000E−5"),
    ("10",0,"10"),("11555",0,"11 555"),("-0.100",3,"−0,100"),("0.7655",3,"0,766")])
def test_render(arg,places,wanted):
    assert show(arg,places)==wanted


def test_scale():
    assert divided(145,0)=="—" and divided(0,1)=="0"
    assert scaled("0.17")=="1,000"
    assert show(D("0.0005")*10000,1)=="5,0"


def test_labels():
    assert render(["A","B"],[["X","Y"]])=="| A | B |\n| --- | ---: |\n| X | Y |"
    with pytest.raises(ValueError):
        render(["A","B"],[["X"]])


def test_unit():
    with pytest.raises(ValueError):
        show("1.2",0)


def test_counts():
    signal,n,groups=input_counts(panel(),"A","R1",2)
    assert n==301 and signal["keys"]=="52" and groups==["12/6/5","9/5/5"]
    assert divided(int(signal["raw_A"])*100,signal["keys"],2)=="23,08"
    assert divided(int(signal["bought_A"])*100,signal["raw_A"],2)=="75,00"


@pytest.mark.parametrize("field,new",[("raw_A","14"),("bought_A","15"),("keys","302"),("keys","11")])
def test_mismatch(field,new):
    t=panel()
    t["signals"][0][field]=new
    with pytest.raises(ValueError):
        input_counts(t,"A","R1",2)


def test_empty():
    t=panel()
    t["signals"][0].update(keys="0",raw_A="0",bought_A="0")
    for item in t["support"]:
        item.update(keys="0",dates="0",tickers="0")
    t["state"]=[]
    signal,n,groups=input_counts(t,"A","R1",2)
    assert n==0 and groups==["0/0/0","0/0/0"]


def test_periods():
    from report_spread import ranges
    z=[dict(field="t",key=str(j),xs=value) for j,value in enumerate(("0.1","0","0.1","-1.10"))]
    assert ranges(z,"t")==("3",D("-1.1"),"0",D("0.1"),2,1)
    with pytest.raises(ValueError):
        ranges([], "t")
    with pytest.raises(ValueError):
        ranges([*z,z[0]],"t")


def test_savings():
    from report_spread import relative
    r=[dict(i="0",period="R",gross="2",fee="1",net="1",rf="0.5",xs="0.5"),
       dict(i="1",period="R",gross="3",fee="4",net="-1",rf="1",xs="-2")]
    assert relative(dict(C=r),"REF","ALL")==(-1,3,2,D("0.5"),D("2.5"))
    r[1]["fee"]="3"
    with pytest.raises(ValueError):
        relative(dict(C=r),"REF","ALL")
