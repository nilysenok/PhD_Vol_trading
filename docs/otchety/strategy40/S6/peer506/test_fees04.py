"""One real-sized index of names with constructed money and no history."""
from fractions import Fraction as Q
import pytest
from check506 import Check
from fees04 import BOOKS,PARTS,DAY,YEARS,commission,inventory,portfolios


def total(a,buy,sell):
    unit=Q(1 if a=="REF118" else float(Q(2000,2001)))
    u=float(unit*(buy+sell)/17)
    return dict(u=u,buy=buy,sell=sell,fee=u*.0005)


@pytest.mark.parametrize('book',BOOKS)
@pytest.mark.parametrize('buy,sell',[(31,31),(25,24),(0,0)])
def test_nominal(book,buy,sell):
    t=total(book,buy,sell)
    commission(book,t,Check())
    for col in ("fee","u","buy"):
        with pytest.raises(ValueError):
            commission(book,{**t,col:t[col]+.0001},Check())
    if buy:
        other="E_REF" if book=="REF118" else "REF118"
        with pytest.raises(ValueError):
            commission(book,total(other,buy,sell),Check())


def books():
    entries={t:[] for t in ("components","path","reserve","delay","ticker_year","clock",
                            "slices","scores","trades","hours","season","tail")}
    for a in BOOKS:
        def add(table,**row):
            entries[table].append(dict(book=a,**row))
        def money(x):
            z=total(a,x,x)
            return dict(z,net=-z["fee"],xs=-z["fee"],gn=0.,gi=0.,dv=0.,b=0.,rf=0.)
        full=money(2)
        add("scores",trades=2)
        add("trades",group="all",sum_net=full["net"])
        for i in range(4):
            add("hours",hour=i,net=full["net"] if not i else 0.)
        add("season",net=full["net"])
        for t in range(17):
            for y in YEARS:
                add("ticker_year",t=str(t),year=y,**money(int(t==0 and y in ["2015","2019"])))
        for g in ("t","year","month","quarter","regime","vol","liq","losses","total"):
            add("slices",group=g,label="R",**full)
        add("tail",removed=full["net"],left=0.,top=5)
        for part in PARTS:
            z=money(1)
            add("slices",group="part",label=part,**z)
            add("clock",part=part,net=z["net"],x=z["xs"],entry_net=z["net"],funding=0.,
                n=1,fee=z["fee"],clean=z["net"],k=0.,reduced=0.)
            if a!="REF118":
                add("components",kind="DAY" if a in DAY else "NIGHT",net=z["net"],part=part)
            if a in DAY:
                add("path",part=part,net_sum=17*z["net"])
    return entries


@pytest.mark.parametrize('t',["components","path","reserve","delay"])
def test_scope(t):
    x=books()
    inventory(x)
    x[t].append(dict(book="REF118"))
    with pytest.raises(ValueError):
        inventory(x)


def test_evening():
    x=books()
    x["path"].append(dict(book="E_REF"))
    with pytest.raises(ValueError):
        inventory(x)


def test_full():
    d=books()
    result=portfolios(d,Check())
    assert len(result)==78
    assert result["REF118","R"]["net"] < result["E_REF","R"]["net"]
    assert result["E_REF","R1"]["day"]==0
    assert result["A","R2"]["night"]==0
    d["path"][0]["net_sum"]*=17
    with pytest.raises(ValueError):
        portfolios(d,Check())


def test_hours():
    d=books()
    d["hours"][0]["hour"]=1
    with pytest.raises(ValueError):
        portfolios(d,Check())
