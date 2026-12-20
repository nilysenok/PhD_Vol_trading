"""Invented nested cells with the same coarse histogram and different fine weights."""
from copy import deepcopy
import pytest
from mass02 import mass

NAMES={"T"+str(i) for i in range(17)}
YEARS={"2019","2020","2021"}


def specimen():
    # Two fine cells (1,5),(5,1) share one (ticker,early) bin. Weight 2, upper bound 6.
    data=dict(weight=2,common=2,raw0_n=6,raw1_n=6,matched0_n=6,matched1_n=6,
        raw0_tickers=1,raw1_tickers=1,matched0_tickers=1,matched1_tickers=1,
        means='[[0,0,0],["1/3","2/5","3/7"]]',contrasts='[{"ratios":[[1,3],[2,5],[3,7]]}]')
    rows=[dict(ticker="T0",early=False,side=i,total=6,common=6,excluded=0) for i in (0,1)]
    gone={k:0 for k in data}
    gone.update(means=None,contrasts=None)
    cuts=[dict(gone if i=="T0" or i=="2020" else data,excluded=i) for i in sorted(NAMES|YEARS)]
    return data,rows,cuts


def test_groups():
    data,rows,cuts=specimen()
    v=mass(data,rows,cuts,NAMES,YEARS)
    assert v["weight"]==2 and v["upper"]==6 and v["tickers"]["T0"]==2
    for a in [data,*cuts]:
        if a["weight"]:
            a.update(weight=6,common=1)
    assert mass(data,rows,cuts,NAMES,YEARS)["weight"]==6
    for a in [data,*cuts]:
        if a["weight"]:
            a["weight"]=5
    with pytest.raises(ValueError):
        mass(data,rows,cuts,NAMES,YEARS)


def test_empty():
    data,rows,cuts=specimen()
    empty=next(r for r in cuts if r["excluded"]=="T0")
    cuts=[dict(empty,excluded=t) for t in sorted(YEARS|NAMES)]
    assert mass(empty,[],cuts,NAMES,YEARS)["weight"]==0


@pytest.mark.parametrize("key,value",[("weight",1),("common",1),("raw0_n",7),("raw1_n",5),
                ("matched1_n",5),("matched0_tickers",0),("means",'[[0,0,0],[1,1,1]]'),
                ("contrasts",'[{"ratios":[[1,3],[2,5],[3,8]]}]')])
def test_one_missing(key,value):
    data,rows,cuts=specimen()
    next(r for r in cuts if r["excluded"]=="T3")[key]=value
    with pytest.raises(ValueError):
        mass(data,rows,cuts,NAMES,YEARS)


def test_year_inequality():
    data,rows,cuts=specimen()
    next(r for r in cuts if r["excluded"]=="2020")["weight"]=1
    with pytest.raises(ValueError):
        mass(data,rows,cuts,NAMES,YEARS)


def test_count_repetition():
    data,rows,cuts=specimen()
    with pytest.raises(ValueError):
        mass(data,[*rows,deepcopy(rows[0])],cuts,NAMES,YEARS)
