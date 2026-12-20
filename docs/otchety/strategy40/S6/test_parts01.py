"""Synthetic overnight entries straddling a year and a carry across the part boundary."""
import pandas as pd
import pytest

from parts01 import SYMBOLS,YEARS,reconcile


def toy():
    dates = pd.to_datetime([str(y)+"-12-28" for y in YEARS])
    paper = SYMBOLS[0]
    axis = pd.MultiIndex.from_product([SYMBOLS,dates],names=["ticker","den"])
    days = axis.to_frame(index=False).assign(net=0.,eksp=0.)
    # First campaign 0.06, carried 0.08 before the edge and -0.07 after, final campaign 0.05.
    days.loc[:6,"net"]=[.01,.05,0.,.08,-.07,.05,0.]
    days.loc[:6,"eksp"]=[.5,1.,0.,.5,1.,.5,1.]
    def trade(i,j,r):
        return dict(ticker=paper,vhod=dates[i]+pd.Timedelta(minutes=1100),
                    vyhod=dates[j]+pd.Timedelta(minutes=610),rezultat=r)
    trades = pd.DataFrame([trade(0,1,.06),trade(3,4,.01),trade(5,6,.05)])
    best = trades.iloc[:1].copy().assign(deduction_day=dates[1])
    return dict(dni=days,positions=days[["ticker","den"]].rename(columns={"den":"vremya"}),
                trades=trades,best5_selected=best,source_calendar=pd.DataFrame(dict(date=dates)),
                rate=pd.DataFrame(dict(date=dates,rate=.07)))


def pair(tables):
    a= reconcile(tables,"author")
    b= reconcile(tables,"independent")
    for x,y in zip(a,b):
        pd.testing.assert_frame_equal(x,y,check_exact=True,check_dtype=False)
    return a


def test_part_rank_and_carry():
    days,rank = pair(toy())
    chosen = rank.loc[rank.removed]
    assert list(chosen.part)==["R","R1","R2"]
    assert chosen.vhod.dt.year.tolist()==[2015,2018,2020]
    assert chosen.day.dt.year.tolist()==[2016,2018,2021]
    assert chosen.value.tolist()==[.06,.08,.05]
    assert chosen.carry.tolist()==[0.,-.07,0.]
    assert days.K.iloc[:7].tolist()==[.01,.05,0.,0.,-.07,.05,-.05]
    assert days.X.iloc[4]==-.07-1.*.07


def test_no_future_pricing_in_first_part():
    source=toy()
    old=pair(source)
    source["dni"].loc[4,"net"] = -.10
    source["trades"].loc[1,"rezultat"] = -.02
    new=pair(source)
    for before,after in zip(old,new):
        if "part" in before:
            before,after=[v.loc[v.part=="R1"].drop(columns="carry") for v in (before,after)]
        else:
            before,after=[v.loc[v.den.dt.year<=2018] for v in (before,after)]
        pd.testing.assert_frame_equal(before,after,check_exact=True)


@pytest.mark.parametrize("role",["author","independent"])
@pytest.mark.parametrize("kind",["wrong_global","early_exit","missing_rate","lost_day","wrong_money"])
def test_damage(role,kind):
    data=toy()
    if kind=="wrong_global":
        data["best5_selected"].loc[0,"rezultat"]=.08
    if kind=="early_exit":
        data["trades"].loc[1,"vyhod"]=pd.Timestamp("2018-12-27")
    if kind=="missing_rate":
        data["rate"]=data["rate"].iloc[1:]
    if kind=="lost_day":
        data["dni"]=data["dni"].drop([3])
    if kind=="wrong_money":
        data["dni"].loc[4,"net"]=.03
    with pytest.raises(ValueError):
        reconcile(data,role)


def test_empty():
    data=toy()
    for k in ("trades","best5_selected"):
        data[k] = data[k].iloc[:0]
    data["dni"].loc[:,["net","eksp"]]=0.
    p,r = pair(data)
    assert r.empty and len(p)==119 and not p.K.any() and not p.X.any()
