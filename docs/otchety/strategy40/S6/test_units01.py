"""Only synthetic slices with 25 prior dates and an immutable forward action."""
import sys
import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import units01 as u

sys.path.insert(0,str(u.verify_sources()))
from c103_units import adjust_bars, adjust_dividends, load_actions
import c110_source
import c110_independent_source
import c118_independent_source
import c118_sides


def generated():
    previous = pd.bdate_range(end="2014-12-18",periods=25)
    dates = previous.append(pd.bdate_range(start=u.AT,periods=3))
    rows = []
    for day in dates:
        for i in [600,610,620,630,640,650,660,1060,1070,1080,1090,1100]:
            price,vol = 100.,100
            if day == dates[-1] and i in (660,1060):
                price = 112.
            if day == dates[-1] and i == 660:
                vol = 300
            row = (day+pd.Timedelta(minutes=i), price,price+5.,price-5.,price,vol)
            rows.append(row)
    expected = pd.DataFrame(rows,columns=["vremya",*u.PRICE,"volume"])
    raw = expected.copy()
    mask = raw.vremya >= u.AT
    raw.loc[mask,u.PRICE] *= 100
    raw.loc[mask,"volume"] //= 100
    return expected,raw


def test_window_across_action():
    u.verify_action(load_actions())
    expected,bars = generated()
    before = bars.copy()
    changed = adjust_bars(bars, "IRAO")
    assert u.check_bars("IRAO",bars,changed) == dict(bars=336,unchanged=300,adjusted=36)
    assert changed.equals(expected) and bars.equals(before)
    assert u.check_bars("SBER",bars,adjust_bars(bars,"SBER"))["unchanged"] == 336
    a = c110_source.prepare(changed,"IRAO")
    b = c110_independent_source.prepare(changed,"IRAO")
    for context in (a,b):
        tail = context["standard"].tail(12)
        assert tail.Vbar20.eq(100.).all() and tail.A14.eq(10.).all()
        assert context["days"].iloc[-1].Q0 == 1200
        assert context["days"].iloc[-1].A20 == 10
    key = "C118:S6-1"
    one = c118_sides.evaluate({"IRAO":a},key,0,None)
    two = c118_independent_source.evening({"IRAO":b},
        c118_independent_source.crossings({"IRAO":b},"S6",0),key,0)
    for k in ("crossings","evening","events"):
        pd.testing.assert_frame_equal(one[k],two[k],check_exact=True)
    assert len(one["events"]) == 1
    assert one["events"].signal_time.iat[0] == pd.Timestamp("2015-01-22 17:50")
    assert one["events"].L_star.iat[0] == 110.
    assert one["crossings"].weight.iat[0] == 300.
    assert u.prefix_units("IRAO",bars.vremya.iloc[-4:-1]) == 100
    bad = c110_source.prepare(bars,"IRAO")
    assert bad["standard"].iloc[-1].Vbar20 != 100
    assert len(c118_sides.evaluate({"IRAO":bad},key,0,None)["events"]) == 0


@pytest.mark.parametrize("price", [0.7801,0.1,17.33,1.005])
def test_exact_rounding_and_yield(price):
    _,bars = generated()
    bars.loc[300:,"close"] = price
    bars["volume"] = bars.volume.astype(float)
    changed = adjust_bars(bars,"IRAO")
    u.check_bars("IRAO",bars,changed)
    assert changed.close.iloc[300] == float(Fraction(price)/100)
    cash = pd.DataFrame(dict(ticker=["IRAO","IRAO","SBER"],
        last_cum=pd.to_datetime(["2014-12-18","2015-01-20","2015-01-20"]), dps=[.101,.3,.3]))
    rates = adjust_dividends(cash)
    u.check_payouts(cash,rates)
    assert list(rates.dps) == [.101,.003,.3]
    u.check_yield(price,changed.close.iloc[300],cash.dps.iloc[1],rates.dps.iloc[1])
    with pytest.raises(ValueError):
        u.check_yield(price,changed.close.iloc[300],cash.dps.iloc[1],cash.dps.iloc[1])
    with pytest.raises(ValueError):
        u.check_payouts(cash,cash)
    sources = dict(original_raw=bars.assign(ticker="IRAO"), normalized_raw=changed.assign(ticker="IRAO"),
                   original_dividends=cash, normalized_dividends=rates, unit_actions=load_actions())
    with pytest.raises(ValueError,match="ticker identity"):
        u.verify_selected(sources)


@pytest.mark.parametrize("field",["price_divisor","volume_multiplier","old_shares_per_new_share",
                                  "dividend_divisor","effective_timestamp_moscow"])
def test_wrong_fact(field):
    actions = load_actions()
    actions[0][field] = 1
    with pytest.raises(ValueError):
        u.verify_action(actions)


@pytest.mark.parametrize("kind",["prefix","wrong_paper","precision","round","volume","overflow","clock"])
def test_malformed(kind):
    _,raw = generated()
    changed = adjust_bars(raw,"IRAO")
    symbol = "IRAO"
    if kind == "prefix":
        changed.loc[299,"low"] += 1.
    elif kind == "wrong_paper":
        symbol = "SBER"
    elif kind == "precision":
        raw.loc[300,"volume"] = 2**53-1
    elif kind == "round":
        changed.loc[310,"open"] = math.nextafter(100.,101.)
    elif kind == "overflow":
        raw.loc[300,"volume"] = np.iinfo("int64").max
    elif kind == "volume":
        changed.loc[301,"volume"] = 1
    else:
        changed.loc[301,"vremya"] += pd.Timedelta(seconds=1)
    with pytest.raises(ValueError):
        u.check_bars(symbol,raw,changed)


def test_one_window_never_crosses_action():
    with pytest.raises(ValueError):
        u.prefix_units("IRAO",pd.to_datetime(["2014-12-18","2015-01-20","2015-01-21"]))


def test_b_weighted_average_is_invariant_within_one_unit():
    from author01 import Bar, filters
    for volumes,expected in [([1,1,4],True),([1,1,1],False)]:
        prices = (99.,99.,102.)
        adjusted = [Bar(m,p,p,p,p,v*100) for m,p,v in zip((1070,1080,1090),prices,volumes)]
        unadjusted = [Bar(m,p*100,p*100,p*100,p*100,v) for m,p,v in zip((1070,1080,1090),prices,volumes)]
        a = filters(adjusted,100.,10.,101.)
        b = filters(unadjusted,10000.,1000.,10100.)
        assert a == b and ("B" in a.permits) == expected
        assert "UB" not in a.permits


def test_rule_point_and_before_are_directional():
    before = u.AT - pd.Timedelta(minutes=10)
    dates = [before,u.AT,u.AT+pd.Timedelta(minutes=10)]
    assert list(u.scale("IRAO",dates)) == [1,100,100]
    assert list(u.scale("SBER",dates)) == [1,1,1]
    cash = pd.DataFrame(dict(ticker=["IRAO"]*3,last_cum=dates,dps=[.28]*3))
    expected = adjust_dividends(cash)
    u.check_payouts(cash,expected)
    assert expected.dps.iat[0] == cash.dps.iat[0]
    assert expected.dps.iat[1] == float(Fraction(.28)/100)


@pytest.mark.parametrize("factor",[1,2,8,64,3,7,10,100])
def test_one_constant_for_full_history(factor):
    import json
    from author01 import Bar, filters
    import peer01
    _,raw = generated()
    raw["volume"] *= factor
    adjusted = adjust_bars(raw,"IRAO")
    u.check_bars("IRAO",raw,adjusted)
    one = c110_source.prepare(adjusted,"IRAO")
    two = c110_independent_source.prepare(adjusted,"IRAO")
    for data in one,two:
        assert data["standard"].Vbar20.iat[-1] == 100*factor
        assert data["days"].Q0.iat[-1] == 1200*factor
    key = "C118:S6-1"
    a = c118_sides.evaluate({"IRAO":one},key,0,None)
    b = c118_independent_source.evening({"IRAO":two},
        c118_independent_source.crossings({"IRAO":two},"S6",0),key,0)
    for k in ("crossings","evening","events"):
        pd.testing.assert_frame_equal(a[k],b[k],check_exact=True)
    assert a["events"].signal_time.tolist() == [pd.Timestamp("2015-01-22 17:50")]
    assert a["events"].L_star.tolist() == [110.]
    assert int(json.loads(a["evening"].stats.iat[-1])["A"]) == 300*factor
    day = peer01.DAY
    signal = peer01.Signal(peer01.stamp(day,1070),Fraction(300*factor),110.,110.,112.,10.)
    for weights,prices,yes in [((1,1,4),(109.,109.,112.),{"B"}),
                               ((9,1,1),(109.,112.,112.),{"UB"}),
                               ((1,1,1),(109.,109.,112.),set())]:
        inputs = list(zip((1070,1080,1090),prices,weights))
        bars = [Bar(m,p,p,p,p,w*factor) for m,p,w in inputs]
        check = [peer01.Bar(peer01.stamp(day,m),p,p,p,w*factor) for m,p,w in inputs]
        a_filters = filters(bars,110.,10.,112.)
        state, accepted = peer01.filters(signal,check,day)
        assert a_filters.state == state == "READY"
        assert a_filters.permits == accepted == yes|{"N"}


def test_only_change_in_units_can_alter_vote():
    _,raw = generated()
    # With all prices corrected, omit ONLY the post-event volume factor.
    bars = adjust_bars(raw,"IRAO")
    bars["volume"] = raw.volume
    ctx = c110_source.prepare(bars,"IRAO")
    peer = c110_independent_source.prepare(bars,"IRAO")
    for data in ctx,peer:
        assert data["standard"].Vbar20.iat[-1] == 90.1
        assert data["days"].Q0.iat[-1] == 1200
        assert data["standard"].A14.iat[-1] == 10
    key = "C118:S6-1"
    a = c118_sides.evaluate({"IRAO":ctx},key,0,None)
    b = c118_independent_source.evening({"IRAO":peer},
        c118_independent_source.crossings({"IRAO":peer},"S6",0),key,0)
    for k in ("crossings","evening","events"):
        pd.testing.assert_frame_equal(a[k],b[k],check_exact=True)
    assert a["events"].empty and len(a["crossings"]) == 1
    assert a["crossings"].level.iat[0] == 110. and a["crossings"].weight.iat[0] == 3.
    assert not a["crossings"].volume_ok.iat[0]


def panel():
    _,one = generated()
    original = pd.concat([one.assign(ticker=t) for t in sorted(u.UNIVERSE)],ignore_index=True)
    fixed = pd.concat([adjust_bars(part,t) for t,part in original.groupby("ticker")],ignore_index=True)
    cash = pd.DataFrame(dict(ticker=["AFLT","IRAO","IRAO","IRAO","OTHER","SBER"],
        last_cum=pd.to_datetime(["2014-12-18","2014-01-01","2014-12-31","2015-01-20","2015-01-20","2015-01-23"]),
        dps=[1.,.125,.25,.375,.5,.75]))
    return dict(original_raw=original,normalized_raw=fixed,original_dividends=cash,
                normalized_dividends=adjust_dividends(cash),unit_actions=load_actions())


def test_complete_panel_and_misses():
    result = u.verify_selected(panel())
    assert result["payouts"] == 6 and result["yields"] == 2 and result["missing_prices"] == 4
    assert len(result["symbols"]) == 17
    assert result["missing_indices"] == {
        "outside_universe":[4],"after_last":[5],"before_first":[1],"missing_own_day":[2]}
    assert set(result["reason_counts"].values()) == {1}


@pytest.mark.parametrize("kind",["empty_name","null","extra","misaligned","repeat","payout_repeat",
                                  "payout_shift","payout_missing","duplicate_keys","bad_dps"])
def test_keys(kind):
    data = panel()
    a,b = data["original_raw"],data["normalized_raw"]
    x,y = data["original_dividends"],data["normalized_dividends"]
    if kind in {"empty_name","null","extra"}:
        a.loc[0,"ticker"] = b.loc[0,"ticker"] = {"empty_name":"","null":None,"extra":"MORE"}[kind]
    if kind == "misaligned":
        a.index = a.index+1
    if kind == "repeat":
        a.index = b.index = [0]*len(a)
    if kind == "duplicate_keys":
        a.at[1,"vremya"] = b.at[1,"vremya"] = a.at[0,"vremya"]
    if kind == "payout_repeat":
        x.index = y.index = [1]*len(x)
    if kind == "payout_shift":
        y.index = y.index+1
    if kind == "payout_missing":
        x.at[2,"last_cum"] = pd.NaT
    if kind == "bad_dps":
        y.at[3,"dps"] = np.nan
    with pytest.raises(ValueError):
        u.verify_selected(data)


def test_numeric_weights_preserve_fractional_part():
    _,raw = generated()
    raw["volume"] = raw.volume.astype(float) + .0625
    corrected = adjust_bars(raw,"IRAO")
    assert corrected.volume.iat[-1] == 106.25
    assert u.check_bars("IRAO",raw,corrected)["adjusted"] == 36
    corrected.loc[300:,"volume"] = np.floor(corrected.volume.loc[300:])
    with pytest.raises(ValueError):
        u.check_bars("IRAO",raw,corrected)


@pytest.mark.parametrize("weight,accepted",[(math.nextafter(300.,0.),False),
                                            (300.,True),(math.nextafter(300.,math.inf),True)])
def test_threshold_adjacent_binary64(weight,accepted):
    frame,_ = generated()
    frame["volume"] = frame.volume.astype(float)
    frame.loc[frame.volume.eq(300.),"volume"] = weight
    ctx = c110_source.prepare(frame,"IRAO")
    peer = c110_independent_source.prepare(frame,"IRAO")
    key = "C118:S6-1"
    a = c118_sides.evaluate({"IRAO":ctx},key,0,None)
    b = c118_independent_source.evening({"IRAO":peer},
        c118_independent_source.crossings({"IRAO":peer},"S6",0),key,0)
    assert bool(a["crossings"].volume_ok.iat[0]) is accepted
    assert len(a["events"]) == int(accepted)
    for k in ("crossings","evening","events"):
        pd.testing.assert_frame_equal(a[k],b[k],check_exact=True)
