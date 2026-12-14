"""Hand-built saved-view projections only. No inputs, price archives or pipelines."""
import sys
from pathlib import Path
from types import SimpleNamespace
import math
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs/plany/diap/krugi"))
import analiz131_author as A
from analiz131_author_book import risk_path
from analiz131_author_flow import blocked, regimes


def frame(columns, rows=()):
    return pd.DataFrame.from_records(rows, columns=columns.split())


D = pd.to_datetime(["2014-12-30", "2015-01-05", "2018-12-31", "2019-01-03", "2021-12-30"])
I = A.TICKERS
AT = pd.Timedelta(hours=11)


def synthetic(active=False):
    m = dict(years={str(y): .1 for y in range(2015, 2022)}, sharpe_ew=1., mera=.2,
             prosadka_pct=-3., dolya_pribylnyh_dnej_pct=60., dohodnost_pct=4., without_best5=.9,
             primary_screen=dict(sharpe=False, years=True, measure=True, drawdown=True, without_best5=False))
    result = {"C131:CTRL-S6": {v: dict(tables={}, metadata={}, metrics=m.copy()) for v in A.VIEWS}}
    for p in A.P:
        rows, dni, legs, trades, hours, events, flags, decisions, orders, edges = ([] for _ in range(10))
        for n, i in enumerate(I):
            for j, d in enumerate(D):
                at = d + AT
                start = 3*j
                raw = active and j == 2 and n < 5
                can = raw and p != "REF118"
                g = p in ("BASE", "DAY") or (p == "T" and n < 4) or (p in ("LEFT","RIGHT","OLD") and n == 4)
                buy = can and g
                carry = active and j == 3 and n < 5 and g and p != "REF118"
                if p != "REF118" and j > 0:
                    hours.append((i, at, 255, "ready", True, can, can))
                if can:
                    src = f"synthetic-{i}"
                    events.append((i, src, at, start))
                    flags.append((i, src, "DAY", g, True, False, False, False, False))
                    decisions.append((i, src, at, buy, "selected" if buy else "filter"))
                    if buy:
                        cap = at + pd.Timedelta(hours=1)
                        leave = D[3] + AT - pd.Timedelta(minutes=10)
                        orders.append((i, src, "filled", start+1))
                        edges.append((i, src, "filled", "filled", "filled"))
                        legs.extend([(i,src,"entry",at,start+1,100.,0.,1.,.0005,cap),
                                     (i,src,"cap",leave,start+3,100.,1.,0.,.0005,cap)])
                        trades.append((n,i,at,leave,-.001))
                for k, dt in enumerate((-10,0,10)):
                    rows.append((i,d,start+k,at+pd.Timedelta(minutes=dt),100.,100.,float(buy and k >= 1)))
                dni.append((i,d,-.0005 if buy or carry else 0.,.0005 if buy or carry else 0.,
                            2/3 if buy else 1. if carry else 0.))
        ranked = [(*row, idx+1, idx == 0) for idx,row in enumerate(trades)]
        t = dict(
            positions=frame("ticker den bar vremya open close position",rows),
            rate=frame("date rate",[(d,.1) for d in D]),
            source_calendar=frame("date",[(d,) for d in D]),
            dni=frame("ticker den net komissiya eksp",dni),
            trades=frame("trade_id ticker vhod vyhod rezultat",trades),
            best5_ranking=frame("trade_id ticker vhod vyhod rezultat rank removed",ranked),
            best5_selected=frame("trade_id",[(v[0],) for v in ranked[:1]]),
            day_hours=frame("ticker at m_mask reason ready discount anchor",hours),
            events=frame("ticker source_id signal_time bar", events),
            flags=frame("ticker source_id route g free occupied sold spent active", flags),
            decisions=frame("ticker source_id decision_time selected reason", decisions),
            orders=frame("ticker source_id status open_bar", orders),
            edges=frame("ticker source_id own_status legacy_status exit_status",edges),
            ledger=frame("ticker source_id reason timestamp bar price old_x x fee cap",legs),
            evening=frame("ticker day reason admitted"))
        result[f"C131:{p}-S6"] = {"primary":dict(tables=t, metadata={}, metrics=m.copy())}
    return result


def test_empty():
    out = A.analyse(synthetic())
    assert out["schema"] == "C131.analysis.v1" and out["status"] == "INCONCLUSIVE"
    t = out["tables"]
    assert len(t) == 15
    assert len(t["daily"]) == 17*4*7
    assert len(t["hours"]) == 2*6*257
    assert len(t["gate"]) == 87
    assert len(t["cell"]) == 18*7*5
    assert t["cell"]["mean"].isna().all()
    assert t["risk"].peak.isna().all() and (t["risk"].sync == 0).all()
    assert t["flow"].wait_signal.dtype == "Int64"
    assert t["gate"].loc[t["gate"].test == "years","status"].item() == "PASS"
    assert t["gate"].loc[t["gate"].test == "spread","reason"].eq("under_support").all()


def test_positive_adjustments():
    t = A.analyse(synthetic(True))["tables"]
    assert len(t["flow"]) == 30
    assert t["hours"].query("mask == -1").anchor.sum() == 5
    assert len(t["member"]) == 25
    assert len(t["pair"]) == 20
    cell = t["cell"].query("hour == 0 and regime == 'ALL' and r == 'R1'")
    assert cell.query("p == 'BASE' and side == 'U'").n.item() == 4
    assert cell.query("p == 'BASE' and side == 'V'").n.item() == 1
    assert cell.query("p == 'DAY'").n.item() == 5
    joint = t["joint"].query("p == 'LEFT' and union_n > 0").iloc[0]
    assert joint.union_n == 5 and joint.sum_u == -.004 and joint.sum_v == -.001
    assert t["risk"].query("p == 'T'").sync.sum() == pytest.approx(-.004)
    assert t["risk"].query("p == 'OLD'").sync.sum() == 0.
    a = t["amount"].query("p == 'T' and route == 'ALL' and state == 'ALL'").set_index("r")
    assert a.loc["R1","k"] == -.003 and a.loc["R2","k"] == 0.
    assert a.loc["R2","x"] == pytest.approx(4*(-.0005-.1*3/365))
    assert a.loc["R1","x"] == pytest.approx(4*(-.0005-2/3*.1*(D[2]-D[1]).days/365))
    assert t["match"].query("p == 'BASE'").kind.tolist() == ["COMMON"]*4+["P_ONLY"]
    assert len(t["delta"]) == 18


@pytest.mark.parametrize("bad",["missing","anchor","fee","ledger","rank","duplicate","trade","screen"])
def test_damage(bad):
    s = synthetic(True)
    view = s["C131:T-S6"]["primary"]
    t = view["tables"]
    if bad == "missing":
        del s["C131:CTRL-S6"]
    if bad == "anchor":
        t["day_hours"].loc[0,"anchor"] = True
    if bad == "fee":
        t["dni"].loc[2,"komissiya"] = .01
    if bad == "ledger":
        t["ledger"].loc[0,"cap"] = D[-1]
    if bad == "rank":
        t["best5_ranking"].loc[0,"removed"] = False
    if bad == "duplicate":
        t["events"] = pd.concat([t["events"]]*2)
    if bad == "trade":
        t["trades"].loc[0,"rezultat"] = 1.
    if bad == "screen":
        view["metrics"]["primary_screen"]["sharpe"] = True
    with pytest.raises(ValueError):
        A.analyse(s)


def test_displacement():
    at = D[1]+pd.Timedelta(hours=17,minutes=50)
    flow = SimpleNamespace(at=at,occupied=True,sold=False)
    assert blocked(flow,SimpleNamespace(own="filled",exit=at),None) == "day_open"
    assert blocked(flow,SimpleNamespace(own="filled",exit=at-pd.Timedelta(minutes=1)),None) == "day_closed"
    assert blocked(flow,None,SimpleNamespace(cap=at)) == "held_due"
    assert blocked(flow,None,SimpleNamespace(cap=D[0])) == "held_late"
    assert blocked(flow,None,SimpleNamespace(cap=D[2])) == "held"
    for s in ("div","expired","pending"):
        assert blocked(flow,SimpleNamespace(own=s),None) == "day_"+s


def test_drawdown():
    assert risk_path(enumerate([-1.,0.,1.])) == ((None,None),0.)
    assert risk_path(enumerate([1.,0.,-1.,0.,1.,-1.])) == ((0,2),-1.)


def test_regime():
    dates = pd.date_range("2014-12-11",periods=22)
    df = frame("ticker den close",[(i,d,100.+k) for i in I[:9] for k,d in enumerate(dates)])
    assert regimes(df)[dates[-1]] == "1"
    assert regimes(df.iloc[1:])[dates[-1]] == "NA"


def test_rank_shift_common_path():
    s = synthetic(True)
    view = s["C131:BASE-S6"]["primary"]["tables"]
    # A better, non-common trade displaces a previously removed common trade.
    view["trades"].loc[4, "rezultat"] = .01
    view["best5_ranking"].loc[4, "rezultat"] = .01
    view["dni"].loc[22, "net"] = .0105
    view["best5_ranking"]["rank"] = [2,3,4,5,1]
    view["best5_ranking"]["removed"] = [False]*4+[True]
    view["best5_selected"].loc[0, "trade_id"] = 4
    t = A.analyse(s)["tables"]
    delta = t["delta"].query("p == 'BASE'").set_index("r")
    assert delta.loc["R1", "common"] == .001
    assert delta.loc["R1", "dk"] == .001
    assert delta.loc["R2", "common"] == 0.
    assert delta.loc["R1", "other_p"] == 0.


def test_censored_unknown_exit():
    s = synthetic(True)
    for p in ("BASE", "DAY", "T"):
        t = s[f"C131:{p}-S6"]["primary"]["tables"]
        t["ledger"] = t["ledger"].drop(1)
        t["positions"].loc[9:14, "position"] = 1.
        t["dni"].loc[3:4, ["net", "komissiya", "eksp"]] = [0.,0.,1.]
        t["trades"].loc[0, ["vyhod", "rezultat"]] = [pd.NaT,-.0005]
        t["best5_ranking"].loc[0, ["vyhod", "rezultat"]] = [pd.NaT,-.0005]
        t["edges"].loc[0, "exit_status"] = "pending"
    t = A.analyse(s)["tables"]
    censored = t["flow"].query("end == 'pending'")
    assert len(censored) == 3 and censored.held.isna().all()
    assert censored.delay.isna().all() and censored.wait_open.eq(0).all()
    amount = t["amount"].query("state == 'OPEN' and p == 'T' and route == 'DAY' and r == 'R'")
    assert amount.fee.item() == .0005
    assert amount.buys.item() == 1


def test_support_and_strict_thresholds():
    s = synthetic()
    t = A.analyse(s)["tables"]
    metrics = {p:s[f"C131:{p}-S6"]["primary"]["metrics"] for p in A.P}
    ctrl = s["C131:CTRL-S6"][A.VIEWS[-1]]["metrics"]
    c = t["cell"]
    target = (c.p == "OLD") & (c.r == "R1") & (c.hour == 0) & (c.regime == "ALL")
    c.loc[target, "mean"] = 0.
    for dates, ticks in ((19,5),(20,4),(20,5)):
        c.loc[target, ["dates","tickers"]] = [dates,ticks]
        for x in (2e-12, math.nextafter(2e-12, math.inf)):
            c.loc[target & (c.side == "U"), "mean"] = x
            _, gates = A.gates(t, metrics, ctrl)
            pair = gates[gates.id == "C131:PAIR:T-S6~OLD-S6:R1"].set_index("test")
            expected = "INCONCLUSIVE" if (dates,ticks) != (20,5) else "PASS" if x > 2e-12 else "FAIL"
            assert pair.loc["spread","status"] == pair.loc["mean","status"] == expected
            assert pair.loc["dates_V","status"] == ("PASS" if dates == 20 else "INCONCLUSIVE")


def test_sync_excludes_first_peak():
    s = synthetic(True)
    for p in ("BASE","T","DAY"):
        t = s[f"C131:{p}-S6"]["primary"]["tables"]
        t["dni"].loc[[2,3],"net"] = [.01,-.011]
    risk = A.analyse(s)["tables"]["risk"]
    # The first day is this issue's peak, even though peers lose simultaneously.
    z = risk[(risk.p == "T") & (risk.i == I[0])].iloc[0]
    assert z.peak == D[2] and z.bottom == D[3] and z.sync == -.011


def test_future_suffix_does_not_change_observed_prefix():
    a, b = synthetic(True), synthetic(True)
    for p in A.P:
        t = b[f"C131:{p}-S6"]["primary"]["tables"]
        t["positions"].loc[t["positions"].den == D[-1], "close"] = 120.
    left, right = (A.analyse(s)["tables"] for s in (a,b))
    for k in ("pair","member","cell","joint","night","flow"):
        pd.testing.assert_frame_equal(left[k],right[k])


def test_sync_includes_positive_contribution():
    s = synthetic(True)
    end = D[4]+AT-pd.Timedelta(minutes=10)
    for p in ("BASE", "DAY", "T"):
        t = s[f"C131:{p}-S6"]["primary"]["tables"]
        t["ledger"].loc[1,["timestamp","bar"]] = [end,12]
        t["positions"].loc[9:11,"position"] = 1.
        t["dni"].loc[2:4,"net"] = [-.0008,.0004,-.0006]
        t["dni"].loc[3:4,["eksp","komissiya"]] = [[1.,0.],[1.,.0005]]
        for k in ("trades","best5_ranking"):
            t[k].loc[0,"vyhod"] = end
    risk = A.analyse(s)["tables"]["risk"]
    z = risk[(risk.p == "T") & (risk.i == I[0])].iloc[0]
    assert z.peak == D[1] and z.bottom == D[4]
    assert z.positive == .0004 and z.negative == -.0008 and z.sync == -.0004
    assert z.dd == pytest.approx(-.001)
