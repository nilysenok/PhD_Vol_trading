"""Тестировщик dre_fwd_eval: известные ответы (QLIKE, разности, сводка), закрытость цели, окно RV; мутанты — копии модуля (helpers)."""
import math
import re

import pandas as pd
import pytest
import s18_dre_fwd_eval_helpers as H

E, V = H.E, H.V
LN2 = math.log(2)
EV = "2026-12-01"


def known_pair(M, **kw):
    f = dict(DRe=1.0, DRr=0.5, W9=2.0, K1=1.0, K2=0.5, K3=2.0)
    f.update(kw)
    return M.pair_row(H.frow("2026-12-01", "2026-12-02", **f), H.ts("2026-12-02"), 1.0, "x")


def prop_ql(M, mp):
    assert M.ql(1.0, 1.0) == 0.0
    assert abs(M.ql(2.0, 1.0) - (1 - LN2)) < 1e-15 and abs(M.ql(1.0, 2.0) - (LN2 - 0.5)) < 1e-15
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(SystemExit):
            M.ql(bad, 1.0)
    r = known_pair(M)
    lw, lr = LN2 - 0.5, 1 - LN2
    exp = {"d1": lw, "d2": lr, "dk2": lw - 0.03 * lr, "dk3": lw - 0.03 * lw, "dbar": lw - 0.03 * 0.25}
    for k, v in exp.items():
        assert abs(r[k] - v) < 1e-14, (k, r[k], v)
    assert abs(r["l_DRr"] - lr) < 1e-15 and r["l_DRe"] == 0.0 and r["t_plus_changed"] is False


def prop_status(M, mp):
    zero = dict(DRr=1.0, W9=1.0, K2=1.0, K3=1.0)
    rows = [{**known_pair(M), "status": V.ST_R}, {**known_pair(M, **zero), "status": V.ST_R}, {**known_pair(M, W9=0.5), "status": V.ST_P}]
    txt = "\n".join(M.show_summary(rows))
    p, r = txt.split("### " + V.ST_R)[0], txt.split("### " + V.ST_R)[1]
    assert "закрытых пар: 1" in p and "закрытых пар: 2" in r, txt
    s = M.summarize(rows[:2])
    lw, lr = LN2 - 0.5, 1 - LN2
    assert s["n"] == 2 and abs(s["q"]["W9"] - lw / 2) < 1e-14 and abs(s["sum"]["d1"] - lw) < 1e-14 and abs(s["mean"]["d2"] - lr / 2) < 1e-14
    assert abs(s["delta_w9"] + 100) < 1e-9 and abs(s["delta_drr"] + 100) < 1e-9
    assert abs(s["A_K2"] - 100 * (lw / 2) / (lr / 2)) < 1e-9 and abs(s["A_K3"] - 100 * (lw / 2) / (lw / 2 + 0)) < 1e-9
    assert M.summarize([]) is None and "нет закрытых пар" in "\n".join(M.show_summary([]))
    assert math.isnan(M.summarize([{**known_pair(M, **dict(DRe=1.0, DRr=1.0, W9=1.0, K2=1.0, K3=1.0)), "status": V.ST_R}])["A_K2"])


def prop_no_p(M, mp):
    rows = [{**known_pair(M), "status": V.ST_R}, {**known_pair(M, W9=0.5), "status": V.ST_P}]
    txt = M.body_a(rows, []) + "\n".join(M.show_pairs(rows) + M.show_summary(rows))
    assert not re.search(r"p-?знач|p_holm|p =|интервал|доверит|решени|значим|подтвержд", txt, re.I), txt


class FakeSrc:
    def __init__(self, miss=None, last="18:40", day=EV):
        self.miss, self.last, self.day = miss, last, H.ts(day)

    def manifest(self):
        return {(i, self.day, "main"): "x" for i in E.INSTRUMENTS if i != self.miss}

    def begins(self, inst, cut):
        h, m = map(int, self.last.split(":"))
        return pd.DataFrame({"begin": [self.day + pd.Timedelta(hours=10), self.day + pd.Timedelta(hours=h, minutes=m)]})


def prop_closed(M, mp):
    assert M.closed(FakeSrc(), H.ts(EV))[0] is True
    ok, why = M.closed(FakeSrc(miss="MTSS"), H.ts(EV))
    assert not ok and "MTSS" in why
    ok, why = M.closed(FakeSrc(last="18:30"), H.ts(EV))
    assert not ok and "18:40" in why
    ok, why = M.closed(FakeSrc(last="19:00"), H.ts(EV))
    assert not ok, "бар 19:00 вместо 18:40"


class BarsSrc:
    def __init__(self, bars):
        self.b = bars

    def bars(self, inst, cut):
        assert inst == "SBER"
        return self.b


def make_bars(t):
    t = H.ts(t)
    times = [t - pd.Timedelta(days=1) + pd.Timedelta(hours=18, minutes=40), t + pd.Timedelta(hours=9, minutes=50)]
    times += [t + pd.Timedelta(minutes=600 + 10 * i) for i in range(53)] + [t + pd.Timedelta(minutes=1130 + 10 * i) for i in range(30)]
    c = [250 * math.exp(0.003 * math.sin(0.7 * i)) for i in range(len(times))]
    c[-30:] = [x * (1.04 + 0.01 * (i % 3)) for i, x in enumerate(c[-30:])]
    return pd.DataFrame({"begin": times, "open": [x * 0.999 for x in c], "close": c})


def oracle_rv(df, t):
    mn = df["begin"].dt.hour * 60 + df["begin"].dt.minute
    b = df[(df["begin"].dt.normalize() == H.ts(t)) & (mn >= 600) & (mn <= 1120)].sort_values("begin")
    c, o = b["close"].tolist(), b["open"].tolist()
    r = [math.log(c[0] / o[0])] + [math.log(c[i] / c[i - 1]) for i in range(1, len(c))]
    return sum(x * x for x in r) * 1e4, len(c)


def prop_window(M, mp):
    t, d = H.ts("2026-12-02"), H.ts(EV)
    mp.setattr(M.CAL, "cal_at", lambda cut, src: pd.DataFrame({"date": [d, t]}))
    df = make_bars(t)
    want, n = oracle_rv(df, t)
    assert n == 53  # 10:00…18:40 включительно
    got = M.rv_indep(BarsSrc(df), d, t)
    assert abs(got - want) / want < 1e-12, (got, want)
    mp.setattr(M.CAL, "cal_at", lambda cut, src: pd.DataFrame({"date": [H.ts("2026-11-30"), t]}))
    with pytest.raises(SystemExit):
        M.rv_indep(BarsSrc(df), d, t)


MUT = [
    ("ql_inv", [("r = rv / f", "r = f / rv")], prop_ql),
    ("d1_sign", [('d1 = l["W9"] - l["DRe"]', 'd1 = l["DRe"] - l["W9"]')], prop_ql),
    ("d2_sign", [('"d2": l["DRr"] - l["DRe"]', '"d2": l["DRe"] - l["DRr"]')], prop_ql),
    ("k_03", [('0.03 * l["K2"]', '0.3 * l["K2"]')], prop_ql),
    ("dbar_sum", [('0.03 * (l["K2"] + l["K3"]) / 2', '0.03 * (l["K2"] + l["K3"])')], prop_ql),
    ("status_mix", [('s = summarize([r for r in pairs if r["status"] == st])', 's = summarize([r for r in pairs if r["status"] in (V.ST_P, V.ST_R)])')], prop_status),
    ("a_k3_base", [('"A_K3": pct(q["W9"] - q["DRe"], q["K3"])', '"A_K3": pct(q["W9"] - q["DRe"], q["K2"])')], prop_status),
    ("p_line", [('A_K3: %s п. п."', 'A_K3: %s п. п.; p-значение 0.01"')], prop_no_p),
    ("nobar", [('if not (b["begin"] == t + pd.Timedelta(hours=18, minutes=40)).any():', "if False:")], prop_closed),
    ("bar_1830", [("hours=18, minutes=40", "hours=18, minutes=30")], prop_closed),
    ("nomanifest", [("if miss:", "if False:")], prop_closed),
    ("win_1850", [("mn <= 18 * 60 + 40", "mn <= 18 * 60 + 50")], prop_window),
    ("win_evening", [("b = b[(mn >= 600) & (mn <= 18 * 60 + 40)]", "b = b[(mn >= 600)]")], prop_window),
    ("win_premarket", [("(mn >= 600)", "(mn >= 590)")], prop_window),
]


@pytest.mark.parametrize("prop", sorted({m[2] for m in MUT}, key=lambda f: f.__name__), ids=lambda f: f.__name__)
def test_honest_module_passes(prop, monkeypatch):
    prop(E, monkeypatch)


@pytest.mark.parametrize("name,repls,prop", MUT, ids=[m[0] for m in MUT])
def test_mutant_is_caught(name, repls, prop, monkeypatch):
    assert H.caught(prop, H.mutant(name, *repls), monkeypatch), name


def test_csv_roundtrip_bitwise_and_floats():
    rows = [{**known_pair(E, W9=1.3), "status": V.ST_R}, {**known_pair(E, W9=0.7, DRe=1.1), "status": V.ST_P}]
    hdr, back, body = E.parse_csv("# v: x\n" + E.csv_body(rows))
    assert hdr == {"v": "x"} and body == E.csv_body(rows)
    for a, b in zip(rows, back):
        assert all(a[c] == b[c] for c in E.NUM) and a["t_plus_changed"] is b["t_plus_changed"]
