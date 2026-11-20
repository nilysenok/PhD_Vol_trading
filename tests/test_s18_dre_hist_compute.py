"""Тестировщик HT, G4: `compute` на синтетике из 2198 дат (E.load / E.avail / T.losses / AD.section подменены, ничего не читается с диска) и сверка с W15 (`dre_hist_tie`) на файлах в tmp.
Мутанты: активные даты по другому ряду, снятая проверка дат/рядов, сверка не расходится при подмене 1e-6, sha входов не сверяются."""
import numpy as np
import pandas as pd
import pytest

import s18_dre_helpers as X

H, HM = X.HT, X.HM


def cal() -> pd.DatetimeIndex:
    b = pd.bdate_range("2018-01-04", "2026-11-10")
    drop = np.random.default_rng(0).permutation([i for i in range(1, len(b) - 1) if b[i] != X.DAY])[: len(b) - 2198]
    keep = np.ones(len(b), bool)
    keep[drop] = False
    return b[keep]


@pytest.fixture(scope="module")
def world():
    tp = cal()
    assert len(tp) == 2198 and X.DAY in tp
    r, n = np.random.default_rng(11), 2198
    base = r.gamma(3.0, 0.07, n) + 0.05
    ls = {H.W9: base, H.DRE: base * (1 + 0.02 * r.standard_normal(n)), H.DRR: base * (1 + 0.02 * r.standard_normal(n)), "K1": base * 1.3, "K2": base * 1.04, "K3": base * 1.05}
    ls = {k: np.abs(v) + 1e-3 for k, v in ls.items()}
    F = {H.W9: np.ones(n), H.DRE: np.ones(n), H.DRR: np.ones(n)}
    F[H.DRE][::3] = 2.0                  # DRe ≠ W9 на каждой третьей дате (733 даты)
    F[H.DRR][::5] = 3.0                  # DRr ≠ W9 на каждой пятой (440): число активных различимо
    return ls, tp, F


@pytest.fixture
def run(world, tmp_path, monkeypatch):
    ls, tp, F = world
    ps, calls = X.fake_ps(tmp_path), {}
    inp = dict(rv=np.ones(2198), F=F, tp=tp, N=1091, inputs={"a.parquet": "s1"})
    monkeypatch.setattr(HM.E, "avail", lambda *a: True)
    monkeypatch.setattr(HM.E, "load", lambda x, p: dict(inp))
    monkeypatch.setattr(HM.T, "losses", lambda rv, f: dict(ls))
    monkeypatch.setattr(HM.TI, "tie", lambda ps_, t1, t2, i: calls.setdefault("tie", (len(t1), len(t2), i)) and ["сверка-заглушка"])
    monkeypatch.setattr(HM.AD, "section", lambda root: calls.setdefault("adm", str(root)) and ["допуск-заглушка"])
    return ps, calls, inp


def test_active_dates_from_dre_vs_w9_not_other_series(world, run):
    ls, tp, F = world
    res = HM.compute(run[0])
    a = res["t2"][(res["t2"]["item"] == "all")]
    assert list(a["active_n"]) == [int((F[H.DRE] != F[H.W9]).sum())] * 2 == [733, 733]
    assert (F[H.DRR] != F[H.W9]).sum() == 440 and list(a["n"]) == [2198, 2198] and list(a["key"]) == ["2198", "2198"]
    assert list(res["t1"]["base"]) == list(H.BASES) and res["N"] == 1091 and res["adm"] == ["допуск-заглушка"] and res["ties"] == ["сверка-заглушка"]
    assert run[1]["tie"] == (5, len(res["t2"]), {"a.parquet": "s1"}) and run[1]["adm"] == str(run[0].root)


def test_t2_day_and_nodrop_counts_on_full_calendar(world, run):
    res = HM.compute(run[0])
    d = res["t2"]
    assert list(d[d["item"] == "no_day"]["n"]) == [2197, 2197] and list(d[d["item"] == "no_top22"]["n"]) == [2176, 2176] and list(d[d["item"] == "no_day"]["key"]) == ["2197"] * 2


@pytest.mark.parametrize("what", ["short", "mid", "extra", "first", "last", "no_k3", "no_dre"])
def test_wrong_dates_or_series_are_refused(world, run, monkeypatch, what):
    ls, tp, F = world
    ps, _, inp = run
    t2, l2 = tp, dict(ls)
    if what == "short":
        t2, l2 = tp[1:], {k: v[1:] for k, v in ls.items()}
    if what == "mid":                       # выброшена одна средняя дата: края те же, длина 2197
        k = np.ones(len(tp), bool)
        k[1000] = False
        t2, l2 = tp[k], {a: v[k] for a, v in ls.items()}
    if what == "extra":                     # добавлена лишняя дата внутри: 2199
        t2 = tp.insert(1000, tp[1000] + pd.Timedelta(hours=12))
        l2 = {a: np.insert(v, 1000, v[1000]) for a, v in ls.items()}
    if what == "first":
        t2 = pd.DatetimeIndex([tp[0] - pd.Timedelta(days=1)]).append(tp[1:])
    if what == "last":
        t2 = tp[:-1].append(pd.DatetimeIndex([tp[-1] + pd.Timedelta(days=1)]))
    if what == "no_k3":
        l2.pop("K3")
    if what == "no_dre":
        l2.pop(H.DRE)
    monkeypatch.setattr(HM.E, "load", lambda x, p: dict(inp, tp=t2))
    monkeypatch.setattr(HM.T, "losses", lambda rv, f: dict(l2))
    with pytest.raises(SystemExit):
        HM.compute(ps)


def test_missing_eval_key_is_refused(run, monkeypatch):
    monkeypatch.setattr(HM.E, "avail", lambda *a: False)
    with pytest.raises(SystemExit):
        HM.compute(run[0])


def test_tie_failure_propagates_from_compute(run, monkeypatch):
    def boom(*a):
        raise SystemExit("расхождение")
    monkeypatch.setattr(HM.TI, "tie", boom)
    with pytest.raises(SystemExit):
        HM.compute(run[0])


# --- сверка с W15 (tie) на файлах в tmp ---
@pytest.fixture
def tie_env(tmp_path):
    ls, tp, _ = X.syn(8)
    act = np.ones(len(tp), bool)
    t1, t2 = H.t1(ls, tp, 1091), H.t2(ls, tp, act)
    ps = X.fake_ps(tmp_path)
    ps.team_rep("DR").mkdir(parents=True)
    r = {"series": H.DRE, "qlike": t1["qlike_dre"].iloc[0]}
    for o in t1.itertuples():
        c = X.TI.COL[o.base]
        r.update({"d_%s_pct" % c: o.delta_pct, "lo90_%s" % c: o.lo90_pct, "hi90_%s" % c: o.hi90_pct})
    pd.DataFrame([r]).to_csv(ps.team_rep("DR") / "EVAL_TABLE.csv", index=False)
    y = t2[(t2["base"] == H.W9) & t2["item"].isin(("period", "half"))]
    pd.DataFrame(dict(series=H.DRE, base="-", period=y["key"], n=y["n"], q_series=y["qlike_dre"])).to_csv(ps.team_rep("DR") / "EVAL_YEARS.csv", index=False)
    ins = {"data/W15-DRe.parquet": "aaa", "x/REG.json": "bbb", "data/rck.txt": "ignored"}
    (ps.rep / "W15_MAIN.csv").write_text("# w\n# входы sha256: " + "; ".join("%s=%s" % kv for kv in ins.items()) + "\nhypothesis,qlike_b\nctl|W15-DR1|W15-DRe,%r\n" % float(t1["qlike_dre"].iloc[0]), encoding="utf-8")
    return ps, t1, t2, ins


def test_tie_honest_returns_three_lines(tie_env):
    ps, t1, t2, ins = tie_env
    assert len(X.TI.tie(ps, t1, t2, ins)) == 3


@pytest.mark.parametrize("col", ["delta_pct", "lo90_pct", "hi90_pct", "qlike_dre"])
def test_tie_refuses_1e6_shift_in_t1(tie_env, col):
    ps, t1, t2, ins = tie_env
    t1.loc[t1["base"] == "K2", col] += 1e-6
    with pytest.raises(SystemExit):
        X.TI.tie(ps, t1, t2, ins)


def test_tie_refuses_period_set_mismatch_in_years(tie_env):
    ps, t1, t2, ins = tie_env
    f = ps.team_rep("DR") / "EVAL_YEARS.csv"
    ev = pd.read_csv(f)
    ev.iloc[1:].to_csv(f, index=False)                 # в W15 нет одного периода DRe
    with pytest.raises(SystemExit):
        X.TI.tie(ps, t1, t2, ins)
    ev.assign(period=ev["period"].where(ev.index != 0, "2017")).to_csv(f, index=False)   # период другого имени
    with pytest.raises(SystemExit):
        X.TI.tie(ps, t1, t2, ins)
    pd.concat([ev, ev.iloc[:1].assign(period="2099")]).to_csv(f, index=False)           # лишний период
    with pytest.raises(SystemExit):
        X.TI.tie(ps, t1, t2, ins)


def test_tie_refuses_shift_in_years_and_sha(tie_env):
    ps, t1, t2, ins = tie_env
    t2b = t2.copy()
    t2b.loc[(t2b["base"] == H.W9) & (t2b["key"] == "2019"), "qlike_dre"] += 1e-6
    with pytest.raises(SystemExit):
        X.TI.tie(ps, t1, t2b, ins)
    with pytest.raises(SystemExit):
        X.TI.tie(ps, t1, t2, dict(ins, **{"data/W15-DRe.parquet": "zzz"}))
    with pytest.raises(SystemExit):
        X.TI.tie(ps, t1, t2, dict(ins, **{"new/other.parquet": "ccc"}))
