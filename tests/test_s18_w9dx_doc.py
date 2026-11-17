"""W9-DX, тестировщик DX-T: срезы «форма» и «состояния, известные до выпуска» (`w9dx_doc`) против независимого оракула (PIT-группы своим циклом) и сверка текста REPORT.md с таблицами.
`chk_*` принимают модули (боевые или мутанты из `test_s18_w9dx_mut.py`) и роняют AssertionError / SystemExit. Синтетика из `test_s18_w9dx_syn`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import test_s18_w9dx_syn as SY
from models_v2.s18 import w9dx as W
from models_v2.s18 import w9dx_doc as DOC
from models_v2.s18 import w9dx_tab as TB

U, U1, NOTE = TB.U, TB.U1, TB.NOTE


def own_retro(x, k):
    x, g = np.asarray(x, float), np.zeros(len(x), int)
    f = np.isfinite(x)
    g[f] = [1 + sum(v > np.quantile(x[f], j / k) for j in range(1, k)) for v in x[f]]
    return g


def chk_state(doc, tb, L) -> None:
    m, mi, N = tb.month_table(L), L["mi"], SY.N
    sx, t = doc.state_x(L, m), doc.state_table(L, m)
    for (_, b), h in t.groupby(["state", "base"]):
        assert SY.close(h["contrib_pp"].sum(), SY.delta(L["ls"][U], L["ls"][b])) and h["n"].sum() == N, "Σ групп состояний = Δ"
    dm, hc = m["delta_M"].abs().to_numpy(), m["n_hclip"] / m["n_rows"].where(m["n_rows"] > 0)
    prev = np.r_[np.nan, hc.to_numpy(float)[:-1]]
    rv = L["rv"]
    own = [SY.own_pit(np.log(L["FA"]), 3, 60), SY.own_pit(dm, 3, 12)[mi], np.where(np.isnan(prev), 0, np.where(prev > 0, 2, 1))[mi],
           SY.own_pit([np.log(rv[t - 20:t].mean()) if t >= 20 else np.nan for t in range(N)], 3, 60)]
    for i in range(4):
        assert np.array_equal(sx[i], own[i]), "состояние %d ≠ независимому PIT-оракулу" % i
    c = int(np.argmax((mi > mi[900]) & (np.r_[0, np.diff(mi)] > 0)))
    mc = int(mi[c])
    L2 = dict(L, FA=L["FA"].copy(), rv=rv.copy())
    L2["FA"][c:], L2["rv"][c:] = L["FA"][c:] * 3 + 1, rv[c:] * 7
    s2 = doc.state_x(L2, m)
    assert np.array_equal(sx[0][:c], s2[0][:c]), "(а) зависит от будущего FA"
    assert np.array_equal(sx[3][: c + 1], s2[3][: c + 1]), "(г) использует RV, неизвестный на дату d (строка с t⁺ > d)"
    m2 = m.copy()
    m2.loc[mc + 1:, "delta_M"] = m2.loc[mc + 1:, "delta_M"] * 9 + 0.3
    assert np.array_equal(sx[1][mi <= mc], doc.state_x(L, m2)[1][mi <= mc]), "(б) зависит от |δ_M| будущих месяцев"
    m3 = m.copy()
    m3.loc[mc:, "n_hclip"] = m3.loc[mc:, "n_hclip"] + 5
    assert np.array_equal(sx[2][mi <= mc], doc.state_x(L, m3)[2][mi <= mc]), "(в) использует долю обрезки текущего или будущего месяца"


def chk_shape(doc, L) -> None:
    sh, act = doc.shape_table(L), L["act"]
    r = np.where(act, np.log(L["rv"] / L["F"][U]), np.nan)
    for nm, x, k in [("h", L["hc"], 10)] + [("z̃%d" % (j + 1), L["z"][:, j], 3) for j in range(3)]:
        for mode, g in (("PIT (≤ d)", SY.own_pit(x, k, 60)), ("ретроспективно, разведка", own_retro(x, k))):
            s = sh[(sh["variable"] == nm) & (sh["mode"] == mode)].set_index("group")
            assert list(s.index) == list(range(0 if mode.startswith("PIT") else 1, k + 1)), "набор групп %s %s" % (nm, mode)
            for i, row in s.iterrows():
                sel = (g == i) & act
                assert row["n"] == sel.sum(), "%s %s группа %d: n ≠ оракулу" % (nm, mode, i)
                if sel.any():
                    assert SY.close(row["mean_r"], r[sel].mean()) and SY.close(row["qlike_u1n"], L["ls"][U][sel].mean()), "%s %s группа %d ≠ оракулу" % (nm, mode, i)
                    assert SY.close(row["t_stat"], row["mean_r"] / row["se_nw"])
                else:
                    assert np.isnan(row["mean_r"])


def chk_report(rep: str, out: dict) -> None:
    t, ln = out["DX_TABLE"], rep.splitlines()
    for _, r in t.iterrows():
        line = [x for x in ln if x.startswith("| %s |" % r["base"])]
        assert len(line) == 1, "строка базы %s в отчёте" % r["base"]
        for c in ("qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "day_pp", "delta_wo_pct", "p_dm_wo", "win_share"):
            assert "| %.6g |" % r[c] in line[0], "число %s (%s) в отчёте ≠ DX_TABLE" % (c, r["base"])
    assert "Вклад дня 24.02.2022 в Δ против U1: %.6g п.п." % t[t["base"] == U1].iloc[0]["day_pp"] in rep, "вклад дня"
    y = out["DX_YEARS"]
    for _, r in y[y["kind"].isin(["period", "year_2026"]) & (y["base"] != "-")].iterrows():
        assert any(x.startswith("| %s |" % r["period"]) and "| %.6g |" % r["contrib_pp"] in x for x in ln), "вклад %s против %s" % (r["period"], r["base"])
    ca = out["DX_CLIP"].query("kind == 'all'").iloc[0]
    assert "Всего активных строк %d; обрезка h: %d (%.6g)" % (ca["n_rows"], ca["n_hclip"], ca["freq_h"]) in rep
    secs = rep.split("\n## ")
    assert len(secs) == 6 and all(NOTE in s for s in secs[2:]) and NOTE in secs[0], "пометка «%s» в каждом срезе и в шапке" % NOTE


@pytest.fixture(scope="module")
def syn():
    L = SY.make_L(2)
    out = W.build(L)
    return L, out, DOC.render(out, W.STATUS)


def test_state_known_answer_and_pit(syn):
    chk_state(DOC, TB, syn[0])


def test_shape_known_answer_pit_and_retro_columns(syn):
    chk_shape(DOC, syn[0])


def test_report_equals_tables(syn):
    chk_report(syn[2], syn[1])


def test_report_substituted_number_is_caught(syn):
    L, out, rep = syn
    r = out["DX_TABLE"].iloc[0]
    for c in ("delta_pct", "p_dm", "day_pp"):
        bad = rep.replace("| %.6g |" % r[c], "| %.6g |" % (r[c] * 1.01 + 0.001), 1) if c != "day_pp" else rep.replace("%.6g п.п." % r[c], "%.6g п.п." % (r[c] * 1.01), 1)
        assert bad != rep
        with pytest.raises(AssertionError):
            chk_report(bad, out)
    with pytest.raises(AssertionError):
        chk_report(rep.replace(NOTE, "вывод", 3), out)
