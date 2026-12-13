"""UE, Т-В, `due_eval_t.answers` и `coef` (STAT_PLAN разд. 5, 7): три ответа выводятся механически из таблиц — ветки 1а–1е, 2а–2г, 3 на заданных таблицах, подмена числа меняет ответ,
дубль строки отказ (№ 208), фраза о просмотре; `UE_COEF`: β̂ в z и в x (β̂/s_T), пул пересчитан независимо = n_train. Мутанты."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_due_eval_helpers import mutant, synth  # noqa: E402
from models_v2.s18 import due_eval_t as T  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
CAUGHT = (AssertionError, SystemExit, KeyError, ValueError)
PH = T.PHRASE
BASE = dict(d1=-2.0, p1=0.01, pn=0.02, ps=0.03, h1=0.04, d2=-1.0, p2=0.01, h2=0.04, nexc=5, d3=-0.5, p3=0.01, h3=0.03, sk=-0.001234567, spp=0.5, bpos=3)


def tabs(**kw):
    c = dict(BASE, **kw)
    main = pd.DataFrame([dict(rid="R1", delta_pct=c["d1"], p_dm=c["p1"], p_N=c["pn"], p_spa_c=c["ps"], p_holm10=c["h1"], n_holm=1101), dict(rid="R2", delta_pct=c["d2"], p_dm=c["p2"], p_N=0.5, p_spa_c=np.nan, p_holm10=c["h2"], n_holm=1101),
                         dict(rid="R3", delta_pct=c["d3"], p_dm=c["p3"], p_N=0.5, p_spa_c=np.nan, p_holm10=c["h3"], n_holm=1101)])
    bound = pd.DataFrame([dict(series="UE-x", A_min=3.2004, to3_pp=-0.2004, A_K2=3.4, A_K3=3.2004, Aue_K2=1.2346, Aue_K2_lo90=0.5, Aue_K2_hi90=2.0, Aue_K3=-0.3004, Aue_K3_lo90=-0.9, Aue_K3_hi90=0.2)])
    act = pd.DataFrame([dict(item="exceed", series="UE-x", key="n", value=c["nexc"], pp=np.nan), dict(item="exceed", series="UE-x", key="sum_vs_UEk", value=c["sk"], pp=c["spp"])])
    coef = pd.DataFrame(dict(beta_z=[0.1] * c["bpos"] + [0.0] * (4 - c["bpos"])))
    return main, bound, act, coef


def ans(mod=T, **kw):
    a = mod.answers(*tabs(**kw))
    return {int(r.q): r for r in a.itertuples()}


@pytest.mark.parametrize("kw,br,head", [
    (dict(bpos=0), "1а", "нет: оценка β по закрытым парам ни в одном месяце не положительна, выпуск совпадает с RG"),
    (dict(bpos=0, d1=-5.0), "1а", "нет: оценка β по закрытым парам ни в одном месяце не положительна, выпуск совпадает с RG"),
    (dict(d1=0.0), "1б", "нет: UE-x не лучше RG-e"), (dict(d1=0.3), "1б", "нет: UE-x не лучше RG-e"),
    (dict(d2=0.0), "1в", "нет: UE-x лучше RG-e, но не лучше постоянного повышения UE-c — выигрыш даёт уровень, а не выбор дней"),
    (dict(d2=0.4, p2=0.001), "1в", "нет: UE-x лучше RG-e, но не лучше постоянного повышения UE-c — выигрыш даёт уровень, а не выбор дней"),
    (dict(p1=0.05), "1г", "численно да, номинально не значимо"), (dict(p2=0.2), "1г", "численно да, номинально не значимо"),
    (dict(pn=0.05), "1д", "номинально да, после поправок не значимо"), (dict(ps=0.6), "1д", "номинально да, после поправок не значимо"),
    (dict(h1=0.05), "1д", "номинально да, после поправок не значимо"), (dict(h2=0.07), "1д", "номинально да, после поправок не значимо"),
    ({}, "1е", "да, значимо и после поправок (N 1101, Холм 10)")])
def test_answer1_branches(kw, br, head):
    r = ans(**kw)[1]
    assert r.branch == br and r.text.startswith(head) and r.text.endswith("; " + PH)
    assert "R1: Δ %s %%" % T.fnum(kw.get("d1", BASE["d1"])) in r.text


@pytest.mark.parametrize("kw,br,head", [
    (dict(nexc=0), "2а", "выходов выше обоих не было (UE-x = UE-k)"), (dict(nexc=0, d3=0.5), "2а", "выходов выше обоих не было (UE-x = UE-k)"),
    (dict(d3=0.0), "2б", "нет: выходы выше обоих не окупились; их суммарный вклад −0,001235 QLIKE (0,5000 п.п. Q_RG)"),
    (dict(d3=0.2), "2б", "нет: выходы выше обоих не окупились; их суммарный вклад −0,001235 QLIKE (0,5000 п.п. Q_RG)"),
    (dict(p3=0.05), "2в", "численно да, номинально не значимо"), ({}, "2г", "да, номинально; p Холма-10 R3 0,0300")])
def test_answer2_branches(kw, br, head):
    r = ans(**kw)[2]
    assert r.branch == br and r.text.startswith(head) and r.text.endswith("; " + PH)
    assert ("дат выше обоих: %d" % kw.get("nexc", BASE["nexc"])) in r.text


def test_answer3_text_negative_and_positive_additions():
    r = ans()[3]
    assert r.text == ("добавляет 1,235 п.п. к K2 [0,500; 2,000] и уменьшает на 0,300 п.п. (K3) [−0,900; 0,200]; итог A_min 3,200 п.п.; до +3 п.п. осталось −0,200 п.п.; " + PH)
    assert r.branch == "3"


def test_changing_a_table_number_changes_the_answer_mechanically():
    base = ans()
    assert ans(d1=-2.0)[1].text == base[1].text                                                      # те же числа — тот же ответ
    assert base[1].text != ans(d1=-2.5)[1].text and base[2].numbers != ans(sk=-0.002)[2].numbers and ans(d3=0.2)[2].text != ans(d3=0.2, sk=-0.002)[2].text
    assert ans(p3=0.049)[2].text != base[2].text and ans(p3=0.05)[2].branch == "2в"
    a, b = tabs(), tabs()
    b[1].loc[0, "Aue_K3"] = 0.4                                                                      # знак добавки K3 → «добавляет» вместо «уменьшает»
    ta, tb = T.answers(*a).loc[2, "text"], T.answers(*b).loc[2, "text"]
    assert ta != tb and "уменьшает на 0,300" in ta and "добавляет 0,400 п.п. к K3" in tb


def test_duplicate_or_missing_row_refused():
    m, b, a, c = tabs()
    with pytest.raises(SystemExit):
        T.answers(pd.concat([m, m.iloc[[0]]], ignore_index=True), b, a, c)
    with pytest.raises(SystemExit):
        T.answers(m.iloc[1:], b, a, c)
    with pytest.raises(SystemExit):
        T.answers(m, b, pd.concat([a, a.iloc[[1]]], ignore_index=True), c)


MUT = [
    ("ответ 1 без проверки R2", [("    elif not d2 < 0:\n        br, tx = \"1в\"", "    elif False:\n        br, tx = \"1в\"")], dict(d2=0.0)),
    ("ответ 1 без проверки p_R2", [("elif not (p1 < a and p2 < a):", "elif not (p1 < a):")], dict(p2=0.2)),
    ("ответ 1: без p Холма-10", [("elif not (pn < a and ps < a and h1 < a and h2 < a):", "elif not (pn < a and ps < a):")], dict(h1=0.05)),
    ("ответ 1: без p SPA", [("elif not (pn < a and ps < a and h1 < a and h2 < a):", "elif not (pn < a and h1 < a and h2 < a):")], dict(ps=0.6)),
    ("ответ 1: β̂ = 0 не проверяется", [("    if bpos == 0:", "    if False:")], dict(bpos=0)),
    ("ответ 1: Δ_R1 ≥ 0 как «<»", [("    elif not d1 < 0:", "    elif d1 > 0:")], dict(d1=0.0)),
    ("ответ 2 без проверки «выходов не было»", [("    if n_exc == 0:", "    if False:")], dict(nexc=0)),
    ("ответ 2: Δ_R3 ≥ 0 как «<»", [("    elif not d3 < 0:", "    elif d3 > 0:")], dict(d3=0.0)),
    ("ответ 2: без p_R3", [("    elif not p3 < a:", "    elif False:")], dict(p3=0.2)),
    ("ответ 3: отрицательная добавка как «добавляет»", [("if v >= 0 else", "if True else")], {}),
    ("ответ 3: «осталось» по A_K2 вместо A_min", [("fnum(nm[\"to3_pp\"]))", "fnum(3.0 - nm[\"A_K2\"]))")], {}),
    ("ответ 3: A вместо A^ue", [("(float(bx[k % b]) for k in (\"Aue_%s\", \"Aue_%s_lo90\", \"Aue_%s_hi90\"))", "(float(bx[k % b]) for k in (\"A_%s\", \"Aue_%s_lo90\", \"Aue_%s_hi90\"))")], {}),
    ("фраза о просмотре снята", [("    df[\"text\"] = df[\"text\"] + \"; \" + PHRASE\n", "")], {}),
]


@pytest.mark.parametrize("name,pairs,kw", MUT, ids=[m[0] for m in MUT])
def test_answer_mutants_caught(name, pairs, kw):
    mt = mutant("due_eval_t", pairs, tag=name)
    honest, bad = T.answers(*tabs(**kw)), mt.answers(*tabs(**kw))
    assert not honest.equals(bad), name


# ---------- UE_COEF ----------

def parts():
    fr = synth()["fr"]
    return dict(fx=fr["UE-x"].reset_index(drop=True), fc=fr["UE-c"].reset_index(drop=True))


def check_coef(c, p):
    fx, fc = p["fx"], p["fc"]
    tp, x = pd.DatetimeIndex(fx["t_plus"]), fx["x"].to_numpy(float)
    a = fx[fx["active"].to_numpy(bool)]
    assert len(c) == a["refit"].nunique() == 20 and list(c["refit"]) == sorted(pd.Timestamp(v).date() for v in a["refit"].unique())
    for o in c.itertuples():
        D = pd.Timestamp(o.refit)
        Tt = x[(tp <= D) & np.isfinite(x)]
        g = a[pd.DatetimeIndex(a["refit"]) == D]
        assert o.n_train == len(Tt) == int(g["n_train"].iloc[0])
        assert o.m_T == pytest.approx(Tt.mean(), abs=1e-12) and o.s_T == pytest.approx(Tt.std(ddof=1), abs=1e-12) and o.cap_T == pytest.approx(Tt.mean() + 4 * Tt.std(ddof=1), abs=1e-12)
        assert o.beta_z == pytest.approx(g["coef"].iloc[0], abs=0) and o.beta_x == pytest.approx(o.beta_z / o.s_T, abs=1e-14)      # β̂ в x = β̂ / s_T
        assert o.c_hat == pytest.approx(fc.loc[g.index[0], "coef"], abs=0) and o.n_trig == int((g["F"] != g["RG"]).sum()) and o.n_rows == len(g)
        z = np.minimum(Tt, o.cap_T) / o.s_T
        assert o.low_would_bind == bool(o.m_T - 4 * o.s_T > 0 or z.min() > 0)


def test_coef_known_answer_and_beta_units():
    p = parts()
    c = T.coef(p)
    check_coef(c, p)
    assert (c["beta_z"] > 0).any() and not np.allclose(c["beta_z"], c["beta_x"])


def test_coef_pool_mismatch_refused():
    p = parts()
    p["fx"] = p["fx"].copy()
    p["fx"].loc[p["fx"]["active"], "n_train"] += 1
    with pytest.raises(SystemExit):
        T.coef(p)


@pytest.mark.parametrize("name,pairs", [("β̂ в x без деления на s_T", [("beta / s_T if np.isfinite(s_T)", "beta if np.isfinite(s_T)")]),
                                        ("пул t⁺ ≤ D + 1", [("(tp <= pd.Timestamp(D))", "(tp <= pd.Timestamp(D) + pd.Timedelta(days=1))")]),
                                        ("ddof 0", [("float(T.std(ddof=1))", "float(T.std(ddof=0))")]),
                                        ("ĉ из ряда UE-x", [("c_hat=float(fc.loc[row, \"coef\"].iloc[0])", "c_hat=float(g[\"coef\"].iloc[0])")]),
                                        ("пул без конечного x", [("& np.isfinite(x)]", "]")])])
def test_coef_mutants_caught(name, pairs):
    mt = mutant("due_eval_t", pairs, tag=name)
    p = parts()
    with pytest.raises(CAUGHT):
        check_coef(mt.coef(p), p)
