"""S-IV-EVAL, тестировщик: решение IV-DEC выводится из таблиц (`S_IV_SPEC.md` разд. 7.5): известные ответы по кодам 1…5, подмена условия ловится; пороги У1-S…У3-S (0,415 / 0,50 / 1,00, «≤»);
Σ вкладов лет = Δ (1e-12). Синтетика: ряды потерь заданы напрямую; боевые данные не читаются."""
import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import iv_eval_cfg as C
from models_v2.s18 import iv_eval_gd as GD

IV, Q0 = "S-IV", dict(zip(("S-IV", "S-RCK", "S-IVC", "S-IVP", "S-IVL", "S-IVF"), (0.200, 0.210, 0.205, 0.207, 0.201, 0.202)))


def make(q=None, sets=(True, True), ph=0.01, ps=0.01):
    qq = {**Q0, **(q or {})}
    tbl = pd.DataFrame(dict(series=list(qq), qlike=list(qq.values())))
    g = pd.DataFrame([dict(set=n, id="набор", value="5 из 5", passed=s) for (n, _), s in zip(GD.SETS, sets)])
    st = pd.DataFrame([dict(kind="main", hypothesis="%s|%s" % (IV, b), delta_pct=100.0 * (qq[IV] - qq[b]) / qq[b], p_holm_N=ph, p_spa_c=ps, n_holm=873, p_spa_block="a") for b in GD.HYP.values()])
    return tbl, g, st


def code(q=None, **kw):
    r = GD.dec_rows(*make(q, **kw), {}).set_index("id").loc["IV-DEC"]
    return r["value"], r["text"]


CASES = [  # (параметры, код, подстроки текста, подстроки, которых быть не должно)
    (dict(), "IV-DEC-1", ("H-IV1–H-IV3 подтверждены", "предложение владельцу"), ()),
    (dict(ph=0.2), "IV-DEC-1", ("не подтверждены",), ("предложение владельцу",)),
    (dict(ph=0.05), "IV-DEC-1", ("не подтверждены",), ("предложение владельцу",)),
    (dict(ps=0.05), "IV-DEC-1", ("не подтверждены",), ("предложение владельцу",)),
    (dict(q={"S-IVL": 0.200}), "IV-DEC-1", (), ("не выполнено",)),                       # равенство: «не хуже» ≤
    (dict(q={"S-IVL": 0.199}), "IV-DEC-2", ("S-IV против S-IVL",), ()),
    (dict(sets=(True, False)), "IV-DEC-2", ("У к S-RCK",), ()),
    (dict(sets=(False, True)), "IV-DEC-2", ("У к W5-G",), ()),
    (dict(q={"S-IV": 0.22}), "IV-DEC-5", ("не улучшила S-RCK",), ()),
    (dict(q={"S-IV": 0.210}), "IV-DEC-5", (), ()),                                       # равенство с S-RCK — не улучшение
    (dict(q={"S-IVC": 0.199}), "IV-DEC-3", ("уровень, а не условный эффект", "цена закрепления"), ()),
    (dict(q={"S-IVC": 0.200}), "IV-DEC-3", (), ()),                                      # равенство с IV-C — H-IV2 строгое
    (dict(q={"S-IVP": 0.199}), "IV-DEC-4", ("не связан со временем",), ()),
    (dict(q={"S-IVC": 0.199, "S-IVP": 0.199}), "IV-DEC-3", (), ()),                      # приоритет: H-IV2 раньше H-IV3
]


def dec_problems(fn) -> list:
    bad = []
    for kw, want, has, hasnt in CASES:
        v, t = fn(**kw)
        bad += ["%s: код %s вместо %s" % (kw, v, want)] * (v != want)
        bad += ["%s: нет «%s»" % (kw, s) for s in has if s not in t]
        bad += ["%s: лишнее «%s»" % (kw, s) for s in hasnt if s in t]
        bad += ["%s: нет оговорки о замене S-RCK" % kw] * ("не заменяется без решения владельца" not in t)
    return bad


def test_dec_known_answers_all_codes():
    assert dec_problems(code) == []


def mutated(fn_decide):
    def run(**kw):
        orig = GD.decide
        GD.decide = fn_decide
        try:
            return code(**kw)
        finally:
            GD.decide = orig
    return run


def base_decide(dec, tbl, st, cond):
    p = dec.set_index("id")["passed"].map(bool)
    return cond(p, tbl.set_index("series")["qlike"]), "текст не сверен; S-RCK не заменяется без решения владельца (класс A)"


@pytest.mark.parametrize("name,cond", [
    ("всегда 1", lambda p, q: "1"),
    ("порядок: H-IV3 раньше H-IV2", lambda p, q: "5" if not p["H-IV1"] else "4" if not p["H-IV3"] else "3" if not p["H-IV2"] else "1"),
    ("условие IVL снято", lambda p, q: "5" if not p["H-IV1"] else "3" if not p["H-IV2"] else "4" if not p["H-IV3"] else "1" if (p["У к W5-G"] and p["У к S-RCK"]) else "2"),
    ("набор Б снят", lambda p, q: "5" if not p["H-IV1"] else "3" if not p["H-IV2"] else "4" if not p["H-IV3"] else "1" if (p["У к W5-G"] and p["S-IV против S-IVL"]) else "2"),
    ("H-IV2 нестрогое", lambda p, q: "5" if not p["H-IV1"] else "3" if not q[IV] <= q["S-IVC"] else "4" if not p["H-IV3"] else "1" if (p["У к W5-G"] and p["У к S-RCK"] and p["S-IV против S-IVL"]) else "2"),
])
def test_mut_dec_condition_substituted_is_caught(name, cond):
    f = mutated(lambda dec, tbl, st: (lambda r: (r[0], r[1]))(base_decide(dec, tbl, st, cond)))
    assert dec_problems(f) != []


def test_dec_row_value_follows_flags_in_table_rows():
    tbl, g, st = make()
    rows = GD.dec_rows(tbl, g, st, {})
    assert set(rows["id"]) >= {"H-IV1", "H-IV2", "H-IV3", "S-IV против S-IVL", "У к W5-G", "У к S-RCK", "IV-DEC"} and rows.set_index("id").loc["IV-DEC", "passed"] is True
    h1 = rows.set_index("id").loc["H-IV1"]
    assert h1["value"] == pytest.approx(100.0 * (0.200 - 0.210) / 0.210, rel=1e-12) and h1["threshold"] == 0.0     # Δ в % QLIKE базы, минус — лучше
    assert code({"S-IV": 0.22})[0] == "IV-DEC-5" and code()[0] == "IV-DEC-1"     # один вход таблицы меняет решение


def test_dec0_row_and_text():
    r = GD.dec0("а: нет").set_index("id").loc["IV-DEC"]
    assert r["value"] == "IV-DEC-0" and bool(r["passed"]) is False and r["text"].startswith("IV не запускался: синтетический допуск (а/в) не пройден")


def test_constants_from_spec():
    assert C.THR == {"У1-S": 0.415, "У2-S": 0.50, "У3-S": 1.00} and C.KTRIM == 22 and C.M_FAMILY == 10 and C.ACTIVE_FROM == "2020-08-03"


def calendar_n(n=2198):
    return pd.DatetimeIndex(pd.Timestamp("2018-01-04") + pd.to_timedelta(np.unique(np.round(np.linspace(0, 3232, n)).astype(int)), "D"))


def guard_row(x1=0.0, x2=0.0, x3=None):
    """Δ в h1 = x1, h2 = x2 (в долях); 2018 — x3 (по умолчанию как h1); остальное — константа 0,3 у всех 12 рядов."""
    tp = calendar_n()
    y = tp.year.to_numpy()
    f = np.where(y <= 2021, 1.0 + x1, 1.0 + x2)
    f = np.where(y == 2018, 1.0 + (x1 if x3 is None else x3), f)
    ls = {k: np.full(len(tp), 0.3) for k in C.SHOWN}
    ls[IV] = 0.3 * f
    yrs = GD.years(tp, ls)
    return GD.guard(tp, ls, yrs).set_index(["set", "id"])


@pytest.mark.parametrize("ident,kw,value,ok", [("У1-S", dict(x1=0.00414), 0.414, True), ("У1-S", dict(x1=0.00416), 0.416, False),
                                               ("У2-S", dict(x2=0.00499), 0.499, True), ("У2-S", dict(x2=0.00501), 0.501, False),
                                               ("У3-S", dict(x1=0.0, x3=0.00999), 0.999, True), ("У3-S", dict(x1=0.0, x3=0.01001), 1.001, False)])
def test_threshold_boundaries_known_answers(ident, kw, value, ok):
    for name in ("к S-RCK", "к W5-G"):
        r = guard_row(**kw).loc[(name, ident)]
        assert float(r["value"]) == pytest.approx(value, abs=1e-9) and bool(r["passed"]) is ok


def test_mut_threshold_changed_is_caught(monkeypatch):
    monkeypatch.setitem(C.THR, "У1-S", 0.5)
    assert bool(guard_row(x1=0.0045).loc[("к S-RCK", "У1-S"), "passed"]) is True      # мутант пропускает 0,45 % > 0,415
    monkeypatch.undo()
    assert bool(guard_row(x1=0.0045).loc[("к S-RCK", "У1-S"), "passed"]) is False


def test_years_contributions_sum_to_delta_known_answer_and_mutation():
    tp = calendar_n()
    ls = {k: np.full(len(tp), 0.3) for k in C.SHOWN}
    ls[IV] = np.full(len(tp), 0.2)
    yrs = GD.years(tp, ls)
    assert GD.identity_gap(yrs) < 1e-12
    tot = yrs[(yrs["series"] == IV) & (yrs["base"] == "S-RCK") & yrs["kind"].isin(("period", "half"))]
    assert set(np.round(tot["delta_total_pct"], 10)) == {round(100.0 * (0.2 - 0.3) / 0.3, 10)}
    bad = yrs.copy()
    i = bad[(bad["kind"] == "period") & (bad["base"] != "-")].index[3]
    bad.loc[i, "contrib_pct"] += 1e-6                                              # выброшенная / задвоенная дата
    assert GD.identity_gap(bad) > 1e-9
