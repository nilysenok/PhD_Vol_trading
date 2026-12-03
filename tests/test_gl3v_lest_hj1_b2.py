"""LEST HJ1: таблица решения В2 (и справочные В1, В3) на известных ответах. Границы включительно (потеря ровно 1,0 % проходит; 14 из 17 бумаг проходит, 13 — нет; 4 из 5 лет проходит, 3 — нет;
М17 full 0,4656 проходит, 0,4657 — нет); ворота — по full, устойчивость — по dev; допуск HAR-J; В1, В3 на выбор не влияют. Мутанты (подмена исходника `b2.py`): «ворота по dev вместо full»,
«порог В2 сдвинут» (строго меньше / 13 бумаг / ворота шире), «допуск HAR-J не учтён», «выбор по В1», «В3 по среднему вместо максимума» — каждый ловится."""
from __future__ import annotations

import inspect
import types

import pytest

from models_v2.gl3v.lest_hj1 import b2, spec as S

THR = {"lim_pct": 1.0, "min_tickers": 14, "min_years": 4}
GATE = 0.4656


def mutate(module, *pairs):
    src = inspect.getsource(module)
    for old, new in pairs:
        assert src.count(old) == 1, f"в исходнике {src.count(old)} вхождений {old!r}"
        src = src.replace(old, new)
    mod = types.ModuleType(module.__name__ + "_mut")
    mod.__package__, mod.__file__ = module.__package__, module.__file__
    exec(compile(src, module.__file__, "exec"), mod.__dict__)
    return mod


def tp(n_ok: int, bad: float = 5.0, edge: float = 1.0) -> dict:
    return {f"T{i}": (edge if i < n_ok else bad) for i in range(17)}  # n_ok бумаг ровно на границе


def yp(n_ok: int, bad: float = 2.0, edge: float = 1.0) -> dict:
    return {2017 + i: (edge if i < n_ok else bad) for i in range(5)}


def dev(**kw) -> dict:
    return {"m17": 0.30, "loss_pct": 0.0, "tick_pct": tp(17), "year_pct": yp(5), "crisis_pct": 0.0} | kw


def known(m) -> list:
    """Известные ответы на модуле `m` (честном или мутанте); возвращает список нарушений."""
    bad = []

    def chk(cond, msg):
        if not cond:
            bad.append(msg)
    c = lambda full, t=None, y=None, cr=0.0: m.checks(full, tp(17) if t is None else t, yp(5) if y is None else y, cr, THR, GATE)  # noqa: E731
    chk(c(0.4656)["gate"] and not c(0.4657)["gate"], "ворота: 0,4656 проходит, 0,4657 нет")
    chk(c(0.4656, t=tp(14))["tickers"] and not c(0.4656, t=tp(13))["tickers"], "бумаги: 14 из 17 (ровно 1,0 %) проходит, 13 нет")
    chk(not c(0.4656, t={**tp(17), "T0": 1.0001})["tickers_ok"] == 17, "бумага 1,0001 % не проходит")
    chk(c(0.4656, y=yp(4))["years"] and not c(0.4656, y=yp(3))["years"], "годы: 4 из 5 проходит, 3 нет")
    chk(c(0.4656, cr=1.0)["crisis"] and not c(0.4656, cr=1.0001)["crisis"] and not c(0.4656, cr=None)["crisis"], "кризис: 1,0 проходит, 1,0001 и пустое окно — нет")
    chk(c(0.4656, t=tp(14), y=yp(4), cr=1.0)["b2"], "все четыре на границе — В2 проходит")
    chk(not c(0.4657, t=tp(14), y=yp(4), cr=1.0)["b2"], "ворота не пройдены — В2 нет, хотя устойчивость есть")
    chk(not c(0.4656, t=tp(13))["b2"] and not c(0.4656, y=yp(3))["b2"] and not c(0.4656, cr=1.5)["b2"], "любая из трёх строк устойчивости рушит В2")
    chk(c(0.4656, t={**tp(17), "T0": 6.7}, y={**yp(5), 2017: 3.6})["b3"], "В3: бумага 6,7 и год 3,6 проходят")
    chk(not c(0.4656, t={**tp(17), "T0": 6.8})["b3"] and not c(0.4656, y={**yp(5), 2017: 3.7})["b3"], "В3: бумага 6,8 и год 3,7 проваливают")
    chk(not c(0.4656, y={2017: 0.0, 2018: 0.0, 2019: 0.0, 2020: 0.0, 2021: 5.0})["b3"], "В3 — максимум, а не среднее (среднее 1,0, максимум 5,0)")
    e2 = S.by_name("E2")
    r_dev_gate = m.make_row(e2, dev(m17=0.30), {"m17": 0.50}, 0.48, THR, GATE)
    chk(not r_dev_gate["gate"] and not r_dev_gate["b2"], "ворота по full: dev 0,30 хорош, full 0,50 — не проходит")
    r_ok = m.make_row(e2, dev(), {"m17": 0.40}, 0.48, THR, GATE)
    chk(r_ok["gate"] and r_ok["b2"] and abs(r_ok["reserve_pct"] - 100 * 0.08 / 0.48) < 1e-9 and r_ok["admitted"] and r_ok["m17_dev"] == 0.30 and r_ok["m17_full"] == 0.40, "строка: запас = (цель − full)/цель")
    r_full_ok_dev_bad = m.make_row(e2, dev(m17=0.60), {"m17": 0.40}, 0.48, THR, GATE)
    chk(r_full_ok_dev_bad["gate"], "ворота не зависят от dev: dev 0,60, full 0,40 — ворота пройдены")
    # решение
    row = lambda name, **kw: m.make_row(S.by_name(name), dev(**kw.get("d", {})), {"m17": kw.get("full", 0.40)}, 0.48, THR, GATE)  # noqa: E731
    dj, e2c_bad, k1 = row("DJ"), row("E2", d={"crisis_pct": 2.0}), row("K1E1")
    d1 = m.decide([dj, e2c_bad, k1])
    chk(d1 == {"B2": "K1E1", "B1": "DJ", "B3": "DJ"}, f"E2 не прошла кризис, DJ не допущена → В2 = K1E1, В1/В3 = DJ (справочно); получено {d1}")
    d2 = m.decide([dj, row("E2"), k1])
    chk(d2["B2"] == "E2", f"E2 прошла все четыре → В2 = E2; получено {d2}")
    d3 = m.decide([row("DJ", full=0.50), row("E2", full=0.50), row("K1E1", full=0.50)])
    chk(d3 == {"B2": None, "B1": None, "B3": None}, f"ни одна не прошла ворота; получено {d3}")
    d4 = m.decide([row("DJ", d={"tick_pct": tp(0), "year_pct": yp(0, bad=9.0)}), row("E2"), k1])
    chk(d4["B1"] == "DJ" and d4["B3"] == "E2" and d4["B2"] == "E2", f"В1 берёт DJ (только ворота), В3 пропускает её по провалу, В2 — E2; получено {d4}")
    return bad


def test_known_answers_honest_module_has_no_violations():
    assert known(b2) == []


MUTANTS = {
    "ворота по dev вместо full": [('c = checks(full["m17"],', 'c = checks(dev["m17"],')],
    "порог ворот сдвинут (шире на 1 %)": [("gate = bool(m17_full <= gate_v)", "gate = bool(m17_full <= gate_v * 1.01)")],
    "граница потери строгая": [('n_t = sum(v <= thr["lim_pct"] for v in tick_pct.values())', 'n_t = sum(v < thr["lim_pct"] for v in tick_pct.values())')],
    "порог бумаг 13 вместо 14": [('n_t >= thr["min_tickers"]', 'n_t >= thr["min_tickers"] - 1')],
    "порог лет 3 вместо 4": [('n_y >= thr["min_years"]', 'n_y >= thr["min_years"] - 1')],
    "кризис при пустом окне проходит": [('crisis_pct is not None and crisis_pct <= thr["lim_pct"]', 'crisis_pct is None or crisis_pct <= thr["lim_pct"]')],
    "кризис не входит в В2": [('c["b2"] = c["gate"] and c["tickers"] and c["years"] and c["crisis"]', 'c["b2"] = c["gate"] and c["tickers"] and c["years"]')],
    "допуск HAR-J не учтён": [('r["admitted"] and r["b2"]', 'r["b2"]')],
    "выбор по В1 (только ворота)": [('r["admitted"] and r["b2"]', 'r["admitted"] and r["gate"]')],
    "В3 по среднему вместо максимума": [("max(year_pct.values()) <= S.B3_YEAR", "sum(year_pct.values()) / len(year_pct) <= S.B3_YEAR")],
    "запас от цели перевёрнут": [("100.0 * (tgt - full[\"m17\"]) / tgt", "100.0 * (full[\"m17\"] - tgt) / tgt")],
}


@pytest.mark.parametrize("name", list(MUTANTS))
def test_mutant_is_caught_by_known_answers(name):
    assert known(mutate(b2, *MUTANTS[name])), f"мутант не пойман: {name}"


def _synth_L():
    import numpy as np
    import pandas as pd

    from models_v2.gl3v.common import evalq
    rng, rows = np.random.default_rng(1), []
    for k in range(17):
        for d in pd.bdate_range("2017-01-03", "2021-12-20")[::4]:
            rows.append((d, f"T{k:02d}", float(np.exp(rng.normal(-8, 0.3)))))
    base = pd.DataFrame(rows, columns=["date", "ticker", "rv"])
    base["f"] = base["rv"] * np.exp(rng.normal(0, 0.1, len(base)))
    worse = base.copy()
    bad = worse["date"].dt.year == 2018
    worse.loc[bad, "f"] = worse.loc[bad, "f"] * 3.0
    return base, worse, evalq


def test_dev_from_L_known_answers_same_series_and_one_bad_year():
    import numpy as np
    base, worse, evalq = _synth_L()
    L0 = evalq.align({"a": base, "b": base})
    same = b2.dev_from_L(L0, ("2020-02-01", "2020-04-30"))
    assert same["loss_pct"] == 0.0 and set(same["tick_pct"].values()) == {0.0} and set(same["year_pct"].values()) == {0.0} and same["crisis_pct"] == 0.0
    L1 = evalq.align({"a": worse, "b": base})
    w = b2.dev_from_L(L1, ("2020-02-01", "2020-04-30"))
    ytr = {y: float(np.mean(L1.loc[L1["year"] == y, "a"].to_numpy())) for y in range(2017, 2022)}  # не М17: контроль знака и порядка
    assert w["year_pct"][2018] > 1.0 and ytr[2018] > ytr[2019]
    assert all(abs(w["year_pct"][y]) < 1e-9 for y in (2017, 2019, 2020, 2021)) and w["loss_pct"] > 0 and abs(w["crisis_pct"]) < 1e-9
    assert len(w["tick_pct"]) == 17 and min(w["tick_pct"].values()) > 0  # у каждой бумаги проигран один год из пяти
    assert w["m17"] > w["m17_base"]
    assert checks_from(w)["years_ok"] == 4  # 2018 провален, остальные четыре проходят (≤ 1,0 %)


def checks_from(w):
    return b2.checks(0.40, w["tick_pct"], w["year_pct"], w["crisis_pct"], THR, GATE)
