"""AB (Ж-308), расследование отказа A-KKT: `dab_core.fit` отказывает SystemExit, когда по `a` излом, а по `b` остаётся |∂f| > 1e-8 (`docs/otchety/harj_struct/DRE/AB/KKT_DIAG.md`).
Причина: целевая f(a) кусочно-гладкая (одна пара пула пересекает границу min/max по T — скачок производной 4·10⁻⁶…5·10⁻⁵ на реальных данных); L-BFGS-B со сильным условием Вульфа не
завершает поиск вдоль направления через излом (ABNORMAL_TERMINATION_IN_LNSRCH или стагнация f), останавливается не точно на изломе, перезапуск из достигнутой точки не сдвигает x (x1 == x),
гладкая координата `b` остаётся недоведённой. Исправление автора (`dab_core.fit`: доводка покоординатными корнями перед отказом, CARD разд. 4 п. 5, ↺ 24.11): маркеры xfail(strict) сняты (класс № 209 а),
тесты 1–2 утверждают, что `fit` проходит (kkt ok, `polished`); тест 3 фиксирует механизм; мутанты «доводка снята» (круг доводки обрезан; `_polish` — тождество) ловятся тем же сценарием.
Без доводки `fit` на этих задачах отказывает SystemExit. Seeds разработки 49800…49899, тестов 49900…49999; реальная RV не читается; тесты без сети."""
from __future__ import annotations

import os

import numpy as np
import pytest
import s18_dab_helpers as H
from scipy.optimize import brentq

from models_v2.s18 import dab_core as C

guard = H.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
TOY = (49800, 49802, (0.0, 0.0), 4)          # игрушка: seed игрушки, seed шума, звёздочка (a*, b*), месяц; воспроизводит отказ на всех 5 стартах
REAL = ("wc", 49805, 67)                       # реальный кадр: мир, seed, месяц (отказ из `--pre`)


def toy_pr():
    ts, ns, star, k = TOY
    T = H.toy(ts)
    Ms = H.toy_months(C, T)
    return C.problem(Ms, k, H.toy_Y(T, ns, star), T["top"])


def scen_toy(mod) -> None:
    """`fit` проходит на игрушке с изломом по a: kkt ok по независимой сверке, доводка применена, цель не хуже недоведённой точки."""
    pr = toy_pr()
    res = mod.fit("j", pr)
    assert C.kkt("j", res["x"], pr)[0], "условие оптимальности не выполнено после fit"
    assert res["polished"] is True and res["kkt"] in ("grad", "kink", "bound")
    assert any(res["ok_starts"]) and np.isfinite(res["f"])
    bnd = C._bounds("j", pr["om"])
    raw = C._lbfgs("j", C._start("j", 2, bnd), bnd, pr)
    assert res["f"] <= C.objective("j", raw, pr)[0] + 1e-12, "доведённое решение хуже сырого L-BFGS-B"


def test_fit_j_passes_on_kink_in_a_toy():
    scen_toy(C)


def test_fit_j_kink_toy_without_polish_is_refused_mutants_caught():
    """Мутант «доводка снята»: оба варианта (круг доводки обрезан; `_polish` — тождество) дают отказ там, где честный `fit` проходит."""
    for tag, pairs in (("no_second_round", [("for polished in (False, True):", "for polished in (False,):")]),
                       ("polish_identity", [("    x = np.array(x0, float)\n    for _ in range(SWEEPS):", "    return np.array(x0, float)\n    for _ in range(SWEEPS):")])):
        H.check_caught(scen_toy, pairs, "kkt_" + tag)


def test_fit_without_refusal_is_not_polished():
    """Где отказа не было, доводка не включается (`polished` False): решение побитно прежнее."""
    T = H.toy(49901)
    Ms, Y = H.toy_months(C, T), H.toy_Y(T, 49903)
    res = [C.fit("j", C.problem(Ms, k, Y, T["top"])) for k in (3, 5, 7)]
    assert all(r["polished"] is False for r in res) and all(C.kkt("j", r["x"], C.problem(Ms, k, Y, T["top"]))[0] for r, k in zip(res, (3, 5, 7)))


@pytest.mark.skipif(os.environ.get("DAB_SLOW") != "1", reason="реальный кадр, ~1 мин; DAB_SLOW=1")
def test_fit_j_passes_on_real_wc_49805_month_67():
    from models_v2.s18 import dab_syn as SY
    D = SY.frame()
    Y = SY.world(D, REAL[0], REAL[1])[0]
    top = SY.GR.labels(D["d"], D["tp"], Y)["top"]
    pr = C.problem(D["Ms"], REAL[2], Y, np.asarray(top, bool))
    res = C.fit("j", pr)
    assert C.kkt("j", res["x"], pr)[0] and res["polished"] is True


def _coord_root(x, i, lo, hi, pr):
    """Корень производной по координате i (остальные закреплены): скобка удвоением шага от 1e-7 против знака g, затем brentq."""
    def g(t):
        y = x.copy()
        y[i] = t
        return C.objective("j", y, pr)[1][i]
    g0 = g(x[i])
    sgn, s = (-1.0 if g0 > 0 else 1.0), 1e-7
    while True:
        t = min(max(x[i] + sgn * s, lo), hi)
        if g(t) * g0 <= 0.0 or t in (lo, hi):
            break
        s *= 2.0
    y = x.copy()
    y[i] = brentq(g, min(x[i], t), max(x[i], t), xtol=1e-15) if g(t) * g0 <= 0.0 else t
    return y


def test_mechanism_kink_in_a_stalled_point_and_coordinate_root_fix():
    pr = toy_pr()
    bnd = C._bounds("j", pr["om"])
    x = C._lbfgs("j", C._start("j", 2, bnd), bnd, pr)          # старт r = 2 боевого `fit`: L-BFGS-B с перезапусками
    g = C.objective("j", x, pr)[1]
    e = np.array([C.DH, 0.0])
    left, right = C.objective("j", x - e, pr)[1][0], C.objective("j", x + e, pr)[1][0]
    assert left < 0.0 < right and right - left > 1e-3          # a — излом (скачок производной), x на нём в пределах 1e-9
    assert abs(g[1]) > C.TOL_KKT                               # b недоведена: |∂f/∂b| > 1e-8
    assert not C.kkt("j", x, pr, bnd)[0]                       # условие оптимальности не выполнено — отказ fit обоснован текущим кодом
    h = 1e-5                                                   # аналитический градиент по b верен (отброшена гипотеза «ошибка градиента»)
    fd = (C.objective("j", x + np.array([0.0, h]), pr)[0] - C.objective("j", x - np.array([0.0, h]), pr)[0]) / (2 * h)
    assert abs(fd - g[1]) < 5e-9
    y = x.copy()
    for _ in range(3):                                         # доводка: корень производной по каждой координате (кандидат (а)); излом по a берётся как смена знака
        for i, (lo, hi) in enumerate(bnd):
            y = _coord_root(y, i, lo, hi, pr)
        if C.kkt("j", y, pr, bnd)[0]:
            break
    assert C.kkt("j", y, pr, bnd)[0]
    assert C.objective("j", y, pr)[0] <= C.objective("j", x, pr)[0]
    assert abs(C.objective("j", y, pr)[1][1]) < 1e-12
