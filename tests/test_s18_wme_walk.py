"""W12-ME, `wme_walk`: пул закрытых пар (PIT, «закрыто + 1»), блоки правила R (126, обучение строго раньше блока, T_b ∌ V_b), правило `decide` («2 из 3», ничья → больший λ, θ = 0 в сетке,
ME1u — argmin среднего), G на блоке валидации против S-RCK, боевой `fit_month` (порча будущего не меняет подгонку месяца), сборка ряда, `run` только под реестром, `--check` только читает.
Синтетика (`make_world`), реальная цель не читается; seeds 74910…74915. Мутанты — копии `wme_walk` (scratchpad `w12/me/mut_code/`)."""
import contextlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

_s = importlib.util.spec_from_file_location("wme_h_walk", Path(__file__).with_name("test_s18_wme_h.py"))
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wme_data as MD  # noqa: E402
from models_v2.s18 import wme_model as M  # noqa: E402
from models_v2.s18 import wme_walk as W  # noqa: E402

WORLD = H.make_world(74910)
I = WORLD.I
Y = KS.null({"F0": I.F0}, 74911)
MS = W.months(I)
A_LAST, B_LAST = MS[-1]
LAM = {"ME1": 1e-2, "ME1a": 1e-2, "ME1u": 1e-3}
GUARD_FM = "if len(P) and (I.tp[P] > I.d[days[0]]).any():"
GUARD_POOL = "if (I.tp[P] > D).any():"


@contextlib.contextmanager
def forced(Wm, lam):
    """Подмена `decide` на фиксированный λ (чтобы финальная подгонка и прогноз выполнялись независимо от шума мира)."""
    old = Wm.decide
    Wm.decide = lambda G, var: (lam, {k: 3 for k in Wm.LAMS[var]})
    try:
        yield
    finally:
        Wm.decide = old


def pit_pair(Wm, var):
    D = I.d[A_LAST]
    P, days = Wm.pool(I, A_LAST), np.arange(A_LAST, B_LAST)
    Ic = MD.build(MD.corrupt_after(WORLD.F, D, np.random.default_rng(74912)), *WORLD.tabs)
    Y2 = np.where(I.tp > D, Y * np.exp(np.random.default_rng(74913).normal(0, 1, len(Y))), Y)
    with forced(Wm, LAM[var]):
        return Wm.fit_month(I, Y, P, days, var), Wm.fit_month(Ic, Y2, P, days, var)


_HON = {}


def honest(var):
    if var not in _HON:
        with forced(W, LAM[var]):
            _HON[var] = W.fit_month(I, Y, W.pool(I, A_LAST), np.arange(A_LAST, B_LAST), var)
    return _HON[var]


def test_world_has_active_last_month_and_early_inactive():
    assert len(W.pool(I, A_LAST)) >= 630 + 3 * 0 and len(MS) >= 30
    assert len(W.pool(I, MS[3][0])) < W.MIN_POOL


# ---------- пул и блоки ----------

def chk_pool_exact(Wm):
    for a, _ in MS[::3] + [MS[-1]]:
        D = I.d[a]
        P = Wm.pool(I, a)
        exp = np.flatnonzero(I.tp <= D)
        assert np.array_equal(np.sort(P), exp), "пул месяца %s ≠ {t⁺ ≤ D}" % str(D)[:10]
        assert (I.tp[P] <= D).all() and (np.diff(I.tp[P].astype("int64")) >= 0).all(), "t⁺ пула не по возрастанию или > D"
    a = MS[-1][0]
    assert a in set(np.flatnonzero(I.d == I.d[a])) and a not in set(Wm.pool(I, a)), "пара с d = D (t⁺ > D) попала в пул"


def chk_pool_guard_in_pool(Wm):
    old = Wm.YA.closed_pool
    nxt = int(np.flatnonzero(I.tp > I.d[A_LAST])[0])
    Wm.YA.closed_pool = lambda tp, d, D: np.append(old(tp, d, D), nxt)
    try:
        with pytest.raises(SystemExit):
            Wm.pool(I, A_LAST)
    finally:
        Wm.YA.closed_pool = old


def chk_guard_in_fit_month(Wm):
    P = Wm.pool(I, A_LAST)
    nxt = int(np.flatnonzero(I.tp > I.d[A_LAST])[0])
    with pytest.raises(SystemExit):
        Wm.fit_month(I, Y, np.append(P, nxt), np.arange(A_LAST, B_LAST), "ME1")


def test_pool_exact_honest():
    chk_pool_exact(W)


def test_guards_honest():
    chk_pool_guard_in_pool(W)
    chk_guard_in_fit_month(W)


def test_blocks_layout_and_equal_to_r_walk():
    P = W.pool(I, A_LAST)
    bl = W.blocks(P)
    assert len(bl) == 3 and W.VAL == 126 and W.NB == 3
    for b, (T, V) in enumerate(bl):
        assert len(V) == 126 and np.array_equal(V, P[len(P) - 126 * (3 - b): len(P) - 126 * (2 - b)]), "V_%d не блок 126 пар" % (3 - b)
        assert len(set(T) & set(V)) == 0 and T.max() < V.min(), "T_b ∋ V_b или обучение не раньше блока"
        assert I.tp[T].max() <= I.tp[V].min(), "t⁺ обучения позже t⁺ блока"
        assert np.array_equal(T, P[: len(T)]) and len(T) == len(P) - 126 * (3 - b)
    assert np.array_equal(bl[2][1], P[-126:]), "V₃ — не последние 126 пар"
    for (T1, V1), (T2, V2) in zip(bl, RW.blocks(P)):
        assert np.array_equal(T1, T2) and np.array_equal(V1, V2), "блоки ≠ r_walk.blocks"


def test_pool_and_blocks_mutants_are_caught():
    cases = {
        "pool_closed_plus_one": ([("D = I.d[a]\n    P = YA.closed_pool(I.tp, I.d, D)", "D = I.d[a + 1]\n    P = YA.closed_pool(I.tp, I.d, D)"), (GUARD_FM, "if False:")], "pit"),
        "pool_d_le_D": ([("P = YA.closed_pool(I.tp, I.d, D)", "P = np.flatnonzero(I.d <= D)"), (GUARD_POOL, "if False:"), (GUARD_FM, "if False:")], "exact"),
        "pool_guard_removed": ([(GUARD_POOL, "if False:")], "guard_pool"),
        "fit_month_guard_removed": ([(GUARD_FM, "if False:")], "guard_fm"),
        "T_includes_V": ([("P[: len(P) - VAL * (NB - b)], P[len(P)", "P[: len(P) - VAL * (NB - b - 1)], P[len(P)")], "blocks"),
        "V_first_block_wrong": ([("P[len(P) - VAL * (NB - b): len(P) - VAL * (NB - b - 1)]) for b", "P[len(P) - VAL * (NB - b) - 1: len(P) - VAL * (NB - b - 1)]) for b")], "blocks"),
    }
    for name, (pairs, how) in cases.items():
        Wm = H.mutant_multi("wme_walk", pairs, name)
        if how == "pit":
            r0, r1 = pit_pair(Wm, "ME1")
            assert r0["theta"].tobytes() != r1["theta"].tobytes(), "мутант %s не пойман PIT-проверкой" % name
            continue
        try:
            if how == "exact":
                chk_pool_exact(Wm)
            elif how == "guard_pool":
                chk_pool_guard_in_pool(Wm)
            elif how == "guard_fm":
                chk_guard_in_fit_month(Wm)
            else:
                P = Wm.pool(I, A_LAST)
                for (T1, V1), (T2, V2) in zip(Wm.blocks(P), W.blocks(P)):
                    assert np.array_equal(T1, T2) and np.array_equal(V1, V2)
        except BaseException as e:      # noqa: BLE001 — любое расхождение (в т. ч. pytest.raises → Failed) = пойман
            if isinstance(e, KeyboardInterrupt):
                raise
            continue
        pytest.fail("мутант %s не пойман" % name)


def test_sort_by_tplus_mutant_is_equivalent():
    """Сортировка пула по t⁺ — защитная: t⁺ монотонен по d (t⁺ — следующая сессия), порядок closed_pool уже по возрастанию ⇒ мутант без сортировки эквивалентен."""
    Wm = H.mutant("wme_walk", "P = P[np.argsort(I.tp[P], kind=\"stable\")]", "pass", "no_sort")
    for a, _ in MS[::5]:
        assert np.array_equal(Wm.pool(I, a), W.pool(I, a))


# ---------- decide ----------

G1 = {0.1: [-1, -1, 1], 0.01: [-1, 1, 1], 0.001: [-1, -1, -1]}


def chk_decide(Wm):
    d = lambda G, var="ME1": Wm.decide(G, var)[0]
    assert d(G1) == 0.001, "наибольшее число побед — λ = 1e-3"
    assert d({0.1: [-1, -1, 1], 0.01: [-1, -1, 1], 0.001: [1, 1, 1]}) == 0.1, "ничья по числу побед — больший λ"
    assert d({0.1: [-1, 1, 1], 0.01: [1, -1, 1], 0.001: [1, 1, -1]}) == 0.0, "1 из 3 — нет допущенных ⇒ θ = 0"
    assert d({0.1: [0.0, 0.0, 0.0], 0.01: [0.0, 0.0, -1], 0.001: [-1e-300, 0.0, 1]}) == 0.0, "G = 0 не победа (строго < 0); 1 победа не допускает"
    assert d({0.1: [-1, -1, 1], 0.01: [1, 1, 1], 0.001: [1, 1, 1]}) == 0.1, "ровно 2 из 3 допускается"
    assert Wm.decide(G1, "ME1")[1] == {0.1: 2, 0.01: 1, 0.001: 3}
    assert d({0.1: [-1, -1, -1], 0.01: [-1, -1, -1], 0.001: [-1, -1, -1]}) == 0.1, "все равны ⇒ больший λ"
    # ME1u: argmin среднего G, ничья — больший λ, варианта θ = 0 нет
    gu = {1e-3: [1.0, 1.0, 1.0], 1e-4: [2.0, 2.0, 2.0], 1e-5: [3.0, 3.0, 3.0]}
    assert Wm.decide(gu, "ME1u")[0] == 1e-3, "ME1u: θ = 0 нет, берётся минимум среднего даже при G > 0"
    assert Wm.decide({1e-3: [1, 1, 1], 1e-4: [1, 1, 1], 1e-5: [1, 1, 1]}, "ME1u")[0] == 1e-3, "ME1u: ничья — больший λ"
    assert Wm.decide({1e-3: [-9.0, 1, 1], 1e-4: [0.5, 0.5, 0.5], 1e-5: [3, 3, 3]}, "ME1u")[0] == 1e-3, "ME1u: среднее (−7/3 < 0,5), не медиана (1 > 0,5)"
    assert Wm.LAMS == {"ME1": (1e-1, 1e-2, 1e-3), "ME1a": (1e-1, 1e-2, 1e-3), "ME1u": (1e-3, 1e-4, 1e-5)} and Wm.MIN_POOL == 630 and Wm.MIN_W == 2


def test_decide_honest_and_equal_to_r_walk_rule():
    chk_decide(W)
    assert tuple(RW.LAMS) == W.LAMS["ME1"] and RW.MIN_W == W.MIN_W, "сетка/порог не как в r_walk"
    rng = np.random.default_rng(74914)
    for _ in range(300):
        G = {lam: list(rng.normal(0, 1, 3)) for lam in W.LAMS["ME1"]}
        assert W.decide(G, "ME1")[0] == RW.decide(G, "blocks")[0], "decide ≠ r_walk.decide"


@pytest.mark.parametrize("name,old,new", [
    ("min_w_one", "VAL, NB, MIN_POOL, MIN_W = 126, 3, 630, 2", "VAL, NB, MIN_POOL, MIN_W = 126, 3, 630, 1"),
    ("win_when_zero", "int(sum(g < 0 for g in G[lam]))", "int(sum(g <= 0 for g in G[lam]))"),
    ("tie_smaller_lambda", "max(l for l in ok if w[l] == max(w[k] for k in ok))", "min(l for l in ok if w[l] == max(w[k] for k in ok))"),
    ("no_zero_option", "if ok else 0.0)", "if ok else min(lams))"),
    ("me1u_tie_smaller", "min(lams, key=lambda lam: (m[lam], -lam))", "min(lams, key=lambda lam: (m[lam], lam))"),
    ("me1u_median", "float(np.mean(G[lam]))", "float(np.median(G[lam]))"),
    ("first_ok_not_most_wins", "max(l for l in ok if w[l] == max(w[k] for k in ok))", "max(ok)"),
    ("grid_changed", "\"ME1\": (1e-1, 1e-2, 1e-3)", "\"ME1\": (1e-1, 1e-2, 1e-4)"),
    ("min_pool", "VAL, NB, MIN_POOL, MIN_W = 126, 3, 630, 2", "VAL, NB, MIN_POOL, MIN_W = 126, 3, 63, 2"),
])
def test_decide_mutants_are_caught(name, old, new):
    Wm = H.mutant("wme_walk", old, new, name)
    with pytest.raises((AssertionError, KeyError)):     # сетка изменена — KeyError в decide тоже «пойман»
        chk_decide(Wm)


# ---------- fit_month: пути данных (шпион на view) и G ----------

def _spy_run(Wm, var="ME1", lam=1e-2):
    calls = []

    def view(I_, Y_, sel, fitsel, var_):
        calls.append((np.array(sel), np.array(fitsel)))
        return Wm._view(I_, Y_, sel, fitsel, var_)
    P, days = Wm.pool(I, A_LAST), np.arange(A_LAST, B_LAST)
    with forced(Wm, lam):
        r = Wm.fit_month(I, Y, P, days, var, view=view)
    return calls, P, days, r


def chk_view_calls(Wm, var="ME1"):
    calls, P, days, r = _spy_run(Wm, var, LAM[var])
    assert len(calls) == 8, "число построений видов %d ≠ 3 блока × 2 + финал 2" % len(calls)
    for b, (T, V) in enumerate(W.blocks(P)):
        (s1, f1), (s2, f2) = calls[2 * b], calls[2 * b + 1]
        assert np.array_equal(s1, T) and np.array_equal(f1, T), "обучение блока %d — не T_b" % b
        assert np.array_equal(s2, V) and np.array_equal(f2, T), "валидация блока %d: стандартизация/пары не по T_b" % b
        assert np.intersect1d(s1, s2).size == 0 and I.tp[s1].max() <= I.tp[s2].min()
    (sP, fP), (sD, fD) = calls[6], calls[7]
    assert np.array_equal(sP, P) and np.array_equal(fP, P), "финальная подгонка — не на пуле P"
    assert np.array_equal(sD, days) and np.array_equal(fD, P), "прогноз месяца: стандартизация не по пулу"
    assert I.tp[sP].max() <= I.d[A_LAST], "в обучении пара t⁺ > D"
    assert r["max_tp"] <= I.d[A_LAST]


def test_view_calls_honest_all_vars():
    for var in ("ME1", "ME1a", "ME1u"):
        chk_view_calls(W, var)


def _fake_G(Wm, shift):
    """Подмена fit/predict: прогноз блока = ln F_RCK + shift; G известен: ell(Y, F_RCK·e^shift) − ell(Y, F_RCK) на V_b."""
    P = Wm.pool(I, A_LAST)
    old = (M.fit, M.predict)
    M.fit = lambda V, var, lam: [dict(theta=np.zeros(19), ok=True)]
    M.predict = lambda fits, V, var: (I.lnf_rck[V.sel] + shift, np.zeros(V.n))
    try:
        r = Wm.fit_month(I, Y, P, np.arange(A_LAST, B_LAST), "ME1")
    finally:
        M.fit, M.predict = old
    return r, P


def chk_G_known_answer(Wm):
    ell = lambda y, lf: float(np.mean(y * np.exp(-lf) + lf - np.log(y) - 1.0))
    r, P = _fake_G(Wm, 0.3)
    for b, (T, V) in enumerate(W.blocks(P)):
        exp = ell(Y[V], I.lnf_rck[V] + 0.3) - ell(Y[V], I.lnf_rck[V])
        for i in range(3):
            assert abs(r["G"][i, b] - exp) < 1e-12, "G_λ,b ≠ ell(Y, F(θ̂)) − ell(Y, F_RCK) на V_b: %.6f ≠ %.6f" % (r["G"][i, b], exp)
    r0, _ = _fake_G(Wm, 0.0)
    assert np.all(r0["G"] == 0.0), "прогноз = S-RCK ⇒ G ≡ 0"


def test_G_known_answer_honest():
    chk_G_known_answer(W)


def chk_fallback(Wm):
    P, days = Wm.pool(I, A_LAST), np.arange(A_LAST, B_LAST)
    n = []
    old = M.fit
    M.fit = lambda *a, **k: n.append(1) or old(*a, **k)
    old_d = Wm.decide
    Wm.decide = lambda G, var: (0.0, {k: 0 for k in Wm.LAMS[var]})
    try:
        r = Wm.fit_month(I, Y, P, days, "ME1")
    finally:
        M.fit, Wm.decide = old, old_d
    assert r["active"] and r["theta0"] and not r["fail"] and r["lam"] == 0.0, "θ = 0 по правилу: активен, θ = 0"
    assert r["lnF"].tobytes() == I.lnf_rck[days].tobytes() and not np.any(r["theta"]) and not np.any(r["dlnC"]), "θ = 0 ⇒ F = S-RCK побитно"
    assert len(n) == 9, "при θ = 0 финальная подгонка не нужна: подгонок %d ≠ 9 (3 блока × 3 λ)" % len(n)
    short = Wm.fit_month(I, Y, Wm.pool(I, MS[3][0]), np.arange(MS[3][0], MS[3][1]), "ME1")
    assert not short["active"] and short["theta0"] and short["lnF"].tobytes() == I.lnf_rck[MS[3][0]: MS[3][1]].tobytes() and short["lam"] != short["lam"], "до включения (пул < 630) ⇒ S-RCK"


def test_fallback_honest():
    chk_fallback(W)


def test_fit_month_mutants_are_caught():
    cases = {
        "V_stats_from_pool": ("VT, VV = view(I, Y, T, T, var), view(I, Y, Vb, T, var)", "VT, VV = view(I, Y, T, T, var), view(I, Y, Vb, P, var)", "views"),
        "T_stats_from_pool": ("VT, VV = view(I, Y, T, T, var), view(I, Y, Vb, T, var)", "VT, VV = view(I, Y, T, P, var), view(I, Y, Vb, T, var)", "views"),
        "final_on_pool_and_days": ("fits = M.fit(view(I, Y, P, P, var), var, lam)", "fits = M.fit(view(I, Y, np.append(P, days), P, var), var, lam)", "views"),
        "final_stats_from_days": ("VD = view(I, Y, days, P, var)", "VD = view(I, Y, days, days, var)", "views"),
        "base_from_train": ("base = _ell(Y[Vb], I.lnf_rck[Vb])", "base = _ell(Y[T], I.lnf_rck[T])", "G"),
        "base_zero": ("base = _ell(Y[Vb], I.lnf_rck[Vb])", "base = 0.0", "G"),
        "G_in_sample": ("_ell(Y[Vb], M.predict(M.fit(VT, var, lam), VV, var)[0]) - base", "_ell(Y[T], M.predict(M.fit(VT, var, lam), VT, var)[0]) - base", "G"),
        "ell_sum_not_mean": ("return float(np.mean(Y * np.exp(-lnF) + lnF - np.log(Y) - 1.0))", "return float(np.sum(Y * np.exp(-lnF) + lnF - np.log(Y) - 1.0))", "G"),
        "no_fallback_return": ("    if lam == 0.0:\n        return out", "    if False:\n        return out", "fallback"),
        "min_pool_zero": ("if len(P) < MIN_POOL:\n        return out", "if len(P) < 3:\n        return out", "fallback"),
        "fallback_not_rck": ("lnF=I.lnf_rck[days].copy(),", "lnF=I.lnf_rck[days].copy() + 1e-9,", "fallback"),
    }
    for name, (old, new, how) in cases.items():
        Wm = H.mutant("wme_walk", old, new, name)
        try:
            {"views": chk_view_calls, "G": chk_G_known_answer, "fallback": chk_fallback}[how](Wm)
        except BaseException as e:      # noqa: BLE001 — любое расхождение/сбой мутанта = пойман
            if isinstance(e, KeyboardInterrupt):
                raise
            continue
        pytest.fail("мутант %s не пойман" % name)


# ---------- PIT боевого fit_month ----------

@pytest.mark.parametrize("var", ["ME1", "ME1a", "ME1u"])
def test_pit_honest_corrupt_future_does_not_change_month_fit(var):
    r0, r1 = pit_pair(W, var)
    assert not r0["theta0"] and np.any(r0["theta"]), "θ = 0 — тест слеп"
    assert r0["theta"].tobytes() == r1["theta"].tobytes() and r0["lnF"][0] == r1["lnF"][0], "подгонка/прогноз дня D зависят от будущего"
    assert r0["ens_sd"].shape == r0["lnF"].shape and np.all(np.isfinite(r0["lnF"]))


def test_pit_mutants_are_caught():
    cases = {
        "me1u_stats_whole_sample": ([("M.stats_of(I, fitsel) if var == \"ME1u\"", "M.stats_of(I, np.arange(len(I.d))) if var == \"ME1u\"")], "ME1u"),
        "final_stats_from_days": ([("VD = view(I, Y, days, P, var)", "VD = view(I, Y, days, days, var)")], "ME1u"),
        "pool_closed_plus_one": ([("D = I.d[a]\n    P = YA.closed_pool(I.tp, I.d, D)", "D = I.d[a + 1]\n    P = YA.closed_pool(I.tp, I.d, D)"), (GUARD_FM, "if False:")], "ME1"),
    }
    for name, (pairs, var) in cases.items():
        Wm = H.mutant_multi("wme_walk", pairs, "pit_" + name)
        r0, r1 = pit_pair(Wm, var)
        assert r0["theta"].tobytes() != r1["theta"].tobytes() or r0["lnF"][0] != r1["lnF"][0], "мутант %s не пойман PIT-проверкой" % name


# ---------- assemble ----------

def _parts(var):
    return [(A_LAST, B_LAST, honest(var))]


def chk_assemble(Wm):
    r = honest("ME1")
    # exp(log F) == F побитно на этой платформе (на реальных данных — не всегда): разводим ln F_RCK и ln F⁰ на 1e-9, чтобы «копия байтов» отличалась от exp(ln F)
    I2 = SimpleNamespace(**vars(I))
    I2.lnf_rck = I.lnf_rck + 1e-9
    df = Wm.assemble(I2, Y, "ME1", _parts("ME1"))
    sl = slice(A_LAST, B_LAST)
    assert len(df) == len(I.d) and (df["rv"].to_numpy() == Y).all()
    assert np.array_equal(df["F"].to_numpy()[sl], np.exp(r["lnF"])) and not df["theta0"].to_numpy()[sl].any()
    pre = np.ones(len(I.d), bool)
    pre[sl] = False
    assert df["F"].to_numpy()[pre].tobytes() == I.F0[pre].tobytes(), "строки θ = 0 / до включения ≠ S-RCK побитно"
    assert (pd.DatetimeIndex(df["refit"][sl]) == I.d[A_LAST]).all() and (df["max_tplus_train"][sl] <= df["refit"][sl]).all(), "refit ≠ D или max t⁺ обучения > D"
    assert (df["origin"] == pd.DatetimeIndex(I.d) + pd.Timedelta(hours=18, minutes=40)).all(), "origin ≠ d 18:40"
    assert np.allclose(df["dlnF"].to_numpy(), np.log(df["F"].to_numpy()) - I.lnf_rck) and (df["t_plus"].to_numpy() == I.tp).all()
    assert df["active"].to_numpy()[sl].all() and not df["active"].to_numpy()[:A_LAST].any()
    assert (df["n_train"].to_numpy()[sl] == r["n_train"]).all() and np.isfinite(df["lam"].to_numpy()[sl]).all()
    assert [c for c in df.columns if c.startswith("w_")] == ["w_l1", "w_l2", "w_l3"] and "G_l3_b3" in df.columns and "code_sha256" in df.columns


def test_assemble_honest():
    chk_assemble(W)


def test_assemble_mutants_are_caught():
    cases = {
        "theta0_rows_not_copied": ("F = np.where(c[\"theta0\"], I.F0, np.exp(c[\"lnF\"]))", "F = np.exp(c[\"lnF\"])"),
        "refit_last_day": ("c[\"refit\"][a:b], c[\"max_tp\"][a:b], w[a:b], G[a:b], th[a:b] = I.d[a],", "c[\"refit\"][a:b], c[\"max_tp\"][a:b], w[a:b], G[a:b], th[a:b] = I.d[b - 1],"),
        "origin_wrong": ("hours=18, minutes=40", "hours=18, minutes=0"),
        "max_tp_future": ("r[\"max_tp\"], np.asarray(r[\"w\"], float)", "I.tp[b - 1], np.asarray(r[\"w\"], float)"),
    }
    for name, (old, new) in cases.items():
        Wm = H.mutant("wme_walk", old, new, "asm_" + name)
        try:
            chk_assemble(Wm)
        except AssertionError:
            continue
        pytest.fail("мутант %s не пойман" % name)


# ---------- run: только под реестром; check: только читает ----------

class Boom(Exception):
    pass


def _boom(*a, **k):
    raise Boom("данные прочитаны до реестра")


def _run_gate(Wm, tmp_path, monkeypatch, var="me1"):
    seen = []
    monkeypatch.setattr(Wm.REG, "require", lambda team, cfg, *a: seen.append((team, cfg)) or (_ for _ in ()).throw(SystemExit("нет в реестре")))
    monkeypatch.setattr(Wm.MD, "load", _boom)
    monkeypatch.setattr(Wm.MD, "target", _boom)
    monkeypatch.setattr(Wm, "OUT", tmp_path)
    with pytest.raises(SystemExit, match="нет в реестре"):
        Wm.run(var)
    return seen


def test_run_requires_registry_before_data(tmp_path, monkeypatch):
    for var, vid in (("me1", "W12-ME1"), ("me1a", "W12-ME1a"), ("me1u", "W12-ME1u")):
        assert _run_gate(W, tmp_path, monkeypatch, var) == [("ME", vid)]
    assert _run_gate(W, tmp_path, monkeypatch, "zzz") == [("ME", "?")], "неизвестный вариант — отказ реестра"


@pytest.mark.parametrize("name,old,new", [
    ("no_require", "REG.require(\"ME\", VARS[var][0] if var in VARS else \"?\")", "pass"),
    ("wrong_team", "REG.require(\"ME\",", "REG.require(\"AG\","),
])
def test_run_gate_mutants_are_caught(name, old, new, tmp_path, monkeypatch):
    Wm = H.mutant("wme_walk", old, new, "run_" + name)
    with pytest.raises((AssertionError, Boom, KeyError)):
        assert _run_gate(Wm, tmp_path, monkeypatch) == [("ME", "W12-ME1")]


def test_run_load_before_require_is_caught(tmp_path, monkeypatch):
    src = "REG.require(\"ME\", VARS[var][0] if var in VARS else \"?\")     # реестр до прогона — до чтения данных\n    vid, arch = VARS[var]\n    f = OUT / (vid + \".parquet\")"
    new = "MD.load()\n    REG.require(\"ME\", VARS[var][0] if var in VARS else \"?\")\n    vid, arch = VARS[var]\n    f = OUT / (vid + \".parquet\")"
    Wm = H.mutant("wme_walk", src, new, "run_load_first")
    with pytest.raises(Boom):
        _run_gate(Wm, tmp_path, monkeypatch)


def _patch_run(Wm, monkeypatch, tmp_path, require_ok=True):
    monkeypatch.setattr(Wm.REG, "require", lambda *a, **k: None)
    monkeypatch.setattr(Wm.MD, "load", lambda *a, **k: I)
    monkeypatch.setattr(Wm.MD, "target", lambda *a, **k: Y)
    monkeypatch.setattr(Wm, "OUT", tmp_path)
    orig = Wm.walk
    monkeypatch.setattr(Wm, "walk", lambda I_, Y_, var, positions=None, verbose=False: [(A_LAST, B_LAST, honest(var))])
    return orig


def test_run_writes_once_atomically_and_refuses_repeat(tmp_path, monkeypatch):
    _patch_run(W, monkeypatch, tmp_path)
    df = W.run("me1")
    f = tmp_path / "W12-ME1.parquet"
    assert f.exists() and not list((tmp_path / "_part").glob("*")), "нет файла или остался временный"
    assert pd.read_parquet(f)["F"].to_numpy().tobytes() == df["F"].to_numpy().tobytes()
    before = f.read_bytes()
    with pytest.raises(SystemExit, match="повторная запись отказана"):
        W.run("me1")
    assert f.read_bytes() == before, "повторный запуск изменил файл"


def test_run_overwrite_mutants_are_caught(tmp_path, monkeypatch):
    nan_df = lambda I_, Y_, var, parts: pd.DataFrame(dict(F=np.full(3, np.nan), refit=pd.to_datetime(["2020-01-01"] * 3), active=[False] * 3, theta0=[True] * 3, fail=[False] * 3))
    f = tmp_path / "W12-ME1.parquet"
    # честный: нефинитный ряд не пишется
    _patch_run(W, monkeypatch, tmp_path)
    monkeypatch.setattr(W, "assemble", nan_df)
    with pytest.raises(SystemExit, match="не конечен"):
        W.run("me1")
    assert not f.exists()
    for name, (old, new) in {"overwrite_allowed": ("if f.exists():", "if False:"),
                             "nonfinite_written": ("if not (np.isfinite(df[\"F\"]).all() and (df[\"F\"] > 0).all()):", "if False:")}.items():
        Wm = H.mutant("wme_walk", old, new, "run_" + name)
        _patch_run(Wm, monkeypatch, tmp_path)
        if name == "overwrite_allowed":
            f.write_bytes(b"old")
            Wm.run("me1")
            assert f.read_bytes() != b"old", "мутант перезаписывает существующий выход (честный отказывает — тест выше)"
        else:
            monkeypatch.setattr(Wm, "assemble", nan_df)
            Wm.run("me1")
            assert f.exists(), "мутант записывает нефинитный ряд (честный отказывает)"
        f.unlink(missing_ok=True)


def _snap(d):
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(Path(d).rglob("*")) if p.is_file()}


@pytest.fixture()
def check_env(tmp_path, monkeypatch):
    _patch_run(W, monkeypatch, tmp_path)
    return tmp_path


def test_check_reads_only_and_passes_on_null_world(check_env, monkeypatch):
    before = _snap(check_env)
    assert W.check() == []
    assert _snap(check_env) == before and not before, "--check создал/изменил файлы"
    assert W.main(["--check"]) == 0 and not _snap(check_env)


def test_check_catches_nonfinite_forecast(check_env, monkeypatch):
    bad = dict(honest("ME1"))
    bad["lnF"] = np.full_like(bad["lnF"], np.nan)
    monkeypatch.setattr(W, "walk", lambda I_, Y_, var, positions=None, verbose=False: [(A_LAST, B_LAST, bad if var == "ME1" else honest(var))])
    assert any("W12-ME1:" in b and "не конечен" in b for b in W.check()), "нефинитный F не замечен"


def _save_all(d):
    for v, (vid, arch) in W.VARS.items():
        W.assemble(I, Y, arch, _parts(arch)).to_parquet(d / (vid + ".parquet"), index=False)


def test_check_with_saved_series_is_read_only(check_env):
    _save_all(check_env)
    before = _snap(check_env)
    W.check()
    assert _snap(check_env) == before, "--check изменил записанные ряды"


def test_check_identical_saved_series_gives_no_alarm(check_env):
    """Дефект исправлен: object-колонка `code_sha256` сравнивается значениями, не байтами указателей; записанный ряд = повторному проходу."""
    _save_all(check_env)
    assert W.check() == []


_OBJ_OLD = "return len(x) == len(y) and all(type(p) is type(q) and p == q for p, q in zip(x, y))"


def _save_all_by(Wm, d):
    for v, (vid, arch) in Wm.VARS.items():
        Wm.assemble(I, Y, arch, _parts(arch)).to_parquet(d / (vid + ".parquet"), index=False)


def _chk_object_columns(Wm, d, monkeypatch):
    """Свойства сравнения object-колонок в `check()`: идентичный записанный ряд — без замечаний; подмена значения `code_sha256` — замечание с именем ряда."""
    _patch_run(Wm, monkeypatch, d)
    _save_all_by(Wm, d)
    assert Wm.check() == [], "ложный сигнал на идентичном записанном ряду"
    f = d / "W12-ME1.parquet"
    df = pd.read_parquet(f)
    assert df["code_sha256"].dtype == object or df["code_sha256"].to_numpy().dtype.kind in "OU"
    df["code_sha256"] = "0" * 64
    df.to_parquet(f, index=False)
    assert any("W12-ME1:" in b for b in Wm.check()), "подмена значения в object-колонке не замечена"


def test_check_object_columns_honest(check_env, monkeypatch):
    _chk_object_columns(W, check_env, monkeypatch)


@pytest.mark.parametrize("tag,new", [
    ("chk_obj_tobytes", "return x.tobytes() == y.tobytes()"),
    ("chk_obj_always_same", "return True"),
])
def test_check_object_column_mutants_are_caught(tag, new, check_env, monkeypatch):
    Wm = H.mutant("wme_walk", _OBJ_OLD, new, tag)
    with pytest.raises(AssertionError):
        _chk_object_columns(Wm, check_env, monkeypatch)


def test_check_saved_branch_alarms_on_tampered_column_bytes(check_env):
    """Подмена не-F колонки замечена: сообщение называет ряд."""
    _save_all(check_env)
    df = pd.read_parquet(check_env / "W12-ME1.parquet")
    df["lam"] = df["lam"] + 1e-3
    df.to_parquet(check_env / "W12-ME1.parquet", index=False)
    assert any("W12-ME1:" in b for b in W.check())


def test_check_mutants_are_caught(check_env, monkeypatch):
    # (1) --check пишет файл
    Wm = H.mutant("wme_walk", "z = df[\"theta0\"].to_numpy()", "df.to_parquet(OUT / 'x.parquet'); z = df[\"theta0\"].to_numpy()", "chk_writes")
    _patch_run(Wm, monkeypatch, check_env)
    Wm.check()
    assert _snap(check_env), "мутант должен был записать файл (иначе тест слеп)"
    for p in check_env.glob("*"):
        p.unlink()
    # честный check в той же ветке ничего не пишет
    W.check()
    assert not _snap(check_env), "честный --check создал файл"
