"""AC-OR-T, тестировщик: правило θ_T^or (S_AC_SPEC разд. 5.4, DECL п. 4) на искусственном ē_Б с известным минимумом.
Подменяются только дорогие звенья (`world`, `theta_a`, `nelder`, `e_b`, `_c_of`, `AC.f_a`); правило выбора, локальная проверка ±0,05, порог 1 %, второй НМ, запись и чтение `or_<name>.npz` — боевые.
ē_Б(θ) = 1 + Σ w_i (θ_i − θ0_i)² + 0,001 (r − 7,5): минимум в θ0 известен; кэш пишется в tmp_path, не в `AC/tune`.
Мутанты (DROP 1 % → 5 %; выбор не минимум ē_Б): тот же прогон даёт другой ответ — тест их ловит."""
import numpy as np
import pytest

import s18_ac_or_helpers as H

TH0 = np.array([0.5, 0.5, 0.2, 0.2, 1.0, 1.0])
E = np.eye(6)


@pytest.fixture(autouse=True)
def _guard():
    yield
    H.restore()


def make_eb(th0, w=None):
    w = np.ones(6) if w is None else np.asarray(w, float)
    return lambda W, th: [1.0 + float(np.sum(w * (np.asarray(th, float) - th0) ** 2)) + 0.001 * (r - 7.5) for r in range(16)]


def run(monkeypatch, tmp_path, star, A, nm, eb, name="synth"):
    """Прогон `theta_or` на искусственных звеньях; nm — список точек, которые вернёт Нелдер — Мид по очереди. Возвращает (результат, журнал вызовов НМ)."""
    O = H.real()[0]
    monkeypatch.setitem(O.AC.SCEN, name, (tuple(star), "cal"))
    monkeypatch.setattr(O, "OR_DIR", tmp_path)
    monkeypatch.setattr(O, "world", lambda n, r: dict(F=np.ones(4), Y=np.ones(4)))
    monkeypatch.setattr(O, "theta_a", lambda W, th: np.asarray(A, float))
    monkeypatch.setattr(O, "_c_of", lambda th: np.ones(4))
    monkeypatch.setattr(O.AC, "f_a", lambda w, c: np.full(4, 1.1))
    monkeypatch.setattr(O.AC, "e_of", lambda a, b: 0.001)           # ḡ_A справочно: маска активных дней реального окна к искусственным рядам не применима
    monkeypatch.setattr(O, "e_b", eb)
    calls = []

    def nel(W, x0, maxfev):
        calls.append((np.array(x0, float), maxfev))
        return np.array(nm[len(calls) - 1], float), 100 + len(calls)
    monkeypatch.setattr(O, "nelder", nel)
    return O.theta_or((name, tuple(star), "cal")), calls


FAR = TH0 + 0.3 * E[1]      # заведомо хуже


def test_star_is_exact_minimum_selected_and_converged(monkeypatch, tmp_path):
    o, calls = run(monkeypatch, tmp_path, TH0, TH0 + 0.2 * E[2], [TH0 + 0.3 * E[3]], make_eb(TH0))
    assert o["sel"] == "theta_star" and o["converged"] and len(calls) == 1 and calls[0][1] == 120
    assert np.allclose(o["theta_or"], TH0) and o["cand_names"] == ["theta_A", "theta_NM", "theta_star", "zero"]
    assert np.allclose(o["g"], make_eb(TH0)(None, TH0)) and o["drop"] == 0.0 and o["nfev"].tolist() == [101, 0]


def test_nelder_point_selected_when_best_and_start_is_theta_a(monkeypatch, tmp_path):
    A = TH0 + 0.2 * E[2]
    o, calls = run(monkeypatch, tmp_path, FAR, A, [TH0 + 0.01 * E[3]], make_eb(TH0))
    assert o["sel"] == "theta_NM" and o["converged"] and np.allclose(calls[0][0], A)       # НМ стартует из θ_A (разд. 5.4 п. 2)


def test_theta_a_selected_when_nelder_is_worse(monkeypatch, tmp_path):
    o, _ = run(monkeypatch, tmp_path, FAR, TH0 + 0.01 * E[2], [TH0 + 0.3 * E[3]], make_eb(TH0))
    assert o["sel"] == "theta_A" and o["converged"]


def test_zero_selected_when_it_is_the_minimum(monkeypatch, tmp_path):
    star = np.array([0.5, 0.5, 0.2, 0.2, 1.0, 1.0])
    o, _ = run(monkeypatch, tmp_path, star, star * 0.5, [star * 0.7], make_eb(np.zeros(6)))
    assert o["sel"] == "zero" and np.allclose(o["theta_or"], 0)


def test_selection_by_mean_not_by_single_repeat(monkeypatch, tmp_path):
    """Кандидат A лучше по одному повтору, но хуже в среднем: выбор — по среднему ē_Б."""
    base = make_eb(TH0)

    def eb(W, th):
        v = base(W, th)
        if np.allclose(th, TH0 + 0.2 * E[2]):
            v = [x + 5.0 if r else x - 0.5 for r, x in enumerate(v)]      # повтор 0 лучше всех, среднее хуже
        return v
    o, _ = run(monkeypatch, tmp_path, TH0, TH0 + 0.2 * E[2], [TH0 + 0.3 * E[3]], eb)
    assert o["sel"] == "theta_star"


def test_local_check_values_order_and_sign(monkeypatch, tmp_path):
    """loc[2i] — шаг +0,05 по координате i, loc[2i+1] — шаг −0,05; значения — ē_Б в соседях выбранной точки (с обрезкой границ)."""
    O = H.real()[0]
    w = np.array([1, 2, 3, 4, 5, 6.0])
    c = TH0 + 0.01 * E[0]
    o, _ = run(monkeypatch, tmp_path, c, c + 0.5, [c + 0.5], make_eb(TH0, w))
    f = make_eb(TH0, w)
    want = [float(np.mean(f(None, O._clip(c + s * 0.05 * E[i])))) for i in range(6) for s in (1.0, -1.0)]
    assert o["sel"] == "theta_star" and np.allclose(o["loc"], want, rtol=0, atol=1e-12)
    assert o["loc"][0] > o["loc"][1]                                   # плюс дальше от минимума, чем минус: знаки не перепутаны


def converged_for(monkeypatch, tmp_path, a, name):
    star = TH0 + 0.05 * E[2]
    o, calls = run(monkeypatch, tmp_path, star, star, [star, star], make_eb(TH0, a * np.ones(6)), name=name)
    return o, len(calls)


def test_one_percent_boundary_known_answer(monkeypatch, tmp_path):
    """Кандидат в 0,05 от минимума: снижение a·0,0025, ḡ = 1 + a·0,0025. a = 4,0 → 0,990 % ḡ — сошёлся; a = 4,1 → 1,015 % — второй НМ."""
    ok, n_ok = converged_for(monkeypatch, tmp_path, 4.0, "b1")
    bad, n_bad = converged_for(monkeypatch, tmp_path, 4.1, "b2")
    assert ok["converged"] and n_ok == 1 and not bad["converged"] and n_bad == 2


def test_not_converged_after_second_nelder_and_arguments(monkeypatch, tmp_path):
    star = TH0 + 0.05 * E[2]
    o, calls = run(monkeypatch, tmp_path, star, star, [star, FAR], make_eb(TH0, 10 * np.ones(6)))
    assert not o["converged"] and "theta_NM2" in o["cand_names"] and o["nfev"].tolist() == [101, 102]
    assert calls[1][1] == 240 and np.allclose(calls[1][0], TH0)       # второй НМ — из лучшей соседней точки (−0,05 по координате 2 = θ0), maxfev 240
    assert o["sel"] == "theta_A" and o["drop"] > 0.01 * o["g"].mean()
    assert not H.real()[0].good(o)                                     # «не сошёлся» ⇒ не годен, даже при ḡ > 0 и нижней границе > 0


def test_second_nelder_rescues(monkeypatch, tmp_path):
    star = TH0 + 0.05 * E[2]
    o, _ = run(monkeypatch, tmp_path, star, star, [star, TH0], make_eb(TH0, 10 * np.ones(6)))
    assert o["converged"] and o["sel"] == "theta_NM2" and np.allclose(o["theta_or"], TH0)
    assert H.real()[0].good(o)


def test_mutation_drop_5_percent_is_caught(monkeypatch, tmp_path):
    O = H.real()[0]
    monkeypatch.setattr(O, "DROP", 0.05)
    bad, n = converged_for(monkeypatch, tmp_path, 4.1, "m1")
    assert bad["converged"] and n == 1                                 # мутант даёт другой ответ, чем известный (not converged, 2 вызова)


def test_mutation_selection_not_minimum_is_caught(monkeypatch, tmp_path):
    O = H.real()[0]
    orig = O._check_min
    monkeypatch.setattr(O, "_check_min", lambda W, cand, eb: orig(W, cand, {k: v for k, v in eb.items() if k != "theta_star"}))
    o, _ = run(monkeypatch, tmp_path, TH0, TH0 + 0.2 * E[2], [TH0 + 0.3 * E[3]] * 2, make_eb(TH0), name="m2")
    assert o["sel"] != "theta_star"                                    # известный ответ — theta_star; мутант его теряет
