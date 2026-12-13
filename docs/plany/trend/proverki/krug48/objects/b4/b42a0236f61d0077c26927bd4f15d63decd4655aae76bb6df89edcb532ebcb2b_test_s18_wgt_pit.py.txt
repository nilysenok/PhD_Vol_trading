"""W13-GT, тестировщик: PIT пути выпуска (гейт P3, класс № 194: d* = D). Боевой `pass_` на синтетике: порча Y пар с t⁺ > D и B, C, s, κ, on, η, α дней > D не меняет π, π₀, π₁, X, F, F_issued, step, n_new дней ≤ D
и g пар с t⁺ ≤ D побитно; порча видна позже (тест не пустой); пара с t⁺ = D входит в день D. Мутанты: «закрыто + 1» (доступность = d_j), «будущий κ», «будущая Y» (сдвиг Y на +1). Seeds — 93400–93499."""
import numpy as np
import pytest

import s18_wgt_helpers as H

K = H.K
KEYS = ("pi", "pi0", "pi1", "X", "F", "F_issued", "step", "n_new")


def _corrupt(m, D):
    late, after = m["tp"] > D, m["d"] > D
    w = np.where
    return dict(Y=w(late, m["Y"] * 7.0, m["Y"]), B=w(after, m["B"] * 1.7, m["B"]), C=w(after, m["C"] * 0.6, m["C"]), s=w(after, 1 - m["s"], m["s"]), kappa=w(after, m["kappa"] + 0.3, m["kappa"]),
                on=w(after, ~m["on"], m["on"]), eta=w(after, m["eta"] * 3, m["eta"]), a0=w(after, 0.05, m["a0"]), a1=w(after, 0.05, m["a1"]))


def _positions(m):
    tpset = set(m["tp"].tolist())
    close = next(p for p in range(30, len(m["d"]) - 5) if m["d"][p].tolist() in tpset and m["tp"][p - 1] == m["d"][p])
    return (15, 38, close)


@pytest.mark.parametrize("seed", [93450, 93451])
def test_corrupting_after_D_does_not_change_the_past_bitwise(seed):
    m = H.mini(n=80, seed=seed)
    base = H.call(K, m)
    for p in _positions(m):
        D = m["d"][p]
        o = H.call(K, m, **_corrupt(m, D))
        le, closed = m["d"] <= D, m["tp"] <= D
        for k in KEYS:
            assert (base[k][le] == o[k][le]).all() or np.array_equal(base[k][le], o[k][le], equal_nan=True), (seed, p, k)
        assert np.array_equal(base["g"][closed], o["g"][closed], equal_nan=True), (seed, p)
        assert not np.array_equal(base["pi"][~le], o["pi"][~le]) and not np.array_equal(base["F"][~le], o["F"][~le]), "порча не видна после D — тест пуст"


def test_pair_with_t_plus_equal_D_is_used_on_day_D_and_not_before():
    m = H.mini(n=80, seed=93452)
    p = _positions(m)[2]
    D = m["d"][p]
    j = int(np.flatnonzero(m["tp"] == D)[0])
    base = H.call(K, m)
    for shift, same in ((1.0, True), (3.0, False)):
        Y = m["Y"].copy()
        Y[j] *= 1.0 if same else shift
        o = H.call(K, m, Y=Y)
        before, at = m["d"] < D, m["d"] == D
        assert (o["pi"][before] == base["pi"][before]).all()
        assert same == bool((o["pi0"][at] == base["pi0"][at]).all() and (o["pi1"][at] == base["pi1"][at]).all()), "пара t⁺ = D входит в день D (t⁺ ≤ d), но не раньше"


def test_future_target_of_open_pairs_never_enters_g():
    m = H.mini(n=80, seed=93453)
    base = H.call(K, m)
    D = m["d"][40]
    o = H.call(K, m, Y=np.where(m["tp"] > D, np.nan_to_num(m["Y"]) * 1e3, m["Y"]))
    open_ = m["tp"] > D
    assert np.isnan(base["g"][m["tp"] > m["d"][-1]]).all()
    assert (o["g"][~open_] == base["g"][~open_]).all()
    assert (o["pi"][m["d"] <= D] == base["pi"][m["d"] <= D]).all()


def test_pit_via_synthetic_control_pipeline_future_y_does_not_change_past():
    """Полный путь: Y порождён миром (а); контроль `S.ctrl` и GT на (Y, …); порча Y пар t⁺ > D дней > D не меняет η, α, κ, π, F GT дней ≤ D."""
    i = H.inp()
    m = H.S.make("a", i, 2, 93454)
    D = i["d"][900]
    Y2 = np.where(i["tp"] > D, m["Y"] * 5.0, m["Y"])
    out = []
    for Y in (m["Y"], Y2):
        c = H.S.ctrl(Y, m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], i["gap"])
        o = K.pass_(Y, m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"], "g")
        out.append((c, o))
    le = i["d"] <= D
    (c1, o1), (c2, o2) = out
    for k in ("eta", "a0", "a1", "kappa"):
        assert np.array_equal(c1[k][le], c2[k][le], equal_nan=True), k
    for k in ("pi", "F", "pi0", "pi1"):
        assert (o1[k][le] == o2[k][le]).all(), k
    assert not (o1["F"][~le] == o2["F"][~le]).all()


def test_mutation_closed_plus_one_is_caught_by_the_same_checks(monkeypatch):
    """Мутант в тесте: доступность пары = дата её собственного выпуска (d_j) — пара входит до t⁺; честная проверка ловит (отказ j ≥ i или различие после порчи)."""
    from models_v2.s15 import de_e1_state as E1
    m = H.mini(n=80, seed=93455)
    monkeypatch.setattr(E1, "closed_date", lambda tp, d: np.asarray(d))
    with pytest.raises(SystemExit):
        H.call(K, m)
    early = lambda tp, d: np.asarray(d)[np.clip(np.searchsorted(np.asarray(d), np.asarray(tp), side="left") - 1, 0, len(d) - 1)]
    monkeypatch.setattr(E1, "closed_date", early)
    D = m["d"][40]
    try:
        o = H.call(K, m, **_corrupt(m, D))
        b = H.call(K, m)
        caught = not (o["pi"][m["d"] <= D] == b["pi"][m["d"] <= D]).all()
    except SystemExit:
        caught = True
    assert caught


def test_mutation_future_kappa_is_visible_to_the_corruption_check():
    """Мутант в тесте: F дня i с κ дня i+1 — порча κ дней > D меняет F дня D ⇒ честная проверка (сравнение до D включительно) это бы поймала."""
    m = H.mini(n=80, seed=93456)
    D = m["d"][40]
    base = H.call(K, m)
    bad = _corrupt(m, D)
    mut = lambda mm: K.issue(mm["B"], mm["C"], base["pi"], np.roll(mm["kappa"], -1), np.roll(mm["on"], -1))[1]
    le = m["d"] <= D
    assert not (mut(m)[le] == mut(dict(m, **bad))[le]).all()
    assert (H.call(K, m, **bad)["F"][le] == base["F"][le]).all()


def test_mutation_future_y_in_signal_is_visible():
    """Мутант в тесте: сигнал пары j по Y_{j+1}: порча Y пар t⁺ > D меняет π дней ≤ D."""
    m = H.mini(n=80, seed=93457)
    D = m["d"][40]
    ref = lambda mm: H.ref_chain(np.roll(mm["Y"], -1), mm["B"], mm["C"], mm["s"], mm["d"], mm["tp"], mm["kappa"], mm["on"], mm["eta"], mm["a0"], mm["a1"])["pi"]
    mc = dict(m, **_corrupt(m, D))
    le = m["d"] <= D
    assert not np.array_equal(ref(m)[le], ref(mc)[le])
