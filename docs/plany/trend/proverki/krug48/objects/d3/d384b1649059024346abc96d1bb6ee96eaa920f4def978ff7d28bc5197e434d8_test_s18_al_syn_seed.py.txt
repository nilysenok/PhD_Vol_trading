"""AL-SYN-T, тестировщик: сиды проверочного набора, AL-M4 (S_AL_SPEC разд. 5.3; GATES_AL Y.G1).
Проверочный Z — `al_world.z_of("valid", r)`, r < 96 (наибольшее R из сетки Н.3): не совпадает по ЗНАЧЕНИЯМ шума ни с настроечным набором, ни с сериями К2/AMD [20261113, 268, r], TA [20261114, 269, r] (+ 998),
пробой TA 9000 + r, IV [20261113, r]; E Z = 1; повторы различны между собой; сид — ровно [20261114, 270, 2, r], «один вызов шума на повтор». Мутанты AL-M4 (подмена `al_world.SEEDS["valid"]`):
как настроечный, как К2/AMD, как TA — детектор `collisions` независим от кода автора (сравнение массивов, не кортежей) и обязан их ловить, а честный набор — нет (контроль силы, № 184).
Реальная RV не читается, ничего не пишется."""
import numpy as np
import pytest

import test_s18_al_h as H
import test_s18_al_syn_h as SH


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    SH.reset()


def zfun():
    W = H.real("world")
    return lambda r: W.z_of("valid", r)


def test_valid_set_does_not_collide_with_any_forbidden_series():
    assert SH.collisions(zfun(), 96) == []


def test_valid_seed_is_exactly_20261114_270_2_r_and_one_noise_call_per_repeat(monkeypatch):
    W = H.real("world")
    seen = []
    orig = W.IS.noise

    def spy(rng, n, kind="cal"):
        bg = rng.bit_generator
        seen.append([int(v) for v in (getattr(bg, "seed_seq", None) or bg._seed_seq).entropy])
        return orig(rng, n, kind)
    monkeypatch.setattr(W.IS, "noise", spy)
    for r in (0, 5, 95):
        W.z_of("valid", r)
    W.y_of("int", "valid", 7)
    assert seen == [[20261114, 270, 2, 0], [20261114, 270, 2, 5], [20261114, 270, 2, 95], [20261114, 270, 2, 7]]


def test_valid_repeats_differ_and_mean_is_one():
    z = [zfun()(r) for r in range(12)]
    assert all(not np.array_equal(z[i], z[j]) for i in range(12) for j in range(i))
    assert abs(float(np.mean([x.mean() for x in z])) - 1.0) < 0.01
    assert all((x > 0).all() and len(x) == 2198 for x in z)


@pytest.mark.parametrize("seed", [(20261114, 270, 1), (20261113, 268), (20261114, 269)])
def test_mutation_m4_valid_seed_equal_to_forbidden_series_is_caught(monkeypatch, seed):
    W = H.real("world")
    monkeypatch.setitem(W.SEEDS, "valid", seed)
    got = SH.collisions(zfun(), 33)
    assert got, "AL-M4: проверочный набор %r совпал с запрещённой серией, а детектор молчит" % (seed,)


def test_control_of_strength_detector_distinguishes_tune_from_valid():
    W = H.real("world")
    zt, zv = W.z_of("tune", 3), W.z_of("valid", 3)
    assert not np.array_equal(zt, zv)
    assert SH.collisions(lambda r: W.z_of("tune", r), 16), "детектор не видит самого настроечного набора — слепой"
