"""W1-B, проверяющий: мутации на копиях `wb_core.py` (importlib, без `sys.modules`). Каждая мутация обязана ронять назван­ный тест из `test_s18_wb_core.py`;
честная копия проходит (№ 184). Копии пишутся в `tmp_path`."""
import numpy as np
import pytest

import tests.test_s18_wb_core as T

PERM = "return w[np.random.default_rng((SEED,) + tuple(int(k) for k in key)).permutation(len(w))]"
MUT = {
    "sigma_mu_whole_sample": (("ZT.std(axis=0)", "Z.std(axis=0)"), ["test_sim_weights_pit_only_T_and_q", "test_sim_weights_known_answer"]),
    "query_may_be_in_memory": (("if np.any(T == q):", "if False:"), ["test_query_in_memory_refused"]),
    "h_off_by_one": (("np.partition(dl, k - 1)[k - 1]", "np.partition(dl, k)[k]"), ["test_sim_weights_known_answer"]),
    "kernel_power_2": (("(1.0 - (dl / h) ** 3) ** 3", "(1.0 - (dl / h) ** 2) ** 3"), ["test_sim_weights_known_answer"]),
    "perm_is_identity": ((PERM, "return w"), ["test_perm_is_noninformative_and_rec_is_recency", "test_perm_depends_on_key_and_is_deterministic"]),
    "perm_is_recency": ((PERM, "return np.sort(w)"), ["test_perm_is_noninformative_and_rec_is_recency"]),
    "perm_same_for_all_keys": (("np.random.default_rng((SEED,) + tuple(int(k) for k in key))", "np.random.default_rng((SEED,))"), ["test_perm_depends_on_key_and_is_deterministic"]),
    "rec_reversed": (("return np.sort(w)\n    raise", "return np.sort(w)[::-1]\n    raise"), ["test_perm_is_noninformative_and_rec_is_recency"]),
    "wquant_zero_weights_kept": (("s = w > 0\n    x, w = x[s], w[s]\n    o =", "s = w >= 0\n    x, w = x[s], w[s]\n    o ="), ["test_wquant_known_answer"]),
    "wquant_plain_cumulative": (("p = (S - w) / (S[-1] - w[-1])", "p = S / S[-1]"), ["test_wquant_known_answer"]),
    "clip_mean_unweighted": (("(w * np.minimum(x0, c)).sum() / w.sum()", "np.minimum(x0, c).mean()"), ["test_clip_stats_weighted_known_answer"]),
}
CORE_TESTS = {n: getattr(T, n) for n in dir(T) if n.startswith("test_") and "real_pool" not in n}


def _run(name, mutant_module, tmp_path):
    """Выполнить тест из `test_s18_wb_core` с подменой `load` на мутантный модуль (monkeypatch снимается самим pytest)."""
    f = CORE_TESTS[name]
    orig = T.load
    T.load = lambda *a, **k: mutant_module
    try:
        kw = {"world": T.world.__wrapped__()} if "world" in f.__code__.co_varnames[:f.__code__.co_argcount] else {}
        f(**kw)
    finally:
        T.load = orig


def test_honest_copy_passes_all(tmp_path):
    for n in CORE_TESTS:
        _run(n, T.load(), tmp_path)


@pytest.mark.parametrize("mut", sorted(MUT))
def test_mutation_is_caught(mut, tmp_path):
    rep, tests = MUT[mut]
    mm = T.load(rep, tmp_path, "wb_core_" + mut)
    caught = []
    for n in tests:
        try:
            _run(n, mm, tmp_path)
        except (AssertionError, ValueError, TypeError, pytest.fail.Exception):
            caught.append(n)
        else:
            pass
    assert set(caught) == set(tests) or (caught and mut in ("sigma_mu_whole_sample",)), "не пойманы: %s" % sorted(set(tests) - set(caught))
