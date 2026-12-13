"""AB, Т-Б (не автор): сторож seeds допуска (`AB/SEEDS.md`): миры, `evaluate`, `work`, `syn` отказывают для 50100…50199 без `admit=True` ДО генерации (ловушки на `gen` / `xi_of`); границы 50099 / 50200 проходят;
режимы `--smoke`, `--lock-test` отказывают для seeds вне 49800…49899; диапазоны разработки, тестов (49900…49999) и допуска не пересекаются. Seeds допуска тест не генерирует: проход с флагом проверяется только чистой `guard`.
Мутанты — копии `dab_syn`: сторож снят; границы диапазона сдвинуты; `world` минует сторож. Реальная rv не читается."""
from __future__ import annotations

import numpy as np
import pytest

import s18_dab_syn_helpers as S
from models_v2.s18 import dab_syn as SY
from models_v2.s18 import dab_syn_chk as CK
from models_v2.s18 import dab_syn_pre as PR

guard = S.guard
ADM_EDGE = (50100, 50101, 50150, 50189, 50198, 50199)


class Bomb(AssertionError):
    pass


def _trap(M):
    """Подмена `gen` / `xi_of` ловушками: если сторож пропустил seed допуска, до генерации «дойдёт» AssertionError-ловушка или фиктивный мир (мутант возвращает значение)."""
    old = (M.gen, M.xi_of)
    M.xi_of = lambda seed, n=S.N_D: np.zeros(n)
    M.gen = lambda D, xi, a=0.0, b=0.0, c=0.0: dict(Y=np.ones(3), mu=np.ones(3), lab=np.zeros(3, bool), RG=np.ones(3))
    return old


def scen_guard(M) -> None:
    D, old = S.frame(), _trap(M)
    try:
        for s in ADM_EDGE:
            assert S.refused(lambda: M.guard(s)), "guard(%d) без admit не отказан" % s
            M.guard(s, admit=True)                                   # чистая функция: с флагом проходит
            for kind in S.KINDS:
                assert S.refused(lambda: M.world(D, kind, s)), "world(%s, %d) без admit не отказан" % (kind, s)
            assert S.refused(lambda: M.evaluate(D, "w0", s)), "evaluate без admit не отказан (seed %d)" % s
        for s in (49800, 49899, 49900, 49999, 50099, 50200, 50299):
            M.guard(s)
            assert M.world(D, "w0", s)[0].shape == (3,), "seed %d вне диапазона допуска отказан" % s
    finally:
        M.gen, M.xi_of = old


def test_guard_refuses_admit_seeds_before_generation_and_passes_boundaries():
    scen_guard(SY)


@pytest.mark.parametrize("tag, pairs", [
    ("guard_removed", [("    if SEEDS_ADMIT[0] <= int(seed) <= SEEDS_ADMIT[1] and not admit:", "    if False:")]),
    ("guard_ignores_flag", [("and not admit:", ":")]),
    ("range_low_edge_shifted", [("(50100, 50199), (1, 4)", "(50101, 50199), (1, 4)")]),
    ("range_high_edge_shifted", [("(50100, 50199), (1, 4)", "(50100, 50198), (1, 4)")]),
    ("world_without_guard", [("    guard(seed, admit)\n    if kind not in KINDS:", "    if kind not in KINDS:")]),
    ("range_too_wide", [("(50100, 50199), (1, 4)", "(50100, 50200), (1, 4)")]),
])
def test_guard_mutants_caught(tag, pairs):
    """Мутант «seed допуска без флага» (и сдвиг границ) ловится."""
    S.caught(scen_guard, pairs, "seed_" + tag)


def test_work_and_syn_turn_admit_seed_into_error_not_generation(monkeypatch):
    """`work` возвращает запись с `error` (а не мир), `syn` — провал «отказ …» без расчёта; ловушка на генерацию не срабатывает."""
    monkeypatch.setattr(SY, "gen", lambda *a, **k: (_ for _ in ()).throw(Bomb("генерация дошла")))
    monkeypatch.setattr(SY, "xi_of", lambda *a, **k: (_ for _ in ()).throw(Bomb("ξ дошла")))
    r = SY.work(("wab", 50150, False, False))
    assert "error" in r and r["seed"] == 50150 and "50100…50199" in r["error"]
    r2, keep = SY.work(("w0", 50100, False, True))
    assert "error" in r2 and keep is None
    bad, res = SY.syn(dict(w0=(50100,), wab=(50199,)), admit=False, procs=1)
    assert len(bad) == 2 and all(x.startswith("отказ") for x in bad) and res["refused"]["w0"] == [50100] and res["refused"]["wab"] == [50199]


def test_dev_modes_refuse_seeds_outside_dev_range(monkeypatch):
    """`--smoke` и `--lock-test` отказывают до расчёта, если в конфигурации seed вне 49800…49899; `_cfg_bad` называет нарушение."""
    assert PR._cfg_bad({"w0": (50100,)}, 49800, 49899, "x") and PR._cfg_bad({"w0": (49900,)}, 49800, 49899, "x") and PR._cfg_bad({"w0": (49799,)}, 49800, 49899, "x")
    assert PR._cfg_bad({"w0": (49850,)}, 49800, 49899, "x") == [] and PR._cfg_bad({"w0": (50100,)}, 50100, 50199, "admit") == []
    for mode in ("--smoke", "--lock-test"):
        key = "smoke" if mode == "--smoke" else "lock"
        monkeypatch.setitem(PR.CFG, key, dict(w0=(50100,)))
        with pytest.raises(SystemExit):
            CK.main([mode])


def test_seed_ranges_are_disjoint_and_declared():
    dev = [s for nm in ("smoke", "lock") for v in PR.CFG[nm].values() for s in v] + list(PR.PRE.values())
    adm = [s for v in PR.CFG["admit"].values() for s in v]
    mine = list(S.SEEDS.values()) + [49920, 49930]
    assert all(49800 <= s <= 49899 for s in dev) and all(50100 <= s <= 50199 for s in adm) and len(adm) == len(set(adm)) == 90
    assert all(49900 <= s <= 49999 for s in mine) and not set(mine) & (set(dev) | set(adm)), "seeds тестов пересекаются с разработкой или допуском"
    assert len(dev) == len(set(dev)) and PR.PROCS <= 6
