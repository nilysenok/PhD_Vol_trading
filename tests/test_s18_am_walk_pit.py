"""AM-SYN, тестировщик (Y.G2, Y.G3): PIT прохода боевым путём `am_walk.walk` и изоляция синтетики от реальной RV.
Мутации: AM-M6 («закрыто + 1» в пуле, c, m, блоках — класс № 164), AM-M15 (слои над реальной rv)."""
import numpy as np
import pytest

import test_s18_am_walk_h as H
from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import am_walk as AW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

Y = H.y_null(0)
ONE_DAY = H.one_day_months()
PICK = [ONE_DAY[0][0], ONE_DAY[len(ONE_DAY) // 2][0], ONE_DAY[-1][0]]
ONE = np.timedelta64(1, "D")
_clip0 = RL.clip_stats


@pytest.mark.parametrize("kind", H.KINDS)
def test_future_y_does_not_change_month_d_and_row_d(kind):
    assert len(ONE_DAY) >= 10 and all(H.pit_ok(kind, a, Y) for a in PICK)


@pytest.mark.parametrize("kind", H.KINDS)
def test_detector_is_not_blind_corrupting_closed_pairs_changes_month(kind):
    """Порча Y ЗАКРЫТЫХ пар обязана менять выпуск, иначе pit_ok проходит вхолостую."""
    a = PICK[1]
    y2 = Y.copy()
    y2[: a - 300] = y2[: a - 300] * 37.0 + 5.0
    base, bad = H.run(kind, Y, [a]), H.run(kind, y2, [a])
    assert not H.same(base.iloc[a:a + 1], bad.iloc[a:a + 1], H.coef_cols(base))


def mut_pool(tp, d, D):
    return np.flatnonzero(np.asarray(tp, "datetime64[ns]") <= np.datetime64(D) + ONE)


def mut_clip(orig):
    return lambda x0, T: orig(x0, np.append(np.asarray(T), np.asarray(T).max() + 1))


_blocks0 = RW.blocks


def mut_blocks(P, nb=3):
    P = np.asarray(P)
    out = _blocks0(P, nb)
    T, V = out[-1]
    return out[:-1] + [(T, np.append(V, P.max() + 1))]


@pytest.mark.parametrize("kind", ["AMT", "AMX", "AM", "AMP"])
def test_mutation_closed_plus_one_in_pool_is_caught(monkeypatch, kind):
    """AM-M6 (пул): пара с t⁺ = D + 1 попадает в пул."""
    H.patch_everywhere(monkeypatch, YA.closed_pool, mut_pool)
    assert not H.pit_ok(kind, PICK[0], Y)


@pytest.mark.parametrize("kind", ["AMT", "AMX"])
def test_mutation_closed_plus_one_in_clip_stats_is_caught(monkeypatch, kind):
    """AM-M6 (c, m): статистика обрезки берёт пару после пула."""
    H.patch_everywhere(monkeypatch, _clip0, mut_clip(_clip0))
    assert not H.pit_ok(kind, PICK[0], Y)


@pytest.mark.parametrize("kind", ["AMT", "AMX"])
def test_mutation_closed_plus_one_in_blocks_is_caught(monkeypatch, kind):
    """AM-M6 (блоки): валидационный блок V₃ содержит пару после пула."""
    H.patch_everywhere(monkeypatch, _blocks0, mut_blocks)
    assert not H.pit_ok(kind, PICK[0], Y)


def test_honest_control_for_mutation_months_pit_ok_on_same_inputs():
    """Контроль силы мутационных тестов: на тех же месяцах и Y честный путь проходит."""
    assert all(H.pit_ok(k, PICK[0], Y) for k in ("AMT", "AMX"))


# ---- Y.G3: синтетика не читает реальную RV ----

@pytest.fixture
def poisoned(monkeypatch):
    x0, gap = AW._cache["base"] if "base" in AW._cache else AW.inputs()
    xp = x0.copy()
    xp["rv"] = np.random.default_rng(5).uniform(1e3, 1e4, len(xp))
    monkeypatch.setitem(AW._cache, "base", (xp, gap))
    return xp


@pytest.mark.parametrize("kind", ["AM", "AMX"])
def test_poisoned_real_rv_does_not_change_output(poisoned, kind):
    a = H.active_months()[10][0]
    base_df = H.run(kind, Y, [a])
    AW._cache.pop("base")
    clean = H.run(kind, Y, [a])
    assert H.same(base_df, clean)
    assert np.array_equal(base_df["rv"].to_numpy(), Y)


def test_ctx_substitutes_y_and_drops_labels(poisoned):
    c = AW.ctx("AM", Y)
    assert np.array_equal(c.rv, Y) and np.array_equal(c.x["rv"].to_numpy(), Y)
    assert np.isnan(c.D.labc).all() and np.isnan(c.D.labp).all()


@pytest.mark.parametrize("kind", ["AM", "AMX"])
def test_mutation_layers_over_real_rv_is_caught(monkeypatch, poisoned, kind):
    """AM-M15: x["rv"] окна M после ctx снова реальная — слои X1, W5 считаются над реальной RV."""
    orig = AW.ctx
    real = np.asarray(poisoned["rv"], float).copy()

    def mutant(k, rv=None):
        c = orig(k, rv)
        c.x = c.x.copy()
        c.x["rv"] = real
        return c
    a = H.active_months()[10][0]
    honest = H.run(kind, Y, [a])
    monkeypatch.setattr(AW, "ctx", mutant)
    assert not H.same(H.run(kind, Y, [a]), honest)
