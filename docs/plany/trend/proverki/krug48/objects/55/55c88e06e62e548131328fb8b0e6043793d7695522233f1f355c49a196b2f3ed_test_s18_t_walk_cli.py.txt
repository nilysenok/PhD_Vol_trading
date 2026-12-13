"""S-T-FIX (Ж-262/Ж-263), тестировщик: CLI-проверка `t_walk --check-pit` (`t_walk_chk.check_pit`, вызов как у CLI: `check_pit(syn=True)`)
обязана ловить мутации, подложенные ВНУТРИ `t_walk.walk_variant` (T-M5 «закрыто + 1», T-M15 «T_b включает V_b»). Сейчас проверка зовёт `fit_month`
напрямую с пулом из `r_loss.pool_of` и `r_walk.blocks`, минуя `walk_variant`, поэтому мутанты, живущие только в модуле `t_walk` (его ссылки на `RL`, `RW`),
ей не видны: тесты мутантов — xfail(strict) до правки. Честная сторона и «мутант живой» — обычные тесты. Ничего не пишется в `data/`, `docs/`."""
import torch  # noqa: I001

import numpy as np
import pytest

from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import t_walk as TW
from models_v2.s18 import t_walk_chk as K

VAR = "rckt0"


class Proxy:
    """Копия модуля для ссылки в `t_walk` (`TW.RL`, `TW.RW`): подменены только перечисленные атрибуты; `t_walk_chk` держит настоящие модули."""

    def __init__(self, mod, **over):
        self._mod, self._over = mod, over

    def __getattr__(self, k):
        return self._over[k] if k in self._over else getattr(self._mod, k)


def _pool_plus_one(arch, D, x, a):
    p = RL.pool_of(arch, D, x, a)
    tp = np.asarray(x["t_plus"], "datetime64[ns]")
    later = np.flatnonzero(tp > np.datetime64(x["d"].iloc[a]))
    return np.concatenate([p, later[np.argsort(tp[later], kind="stable")[:1]]]) if len(later) else p   # пара с t⁺ = D + 1


def _blocks_t_has_v(P, nb=RW.NB):
    return [(np.concatenate([T, V]), V) for T, V in RW.blocks(P, nb)]


def _cli() -> list:
    return K.check_pit(n_months=1, seed=0, syn=True, vars_=[VAR])    # та же функция, что у `--check-pit --syn`


def _month(ctx):
    a, b = next((a, b) for a, b in RW.month_bounds(ctx) if a >= 1000 and b < len(ctx.x))
    return a, b


def test_honest_cli_pit_is_clean():
    assert _cli() == []


def test_mutants_are_alive_inside_walk_variant(monkeypatch):
    ctx = TW.make_ctx(VAR, K.feat())
    a, _ = _month(ctx)
    honest = TW.walk_variant(VAR, ctx, positions={a})[0][2]
    monkeypatch.setattr(TW, "RL", Proxy(RL, pool_of=_pool_plus_one))
    assert TW.walk_variant(VAR, ctx, positions={a})[0][2]["n_train"] == honest["n_train"] + 1
    monkeypatch.setattr(TW, "RL", RL)
    monkeypatch.setattr(TW, "RW", Proxy(RW, blocks=_blocks_t_has_v))
    assert not np.array_equal(TW.walk_variant(VAR, ctx, positions={a})[0][2]["G"], honest["G"], equal_nan=True)


def test_cli_pit_catches_closed_plus_one_inside_walk_variant(monkeypatch):
    monkeypatch.setattr(TW, "RL", Proxy(RL, pool_of=_pool_plus_one))
    assert _cli() != []


def test_cli_pit_catches_t_b_includes_v_b_inside_walk_variant(monkeypatch):
    monkeypatch.setattr(TW, "RW", Proxy(RW, blocks=_blocks_t_has_v))
    assert _cli() != []
