"""T2-T: ключ контекста Ctx (`ctx.key`) — часть ключа кэша кривых (Д5): подмена любого входа (признак, цель, yc, rv_m0, t⁺, дата)
при том же ключе — ошибка. Мутанты — копии `ctx` в scratchpad, из хэша убран ровно один вход."""
from __future__ import annotations

import functools

import pandas as pd
import pytest

from tests.gl3v_t2_helpers import caught, make_ctx, mutant, real, synth_panel


@functools.lru_cache(maxsize=None)
def _P():
    return synth_panel(0)


def _key_variants():
    P = _P()

    def mod(col, f, i=500):
        Q = P.copy()
        Q.loc[i, col] = f(Q.loc[i, col])
        return Q
    return {"X": mod("f1", lambda v: v + 1.0), "y": mod("y5", lambda v: v * 1.5), "yc": mod("yc5", lambda v: v * 1.5),
            "m0": mod("rv_m0", lambda v: v * 1.5), "tp": mod("tp5", lambda v: v + pd.Timedelta(days=1)),
            # строка последней бумаги на дате: порядок строк (ранг) не меняется
            "date": mod("date", lambda v: v + pd.Timedelta(hours=1), P.index[P["ticker"] == "CCC"][500])}


def check_ctx_key(C, mp) -> None:
    k0 = make_ctx(mp, _P(), h=5, ctx_mod=C).key
    assert make_ctx(mp, _P(), h=5, ctx_mod=C).key == k0, "ключ не детерминирован"
    for name, Q in _key_variants().items():
        assert make_ctx(mp, Q, h=5, ctx_mod=C).key != k0, f"Д5: подмена входа «{name}» при том же ключе кэша"


def test_ctx_key_honest(monkeypatch):
    check_ctx_key(real("ctx"), monkeypatch)


_DROP = [("X", "self.X, "), ("y", "self.y, "), ("yc", "self.yc, "), ("m0", "self.m0, "), ("tp", 'self.tp.astype("int64"), '),
         ("date", ', self.date.astype("int64")')]


@pytest.mark.parametrize("name,frag", _DROP, ids=[d[0] for d in _DROP])
def test_ctx_key_mutants_caught(name, frag, monkeypatch):
    M = mutant("ctx", (frag, ""), tag="ctx_key_no_" + name)
    assert caught(check_ctx_key, M, monkeypatch), f"мутант «ключ без {name}» не пойман"
