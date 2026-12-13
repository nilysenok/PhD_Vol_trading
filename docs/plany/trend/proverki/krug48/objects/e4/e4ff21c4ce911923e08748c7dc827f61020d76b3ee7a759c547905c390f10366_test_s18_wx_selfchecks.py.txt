"""W9-X, собственные проверки `wx_chk --pre` против мутантов `wx_walk` (из `test_s18_wx_mut.py`): каждый мутант оператора/уровня/пула обязан ловиться хотя бы одной проверкой `--pre`
(inputs/act не затрагиваются). Печатает, какая именно ловит; пропуск мутанта — дефект проверок `--pre` (допуск не защищает от этой ошибки). Подмена: `wx_chk.XW` := мутантная копия."""
from __future__ import annotations

import pytest

import test_s18_wx_mut as M
import test_s18_wx_ver as V
from models_v2.s18 import wx_chk as XC

PRE = ("k_src", "k_nest", "k_level", "k_q2dup", "k_pit", "k_shift")
IDS = [k for k in M.ALL if k not in M.CONST]     # const-мутанты — функции `const_bad`, не прохода


GAP = pytest.mark.xfail(strict=True, reason="сторож t⁺ > D избыточен при честном источнике b̂: «закрыто + 1» отказывают и сверки n / n_T / sha; снятие сторожа одного ни одна проверка --pre не ловит "
                                            "(ловит только a_guard_isolated на подложенном согласованном источнике). Не дефект результата; пробел доказательства")


@pytest.mark.parametrize("k", [pytest.param(k, marks=GAP) if k.startswith("TX-w13") else k for k in IDS], ids=IDS)
def test_pre_catches_walk_mutant(tmp_path, monkeypatch, k):
    pairs, _ = M.ALL[k]
    xw = V.mutant(tmp_path, "wx_walk", pairs, "m")
    monkeypatch.setattr(XC, "XW", xw)
    hit = []
    for name in PRE:
        try:
            bad = getattr(XC, name)()
        except V.CAUGHT as e:
            bad = [str(e)[:60]]
        if bad:
            hit.append(name)
    print("ПОЙМАН --pre: %s" % hit)
    assert hit, "мутант %s проходит все проверки --pre (%s) — допуск от него не защищает" % (k, ", ".join(PRE))
