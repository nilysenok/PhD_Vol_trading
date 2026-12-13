"""№ 219 (б): N закрытого этапа GJR3 считается по своим id (GARCHS, GJRZ.k2), а не по любому префиксу `M7r3.*`."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.m7z import gjr3_run as RUN


def _row(i, h=1, kind="reg", scope="dev"):
    return {"kind": kind, "id": i, "scope": scope, "h": str(h)}


def _patch(monkeypatch, rows):
    monkeypatch.setattr(reestr, "read", lambda *a, **k: list(rows))
    monkeypatch.setattr(reestr, "n_prior", lambda *a, **k: 100)


def test_n_does_not_depend_on_other_families_registered_later(monkeypatch):
    own = RUN.IDS["sym"]["dev"]
    rows = [_row("A"), _row(own, 1), _row(own, 5)]
    _patch(monkeypatch, rows)
    n0 = RUN.n_own()
    assert n0 == 100 + 3
    rows += [_row("M7r3.LSTMS.dev"), _row("M7r3.GRU.k2.full", scope="full"), _row("M7r3.GRUS.dev", 22)]
    assert RUN.n_own() == n0  # регистрации NN (M7r3.*) после своих не сдвигают N


def test_n_counts_pairs_before_last_own_and_refuses_without_own(monkeypatch):
    own = RUN.IDS["k2"]["full"]
    _patch(monkeypatch, [_row("A"), _row("M7r3.LSTMS.dev"), _row(own, 1, scope="full")])
    assert RUN.n_own() == 100 + 3  # чужие ДО последней своей входят (последовательное правило)
    _patch(monkeypatch, [_row("A"), _row("M7r3.LSTMS.dev")])
    with pytest.raises(SystemExit):
        RUN.n_own()


def test_real_registry_n_is_37499():
    assert RUN.n_own() == 37499  # число закрытого этапа GJR3 (GJR3_STATS.csv, p_holm_N)
