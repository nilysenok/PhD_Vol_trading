"""Отбор строк реестра по множеству пар (id, h) (`common/reestr_pary.py`) и его применение в регистрациях кругов 3–5 (`k3_reg`, `k4_reg`, `k5_reg`).
Реестр — временный файл, боевой не трогается. В него кладутся ЧУЖИЕ строки с тем же префиксом id (как `K5.k1-N-W6.T2019` пакета ITOG, другой code_sha): проверки кругов остаются зелёными;
мутант «отбор снова по префиксу» ловится (отказ по чужому code_sha, лишние строки в счётчике). Сети нет."""
from __future__ import annotations

import importlib

import pytest

from models_v2.gl3v.common import reestr, reestr_pary as P
from models_v2.gl3v.harj_h1.kit import load_mutant

FOREIGN_SHA = "f" * 64


def row(kind, id, h, **kw):
    return {"kind": kind, "id": id, "h": h, **kw}


def test_rows_of_pairs_known_answer():
    rows = [row("reg", "K5.a", "1"), row("reg", "K5.a", "5"), row("res", "K5.a", "1"), row("reg", "K5.a.T2019", "1"), row("reg", "K5.b", "22"), row("reg", "K5.c", "")]
    got = P.rows_of_pairs(rows, [("K5.a", 1), ("K5.b", "22"), ("K5.c", 5)])
    assert got == [rows[0], rows[2], rows[4]]  # (K5.a, 5) не в множестве; K5.a.T2019 — чужой id; K5.c без h — не пара
    assert P.rows_of_pairs(rows, [("K5.a", 1), ("K5.b", 22)], "reg") == [rows[0], rows[4]]
    assert P.rows_of_pairs(rows, [("K5.a", 1)], "res") == [rows[2]]
    assert P.rows_of_pairs(rows, []) == [] and P.rows_of_pairs([], [("K5.a", 1)]) == []


def test_prefix_selection_would_differ():
    """Известный ответ против отбора по префиксу: префикс берёт и чужой id, и пару вне множества."""
    rows = [row("reg", "K5.a", "1"), row("reg", "K5.a.T2019", "1"), row("reg", "K5.zzz", "5")]
    by_prefix = [r for r in rows if r["id"].startswith("K5.")]
    assert len(by_prefix) == 3 and P.rows_of_pairs(rows, [("K5.a", 1)]) == [rows[0]]


@pytest.fixture(params=["k3", "k4", "k5"])
def env(request, tmp_path, monkeypatch):
    """Круг с зарегистрированными собственными парами во временном реестре + чужие строки с тем же префиксом (три горизонта; регистрации и один результат)."""
    k = request.param
    base = f"models_v2.gl3v.harj_{k}"
    S, reg = importlib.import_module(f"{base}.{k}_spec"), importlib.import_module(f"{base}.{k}_reg")
    monkeypatch.setattr(importlib.import_module("models_v2.gl3v.harj_k3.k3_spec"), "inputs_sha", lambda: "i" * 64)
    monkeypatch.setattr(S, "REGISTRY", tmp_path / "REESTR.csv")
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    monkeypatch.setattr(S, "DOCS", tmp_path / "docs")
    assert len(reg.register_all()) == len(S.PAIRS) and not reg.rows()[0]["id"].endswith("T2019")
    alien = S.PAIRS[0][0].id + ".T2019"
    for h in S.HORIZONS:
        reestr.register(alien, "HARJ", "ITOG", "dev", FOREIGN_SHA, "p" * 64, "чужой пакет, тот же префикс", path=S.REGISTRY, h=h)
    reestr.record(alien, 0.5, S.REGISTRY, h=1)
    return k, S, reg, base


def test_foreign_prefix_rows_do_not_break_checks(env):
    k, S, reg, _ = env
    n = len(S.PAIRS)
    assert sum(r["kind"] == "reg" and r["id"].startswith(S.PFX + ".") for r in reg.rows()) == n + 3  # ловушка действительно стоит: префикс видит чужие три регистрации
    reg.need_registered()  # не отказывает по чужому code_sha / чужой карточке
    c = reg.counts()
    assert (c["reg"], c["res"]) == (n, 0)
    reg.record(*S.PAIRS[0], 0.25)
    c = reg.counts()
    assert (c["reg"], c["res"], c["all"]) == (n, 1, n + 3 + 1 + 1)
    assert reg.check() == []


def test_own_changes_still_refused_with_foreign_rows(env, monkeypatch):
    """Отбор по множеству не размывает проверку: чужие строки не мешают, но изменение СВОЕГО кода или карточки по-прежнему останавливает счёт."""
    _, S, reg, _ = env
    with monkeypatch.context() as m:
        m.setattr(S, "code_sha", lambda: "0" * 64)
        with pytest.raises(SystemExit, match="sha счётного кода изменился"):
            reg.need_registered()
    with monkeypatch.context() as m:
        m.setattr(S, "card_sha", lambda: "f" * 64)
        with pytest.raises(SystemExit, match="карточка изменена"):
            reg.need_registered()
    S.REGISTRY.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="не зарегистрированы"):
        reg.need_registered()  # чужие строки не засчитываются как свои


def test_mutant_prefix_selection_is_killed(env):
    """Мутант «отбор снова по префиксу»: need_registered отказывает по чужому code_sha, counts считает чужие регистрации своими."""
    k, S, reg, base = env
    sel = '    reg = P.rows_of_pairs(rows(), [(s.id, h) for s, h in S.PAIRS], "reg")'
    mut = load_mutant(f"{base}.{k}_reg", sel, '    reg = [r for r in rows() if r["kind"] == "reg" and r["id"].startswith(S.PFX + ".")]', "pfx_need")
    with pytest.raises(SystemExit, match="sha счётного кода изменился"):
        mut.need_registered()
    cnt = "    mine = P.rows_of_pairs(rs, [(s.id, h) for s, h in S.PAIRS])"
    mut = load_mutant(f"{base}.{k}_reg", cnt, '    mine = [r for r in rs if r["id"].startswith(S.PFX + ".")]', "pfx_count")
    assert mut.counts()["reg"] == len(S.PAIRS) + 3 != reg.counts()["reg"]
