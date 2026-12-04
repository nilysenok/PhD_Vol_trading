"""xgbtik, отчёт круга с формой Т2в: ступень БЕЗ остатков Т2в (пара T2v не открыта) считается остальными формами; пара (ступень, T2v) без остатков —
отказ ДО записи попыток; `--peresobrat` пересобирает круг по парам из POPYTKI.csv без новых попыток (баг 04.12: «T7 h1: ячейки не готовы»)."""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_otchet_helpers as O

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, ocenka, otchet_metrika, otchet_popytki as P0, otchet_run as R0, st3_forms, st6_forms, st6_ostatki, st6_otchet

DA = "да, 05.12.2026 10:00"
q = lambda *_: None  # noqa: E731


@pytest.fixture
def forms(monkeypatch):
    """Формы и обёртки ocenka возвращаются как были; ступень XX (общая модель — нет, по бумагам) добавлена в словарь."""
    from models_v2.gl3v.xgbtik import otchet_tablicy
    mods = (ocenka, otchet_metrika, P0, otchet_tablicy)
    for m in mods:
        monkeypatch.setattr(m, "FORMS", m.FORMS)
    monkeypatch.setattr(ocenka, "read_stage", ocenka.read_stage)
    monkeypatch.setattr(ocenka, "form_frames", ocenka.form_frames)
    monkeypatch.setitem(consts.STAGES, "XX", ("OWN", False, None))
    monkeypatch.setitem(consts.STAGES, "YY", ("OWN", False, None))


def residuals(ctx, stage):
    rng = np.random.default_rng(1)
    for h in (1, 5, 22):
        for y in consts.ANCHORS:
            for t in data.TICKERS:
                d = pd.date_range(f"{y - 1}-01-10", periods=30)
                res = pd.DataFrame({"ticker": t, "date": d, "tdate": d, "rv": 1.0, "y": rng.normal(0, 0.3, 30), "yhat": 0.0})
                st6_ostatki.save(res, stage, t, h, y, ctx.cells)


def table(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def setup(tmp_path):
    ctx = O.make_ctx(P0, tmp_path)
    for st, sc in (("T1", 1.0), ("XX", 2.0)):
        O.make_stage(ctx.cells, st, sc=lambda h, s=sc: s)
    residuals(ctx, "XX")
    st3_forms.enable()  # как при первом открытии: четыре формы, у T1 пары T2v нет
    R0.otkryt(ctx, ["T1"], 1, DA, log=q)
    st6_forms.enable()
    return ctx


def test_stage_without_t2v_residuals_and_stage_with_them(tmp_path, forms):
    ctx = setup(tmp_path)
    R0.otkryt(ctx, ["XX"], 1, DA, log=q)  # раньше: после записи попыток — ValueError «T1 h1: ячейки не готовы»
    pairs = [(r["stupen"], r["forma"]) for r in table(ctx.popytki)]
    assert [p for p in pairs if p[0] == "T1"] == [("T1", f) for f in ("exp", "T2a", "T2b", "T2p")]
    assert [p for p in pairs if p[0] == "XX"] == [("XX", f) for f in ("exp", "T2a", "T2b", "T2p", "T2v")]
    got = [(r["stupen"], r["forma"]) for r in table(ctx.krug_dir(1) / "STUPENI.csv")]
    assert sorted(got) == sorted(pairs)  # T2v есть у XX и нет у T1
    assert R0.check(ctx, 1, q) == 0


def test_refusal_before_attempts_when_t2v_pair_has_no_residuals(tmp_path, forms):
    ctx = setup(tmp_path)
    R0.otkryt(ctx, ["XX"], 1, DA, log=q)
    before = ctx.popytki.read_bytes()
    st6_ostatki.paths("XX", "SBER", 5, 2020, ctx.cells)[1].unlink()  # дыра в остатках ступени с парой T2v
    for argv in (["--check", "--krug", "1"], ["--peresobrat", "--krug", "1"]):
        assert "XX" in st6_otchet.precheck(argv, ctx)
    O.make_stage(ctx.cells, "YY", sc=lambda h: 1.0)
    assert "YY" in st6_otchet.precheck(["--otkryt", "--stupeni", "YY", "--krug", "1"], ctx)  # YY: ячейки есть, остатков нет (XX тоже неполна, но YY названа)
    assert ctx.popytki.read_bytes() == before
    assert st6_otchet.precheck(["--suhoj", "--stupeni", "XX"], ctx) is None  # сухой режим остатки не требует


def test_peresobrat_adds_no_attempts_keeps_old_rows(tmp_path, forms):
    ctx = setup(tmp_path)
    R0.otkryt(ctx, ["XX"], 1, DA, log=q)
    pop, stup = ctx.popytki.read_bytes(), table(ctx.krug_dir(1) / "STUPENI.csv")
    n0 = len(table(ctx.prosmotry)) if ctx.prosmotry.exists() else 0
    assert R0.peresobrat(ctx, 1, q) == 0
    assert ctx.popytki.read_bytes() == pop  # ни одной новой попытки
    rep = table(ctx.prosmotry)
    assert len(rep) - n0 == len(table(ctx.popytki)) == 9 and all(r["primechanie"] == "повторный просмотр" for r in rep)
    assert table(ctx.krug_dir(1) / "STUPENI.csv") == stup  # числа пар не изменились
    assert R0.check(ctx, 1, q) == 0


def test_peresobrat_refuses_unknown_krug_and_unready_stage(tmp_path, forms):
    ctx = setup(tmp_path)
    store_pq = P0.store.paths("T1", "SBER", 5, 2020, ctx.cells)[0]
    store_pq.unlink()  # дыра в ячейках открытой ступени: отказ ДО записи просмотров
    with pytest.raises(R0.Refusal, match="не готова"):
        R0.peresobrat(ctx, 1, q)
    assert not ctx.prosmotry.exists()
    ctx2 = O.make_ctx(P0, tmp_path / "e")
    with pytest.raises(R0.Refusal, match="нет попыток"):
        R0.peresobrat(ctx2, 1, q)
