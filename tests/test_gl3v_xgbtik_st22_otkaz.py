"""st22_otchet, починка листа Л9 (отказ 05.12.2026 20:04): (1) любая проверка, способная отказать, — ДО записи в POPYTKI.csv / PROSMOTRY.csv; (2) готовность пары (слой st16, форма) —
наличие столбца `f_<форма>` в ячейках (у слоя T2v хранится готовым столбцом, остатков валидации нет). Синтетика во временном каталоге (фикстура `world` листа Л8); боевые файлы не читаются."""
from __future__ import annotations

import numpy as np
import pytest
import test_gl3v_xgbtik_otchet_helpers as O
from test_gl3v_xgbtik_st22_otchet import DA, go, num, otkryt, table, world  # noqa: F401  (world — фикстура)
from test_gl3v_xgbtik_st9_forms import eight  # noqa: F401

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import otchet_popytki as P0, st22_otchet as W, store

SH = 0.123  # сдвиг ln формы T2v у синтетического слоя


def seed(ctx, pairs, krug=7):
    """Пары уже в POPYTKI.csv (как после отказа 05.12): запись попыток без файлов круга."""
    rows = [{"popytka": i + 1, "krug": krug, "stupen": s, "forma": f, "data_vremya": "05.12.2026 20:04:00", "okna_otkryty": P0.OPENED, "sha_vhodov": "a", "sha_koda": "b",
             "reshenie_vladeltsa": DA} for i, (s, f) in enumerate(pairs)]
    P0.append_rows(ctx.popytki, P0.POPYTKI_HEAD, rows)


def layered_t2v(root, stage="T19p", sc=1.3, with_t2v=True):
    """Ячейки слоя h22: f_exp и (по желанию) f_T2v = exp(ŷ + SH); остатков валидации нет."""
    for k, t in enumerate(data.TICKERS):
        for y in O.YEARS:
            d = O.cell_rows(t, k, y, sc)
            out = d[["ticker", "date", "tdate", "rv"]].copy()
            out["f_exp"] = np.exp(d["yhat"])
            if with_t2v:
                out["f_T2v"] = np.exp(d["yhat"] + SH)
            store.save(out, {"stage": stage, "ticker": t, "h": 22, "year": y}, "k", root)


def snap(ctx):
    return [p.read_bytes() if p.exists() else None for p in (ctx.popytki, ctx.prosmotry)]


def test_peresobrat_refuses_unready_recorded_pair_before_any_write(world, capsys):
    ctx = world
    assert otkryt() == 0
    seed(ctx, [("T1", "T2v")])  # у синтетики нет остатков Т2в → пара не готова
    before = snap(ctx)
    assert go("--peresobrat", "--krug", "7") == 2
    assert "ОТКАЗ" in capsys.readouterr().out and snap(ctx) == before and before[1] is None  # PROSMOTRY.csv не создан


def test_otkryt_refuses_unready_recorded_pair_before_any_write(world, capsys):
    ctx = world
    seed(ctx, [("T1", "T2v")])
    before = snap(ctx)
    assert go("--otkryt", "--stupeni", "T3a", "--formy", "exp", "--krug", "7", "--da", DA) == 2
    assert "ОТКАЗ" in capsys.readouterr().out and snap(ctx) == before  # попытка T3a·exp не дописана


def test_svodka_write_refuses_unready_recorded_pair_before_any_write(world):
    ctx = world
    seed(ctx, [("T1", "T2v")])
    before = snap(ctx)
    with pytest.raises(W.otchet_run.Refusal):
        W.new_svodka(False)
    assert snap(ctx) == before


def test_layered_t2v_is_ready_by_column_and_opens(world, monkeypatch):
    ctx = world
    monkeypatch.setitem(O.SHIFT, "T2v", SH)
    layered_t2v(ctx.cells)
    assert otkryt(stupeni="T19p", formy="exp,T2v") == 0
    assert sorted((r["stupen"], r["forma"]) for r in table(ctx.popytki)) == [("T19p", "T2v"), ("T19p", "exp")]
    rows = {r["forma"]: r for r in table(ctx.krug_dir(7) / "STUPENI.csv")}
    for col, win in (("M17_dev", "dev"), ("M17_full", "full"), ("M17_2019", "2019")):
        assert num(rows["T2v"][col]) == pytest.approx(O.m17(O.brute(1.3, "T2v", win)), abs=6e-5)


def test_layered_default_forms_include_t2v_and_recorded_pair_rebuilds_without_new_attempts(world, monkeypatch):
    """Состояние боя: попытки (T19p, exp / T2v) записаны, файлов круга нет → `--peresobrat` строит файлы, попыток не добавляет, просмотры — повторные; повторный --otkryt — тоже просмотры."""
    ctx = world
    monkeypatch.setitem(O.SHIFT, "T2v", SH)
    layered_t2v(ctx.cells)
    seed(ctx, [("T19p", "exp"), ("T19p", "T2v")])
    pop = ctx.popytki.read_bytes()
    assert go("--peresobrat", "--krug", "7") == 0 and ctx.popytki.read_bytes() == pop
    assert {r["forma"] for r in table(ctx.krug_dir(7) / "STUPENI.csv")} == {"exp", "T2v"}
    assert [r["primechanie"] for r in table(ctx.prosmotry)] == ["повторный просмотр"] * 2
    assert otkryt(stupeni="T19p", formy="exp,T2v") == 0 and ctx.popytki.read_bytes() == pop  # те же пары — просмотры, не попытки
    assert len(table(ctx.prosmotry)) == 4


def test_sverka_irao_opens_h1_and_stays_out_of_the_choice(world):
    """T12_18gp12_d: три горизонта (h1 тоже), справка; выбор круга 7 по h5 / h22 тот же, что без неё."""
    ctx = world
    assert otkryt() == 0
    base = {r["h"]: (r["stupen"], r["forma"]) for r in table(ctx.krug_dir(7) / "VYBOR.csv")}
    with W.S.restored():
        W.S.register_all()  # имя ступени в реестре только внутри команды
        O.make_stage(ctx.cells, "T12_18gp12_d", sc=lambda h: 0.01, hs=(1, 5, 22))  # заведомо «лучшая» по dev: без справочности она выиграла бы выбор
    assert otkryt(stupeni="T12_18gp12_d", formy="exp,T2a") == 0
    rows = [r for r in table(ctx.krug_dir(7) / "STUPENI.csv") if r["stupen"] == "T12_18gp12_d"]
    assert sorted((r["h"], r["forma"]) for r in rows) == [(h, f) for h in ("1", "22", "5") for f in ("T2a", "exp")]
    assert all(r["spravka"] == "да" for r in rows) and all(r["dopusk"] == "нет" for r in rows if r["h"] == "1")
    assert {r["h"]: (r["stupen"], r["forma"]) for r in table(ctx.krug_dir(7) / "VYBOR.csv")} == base


def test_layered_pair_without_column_stays_unready_and_refuses_before_writes(world):
    ctx = world
    layered_t2v(ctx.cells, with_t2v=False)
    seed(ctx, [("T19p", "T2v")])
    before = snap(ctx)
    assert go("--peresobrat", "--krug", "7") == 2 and snap(ctx) == before
