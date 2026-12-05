"""xgbtik st22_otchet (круг 7, лист Л8) на синтетических ячейках во временном каталоге: открытие пар `--otkryt` (попытки, STUPENI / VYBOR / OTCHET_KRUG_7), правило круга 7 (допуск, выбор по dev),
слои st16 (читатель f_<форма>), отказ при неопределённой форме ДО записи, `--check`, `--peresobrat`, возврат реестров, прежняя сводка по кругам < 7 при наличии круга 7.
Известный ответ — `test_gl3v_xgbtik_otchet_helpers.brute` (независимый расчёт). Боевые POPYTKI.csv / PROSMOTRY.csv и данные не читаются: `P.Ctx` подменён."""
from __future__ import annotations

import csv
import math

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_otchet_helpers as O
from test_gl3v_xgbtik_otchet2_svodka import DA, cells as svodka_cells, make, open_two  # noqa: F401  (фикстура cells — ячейки T1, T3a, T3b со всеми h)
from test_gl3v_xgbtik_st9_forms import eight  # noqa: F401  (фикстура: формы и обёртки ocenka возвращаются как были)

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, ocenka, otchet_popytki as P0, otchet_run as R0, otchet_svodka as S0, st22_otchet as W, st22_pravilo as R, st22_report as RP, store

Q = lambda *_: None  # noqa: E731
SC = {"T1": lambda h: 1.0, "T3a": lambda h: {5: 0.9, 22: 1.6}[h]}
FORMS2 = ("exp", "T2a")
HARJ_SYN = {5: 1.0, 22: 1.0}
PLANKI_SYN = ((0.5, "4 %"), (0.8, "3 %"), (0.99, "1 %"))
P_FAKE = 0.01234


def mm(st, f, h, win):
    return O.m17(O.brute(SC[st](h), f, win))


def num(s):
    return float(s.replace(",", "."))


def table(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


@pytest.fixture
def world(tmp_path, monkeypatch, eight):  # noqa: F811
    """Ячейки T1 и T3a только h5 / h22 (у круга 7 h1 нет), контекст путей во временном каталоге; правило круга 7 в масштабе синтетики; p — заглушка, ряд HAR-J не читается."""
    root = tmp_path / "w"
    tg = {(w, h): 10.0 for h in (1, 5, 22) for w in ("full", "test2019")}
    ctx = O.make_ctx(P0, root, tg)
    for s, sc in SC.items():
        O.make_stage(ctx.cells, s, sc=sc, hs=(5, 22))
    mid = (mm("T1", "exp", 22, "2019") + mm("T3a", "T2a", 22, "2019")) / 2
    assert max(mm("T1", f, 22, "2019") for f in FORMS2) < mid < min(mm("T3a", f, 22, "2019") for f in FORMS2)
    monkeypatch.setattr(P0, "Ctx", lambda: ctx)
    monkeypatch.setattr(R, "HARJ", HARJ_SYN)
    monkeypatch.setattr(R, "PLANKI", {5: PLANKI_SYN, 22: PLANKI_SYN})
    monkeypatch.setattr(R, "T19_MAX", {5: 5.0, 22: mid})
    monkeypatch.setattr(RP, "p_two", lambda c, root: (P_FAKE, 0.99))
    monkeypatch.setattr(RP, "load_harj", lambda h: None)
    return ctx


def go(*args):
    return W.main(list(args))


def otkryt(stupeni="T1,T3a", formy="exp,T2a", krug="7"):
    a = ["--otkryt", "--stupeni", stupeni, "--krug", krug, "--da", DA]
    return go(*(a + (["--formy", formy] if formy else [])))


def expected_choice(h, stages):
    ok = [(mm(s, f, h, "dev"), s, f) for s in stages for f in FORMS2 if mm(s, f, h, "2019") <= (5.0 if h == 5 else (mm("T1", "exp", 22, "2019") + mm("T3a", "T2a", 22, "2019")) / 2)]
    return min(ok)


def test_otkryt_known_answer_rows_choice_and_report(world, capsys):
    ctx = world
    assert otkryt() == 0
    pop = table(ctx.popytki)
    assert sorted((r["stupen"], r["forma"], r["krug"]) for r in pop) == [("T1", "T2a", "7"), ("T1", "exp", "7"), ("T3a", "T2a", "7"), ("T3a", "exp", "7")]
    rows = table(ctx.krug_dir(7) / "STUPENI.csv")
    assert len(rows) == 8 and {r["h"] for r in rows} == {"5", "22"}
    for r in rows:
        h, st, f = int(r["h"]), r["stupen"], r["forma"]
        assert num(r["M17_dev"]) == pytest.approx(mm(st, f, h, "dev"), abs=6e-5) and num(r["M17_full"]) == pytest.approx(mm(st, f, h, "full"), abs=6e-5)
        assert num(r["M17_2019"]) == pytest.approx(mm(st, f, h, "2019"), abs=6e-5)
        assert num(r["otnoshenie_full_k_HARJ_pct"]) == pytest.approx(100 * mm(st, f, h, "full") / HARJ_SYN[h], abs=0.006)
        full = mm(st, f, h, "full")
        assert r["planka"] == next((n for b, n in PLANKI_SYN if full <= b), "нет")
        assert (r["dopusk"] == "да") == (not (h == 22 and st == "T3a"))
    vy = {r["h"]: r for r in table(ctx.krug_dir(7) / "VYBOR.csv")}
    for h in (5, 22):
        _, st, f = expected_choice(h, ("T1", "T3a"))
        assert (vy[str(h)]["stupen"], vy[str(h)]["forma"], vy[str(h)]["status"]) == (st, f, "vybrana")
    assert vy["22"]["dopushcheno_ne_spravok"] == "2" and vy["5"]["dopushcheno_ne_spravok"] == "4" and vy["5"]["otkryto_par"] == "4"
    md = (ctx.krug_dir(7) / "OTCHET_KRUG_7.md").read_text(encoding="utf-8")
    lines = md.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("| h | XGBoost"))
    first = lines[i:i + 4]
    assert lines[i + 4] == "" and len(first) == 4 and max(len(x) for x in first) <= 60 and first[0].split("|")[1:-1] == [" h ", " XGBoost ", " HAR-J ", " разница, % ", " p "]
    assert "0,01234" in first[2] and "1,0000" in first[2] and "нет в POPYTKI.csv" in md and "Попыток (пар, открытых на full и 2019): 4; повторных просмотров: 0; запусков открытия: 1." in md
    assert "попыток добавлено 4" in capsys.readouterr().out


def test_undefined_form_refuses_before_any_write(world, capsys):
    ctx = world
    assert otkryt(formy="exp,T2v") == 2
    out = capsys.readouterr().out
    assert "ОТКАЗ" in out and "T2v" in out and not ctx.popytki.exists() and not ctx.prosmotry.exists() and not ctx.krug_dir(7).exists()


def test_without_formy_opens_every_defined_form_and_names_the_skipped(world, capsys):
    ctx = world
    assert otkryt(formy=None) == 0
    out = capsys.readouterr().out
    pop = table(ctx.popytki)
    assert len(pop) == 2 * 10 and {r["forma"] for r in pop} == set(W.S.FORMS11) - {"T2v"}  # у синтетики нет остатков Т2в
    assert "T1·T2v" in out and "T3a·T2v" in out and len(table(ctx.krug_dir(7) / "STUPENI.csv")) == 2 * 10 * 2


def test_unknown_stage_and_missing_krug_refuse_without_writes(world, capsys):
    ctx = world
    assert go("--otkryt", "--stupeni", "ZZ_neizv", "--krug", "7", "--da", DA) == 2 and not ctx.popytki.exists()
    assert go("--otkryt", "--stupeni", "T1", "--krug", "7", "--da", "без даты") == 2 and not ctx.popytki.exists()
    assert go("--suhoj", "--stupeni", "T1") == 2 and "не поддерживается" in capsys.readouterr().out


def test_stage_without_cells_refuses_before_writes(world):
    ctx = world
    O.make_stage(ctx.cells, "T3b", hs=(5, 22), skip=(O.TICKERS[0], 22, 2020))
    assert go("--otkryt", "--stupeni", "T3b", "--formy", "exp", "--krug", "7", "--da", DA) == 2 and not ctx.popytki.exists()


def test_check_and_peresobrat(world, capsys):
    ctx = world
    assert otkryt() == 0
    before = ctx.popytki.read_bytes()
    capsys.readouterr()
    assert go("--check", "--krug", "7") == 0 and "файлов совпали" in capsys.readouterr().out
    assert go("--peresobrat", "--krug", "7") == 0 and ctx.popytki.read_bytes() == before  # новых попыток нет
    assert len(table(ctx.prosmotry)) == 4 and "повторных просмотров: 4" in (ctx.krug_dir(7) / "OTCHET_KRUG_7.md").read_text(encoding="utf-8")  # счёт просмотров — в отчёте
    assert go("--check", "--krug", "7") == 0
    (ctx.krug_dir(7) / "VYBOR.csv").write_text("испорчено\n", encoding="utf-8")
    assert go("--check", "--krug", "7") == 1


def test_registries_forms_and_readers_return_as_were(world):
    before = (dict(consts.STAGES), ocenka.FORMS, ocenka.read_stage, ocenka.form_frames)
    assert otkryt() == 0 and go("--check", "--krug", "7") == 0
    assert (dict(consts.STAGES), ocenka.FORMS, ocenka.read_stage, ocenka.form_frames) == before


def layered_cells(root, stage="T19p", sc=1.3, with_t2a=True):
    """Ячейки слоя h22: ticker, date, tdate, rv, f_exp (= 1/r, rv = 1), f_T2a; столбцов pa_, pb_ нет — читателю они не нужны."""
    for k, t in enumerate(data.TICKERS):
        for y in O.YEARS:
            d = O.cell_rows(t, k, y, sc)
            out = d[["ticker", "date", "tdate", "rv"]].copy()
            out["f_exp"] = np.exp(d["yhat"])
            if with_t2a:
                out["f_T2a"] = np.exp(d["yhat"] + O.S2TR / 2)
            store.save(out, {"stage": stage, "ticker": t, "h": 22, "year": y}, "k", root)


def test_layered_stage_reader_known_answer_and_h22_only(world):
    ctx = world
    layered_cells(ctx.cells)
    assert otkryt(stupeni="T19p", formy="exp,T2a") == 0
    rows = table(ctx.krug_dir(7) / "STUPENI.csv")
    assert {r["h"] for r in rows} == {"22"} and len(rows) == 2  # слой — только h22
    for r in rows:
        for col, win in (("M17_dev", "dev"), ("M17_full", "full"), ("M17_2019", "2019")):
            assert num(r[col]) == pytest.approx(O.m17(O.brute(1.3, r["forma"], win)), abs=6e-5)
    assert [r["stupen"] for r in table(ctx.popytki)] == ["T19p", "T19p"]


def test_layered_form_without_column_refuses_and_default_skips_it(world, capsys):
    ctx = world
    layered_cells(ctx.cells, with_t2a=False)
    assert otkryt(stupeni="T19p", formy="exp,T2a") == 2 and not ctx.popytki.exists()  # у слоя нет столбца f_T2a
    assert otkryt(stupeni="T19p", formy=None) == 0 and [r["forma"] for r in table(ctx.popytki)] == ["exp"]  # прочие формы не определены → пропущены с сообщением
    assert "T19p·T2a" in capsys.readouterr().out


def test_mutants_form_check_and_layer_reader_are_caught(world, monkeypatch):
    """Мутант 1: определённость форм не проверяется — отказ не наступает, попытки записаны. Мутант 2: слой читается как обычная ступень (yhat) — падает или даёт другое число."""
    ctx = world
    layered_cells(ctx.cells, with_t2a=False)
    monkeypatch.setattr(W.S, "forms_of", lambda stage, root=None: W.S.FORMS11)
    with pytest.raises(Exception):  # проверка снята: форма T2a принята, попытки записаны, затем чтение падает — а настоящий код отказывает ДО записи (тест выше)
        otkryt(stupeni="T19p", formy="exp,T2a")
    assert ctx.popytki.exists()


def test_layered_reader_mutant_ordinary_read_fails(world, monkeypatch):
    from models_v2.gl3v.xgbtik import st22_read
    ctx = world
    layered_cells(ctx.cells)
    monkeypatch.setattr(st22_read, "layered_frames", lambda rows: pytest.fail("читатель слоя не должен быть обойдён"))
    with pytest.raises(BaseException):
        otkryt(stupeni="T19p", formy="exp")


def test_p_two_known_answer_against_synthetic_harj(world, monkeypatch):
    """Настоящий `p_two`: ряд HAR-J — тот же ряд с прогнозом ×1,2 (потеря больше или меньше известна): М17 HAR-J на общих строках = brute(sc/1,2)."""
    from models_v2.gl3v.xgbtik import sravn_data as D
    from models_v2.gl3v.xgbtik.st22_stages import restored, register_all
    ctx = world
    monkeypatch.undo()  # вернуть настоящие p_two / load_harj / Ctx / правило, затем подменить только то, что нужно
    with restored():
        register_all()
        x = RP.series_x("T1", "exp", 5, ctx.cells)
    hj = x[["ticker", "date", "tp", "rv"]].copy()
    hj["f"], hj["step"], hj["repl"] = x["f"] * 1.2, 0, False
    hj["loss"] = D._loss(hj["rv"], hj["f"])
    monkeypatch.setattr(RP, "load_harj", lambda h: hj)
    with restored():
        register_all()
        p, m17_h = RP.p_two({"stupen": "T1", "forma": "exp", "h": 5}, ctx.cells)
    assert m17_h == pytest.approx(O.m17(O.brute(1.0 / 1.2, "exp", "full")), rel=1e-9) and 0.0 <= p <= 1.0 and math.isfinite(p)


def test_old_svodka_ignores_circle_7_pairs_and_stays_green(tmp_path, monkeypatch, svodka_cells):
    """Прежняя сводка (круги < 7) с парой круга 7, у которой нет h1, остаётся зелёной (`--check`); без фильтра круга — отказ (мутант FIRST_KRUG = 99)."""
    ctx, T = make(type("C", (), {"Ctx": P0.Ctx}), tmp_path, svodka_cells)
    open_two(R0, ctx)
    from models_v2.gl3v.xgbtik import st14_otchet
    monkeypatch.setattr(P0, "Ctx", lambda: ctx)
    monkeypatch.setattr(S0, "register_all", st14_otchet.st14_register_all)
    assert S0.run(ctx, log=Q) == 0  # прежние файлы записаны
    P0.append_rows(ctx.popytki, P0.POPYTKI_HEAD, [{"popytka": 7, "krug": 7, "stupen": "T3b", "forma": "exp", "data_vremya": "05.12.2026 11:00:00", "okna_otkryty": P0.OPENED,
                                                  "sha_vhodov": "a", "sha_koda": "b", "reshenie_vladeltsa": DA}])
    assert W.old_svodka(["--check"]) == 0
    monkeypatch.setattr(W, "FIRST_KRUG", 99)
    assert W.old_svodka(["--check"]) == 1  # без фильтра круга прежняя сводка видит пару круга 7 и расходится с файлами (у пары без h1 была бы ещё и ОТКАЗ)
