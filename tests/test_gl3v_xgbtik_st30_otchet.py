"""st30 (К9-Л3): открытие, пересборка и сверка на синтетике: нарастающий номер попыток, повтор пары — просмотр, `--peresobrat` без новых попыток, `--check` без записи, отчёт — цель / факт /
отклонение / статус на новой и старой опоре, таблицы не шире 60 знаков, чтение А и Б рядом."""
from __future__ import annotations

import csv

import pytest
import test_gl3v_xgbtik_st30_helpers as H

from models_v2.gl3v.xgbtik import st30_kandidaty as K, st30_reestr as RE, st30_report as O, st30_run as RUN
from models_v2.gl3v.xgbtik.otchet_tablicy import num

DA = "да, 07.12.2026, тест"


def Q(*_):
    """Тихий журнал."""


def open_world(tmp_path, monkeypatch, spec=None, goals=None):
    ctx, pkg = H.write_world(tmp_path, goals, H.make_package(spec))
    monkeypatch.setattr(RE, "PACKAGES", {pkg.name: pkg})
    assert RUN.otkryt(ctx, 8, DA, log=Q) == 0
    return ctx


def table(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def test_open_numbers_attempts_and_files(tmp_path, monkeypatch):
    spec = {("T12_25kv100", 5): (1.02, 1.02, 3.0)}  # у выбранной на h5 пары конец декабря хуже — А ≠ Б
    ctx = open_world(tmp_path, monkeypatch, spec)
    pop = table(ctx.popytki)
    assert [r["popytka"] for r in pop] == [str(i) for i in range(1, 19)]  # две прежние + 8 ступеней × 2 формы, нарастающий итог
    assert {r["krug"] for r in pop[2:]} == {"8"} and not ctx.prosmotry.exists()
    vyb = {r["h"]: r for r in table(ctx.krug_dir(8) / "VYBOR_K8.csv")}
    assert [(vyb[h]["stupen"], vyb[h]["forma"]) for h in ("1", "5", "22")] == [("T12_25k12", "exp"), ("T12_25kv100", "exp"), ("T12_25kv100", "exp")]  # ничья — в пользу k
    e = H.expected(1.02, 1.02, 3.0)
    assert vyb["5"]["M17_full_A"] == num(e["full_a"], 6) and vyb["5"]["M17_full_B"] == num(e["full_b"], 6) and vyb["5"]["M17_full_A"] != vyb["5"]["M17_full_B"]
    assert vyb["5"]["M17_2019"] == num(e["t19"], 6) and vyb["5"]["M17_dev"] == num(e["dev"], 6) and vyb["5"]["status"] == "допущена"


def test_report_tables_width_and_sections(tmp_path, monkeypatch):
    ctx = open_world(tmp_path, monkeypatch)
    text = (ctx.krug_dir(8) / "OTCHET_KRUG_8.md").read_text(encoding="utf-8")
    assert all(len(x) <= 60 for x in text.splitlines() if x.startswith("|") or x.startswith("П") and " = " in x)
    for part in ("(а) Новая опора", "(б) Старая опора", "(в) Чтение Б", "(г) Рядом", "(д) Попытки", "(е) dev"):
        assert part in text
    assert "| 5 | full+ | 0,700 |" in text and "| 22 | full+ | 0,855 |" in text and "нет ячеек" in text  # дополнительные цели; на h22 нет опоры+0,25
    assert "| П1 | full |" in text and "HAR-J K14" in text and "Попыток нарастающим итогом: 18" in text
    near = text.split("## (г) Рядом")[1].split("## (д)")[0]
    assert near.count("нет ячеек") == 2 and "| 22 | опора+0,25 попр. | нет ячеек" in near and "| 22 | деревья бумаги | нет ячеек" in near  # h22: ячеек IRAO, MTSS 2017 нет
    assert "| 1 | опора+0,25" not in near and "| 1 | деревья бумаги" not in near and "| 5 | деревья бумаги | 0,0" in near  # на h1 их нет по построению


def test_no_admitted_pair_marked_goal_not_taken(tmp_path, monkeypatch):
    tiny = {"full": {1: 0.0001, 5: 0.0001, 22: 0.0001}, "test2019": {1: 0.0001, 5: 0.0001, 22: 0.0001}, "full_plus": {5: 0.0001, 22: 0.0001}}
    ctx = open_world(tmp_path, monkeypatch, goals=tiny)
    assert {r["status"] for r in table(ctx.krug_dir(8) / "VYBOR_K8.csv")} == {"цель не взята"}
    assert "— цель не взята" in (ctx.krug_dir(8) / "OTCHET_KRUG_8.md").read_text(encoding="utf-8")


def status_scenario(tmp_path, monkeypatch) -> tuple:
    """Конец декабря лучше обычных строк: А = 0,0911 < Б = 0,0945; цель full+ h5 = 0,093 — по А взята, по Б нет. Возвращает (статус пары h5 в VYBOR, строка full+ таблицы (а))."""
    spec = {(s, 5): (1.5, 1.5, 1.0) for s in ("T12_25kv100", "T12_25kpv100")}
    ctx = open_world(tmp_path, monkeypatch, spec, {**H.GOALS, "full_plus": {5: 0.093, 22: 0.855}})
    vyb = {r["h"]: r for r in table(ctx.krug_dir(8) / "VYBOR_K8.csv")}
    row = next(x for x in (ctx.krug_dir(8) / "OTCHET_KRUG_8.md").read_text(encoding="utf-8").splitlines() if x.startswith("| 5 | full+ |"))
    return vyb["5"]["status"], row


def test_status_is_computed_on_reading_a(tmp_path, monkeypatch):
    e = H.expected(1.5, 1.5, 1.0)
    assert e["full_a"] < 0.093 < e["full_b"]
    status, row = status_scenario(tmp_path, monkeypatch)
    assert status == "допущена" and row.endswith("| взята |") and "0,093" in row


def test_mutant_report_status_by_reading_b(tmp_path, monkeypatch):
    from models_v2.gl3v.xgbtik import st30_pravilo as R
    monkeypatch.setattr(R, "full_of", lambda r: r["full_b"])
    status, row = status_scenario(tmp_path, monkeypatch)
    assert status != "допущена" and not row.endswith("| взята |")


def test_second_open_is_repeat_view_not_attempt(tmp_path, monkeypatch):
    ctx = open_world(tmp_path, monkeypatch)
    assert RUN.otkryt(ctx, 8, DA, log=Q) == 0
    assert len(table(ctx.popytki)) == 18 and len(table(ctx.prosmotry)) == 16
    assert {r["primechanie"] for r in table(ctx.prosmotry)} == {"повторный просмотр"}


def test_peresobrat_adds_no_attempts_and_check_does_not_write(tmp_path, monkeypatch):
    ctx = open_world(tmp_path, monkeypatch)
    pop0 = ctx.popytki.read_bytes()
    assert RUN.peresobrat(ctx, 8, log=Q) == 0
    assert ctx.popytki.read_bytes() == pop0 and len(table(ctx.prosmotry)) == 16
    before = H.snapshot(ctx)
    assert RUN.check(ctx, 8, log=Q) == 0 and H.snapshot(ctx) == before
    (ctx.krug_dir(8) / "VYBOR_K8.csv").write_text("испорчено\n", encoding="utf-8")
    assert RUN.check(ctx, 8, log=Q) == 1 and H.snapshot(ctx) == before  # расхождение найдено, ничего не записано


def test_peresobrat_and_check_refuse_unopened_pairs_without_writes(tmp_path, monkeypatch):
    ctx, pkg = H.write_world(tmp_path, None, H.make_package())
    monkeypatch.setattr(RE, "PACKAGES", {pkg.name: pkg})
    before = H.snapshot(ctx)
    for fn in (RUN.peresobrat, RUN.check):
        with pytest.raises(K.Refusal, match="не открыты"):
            fn(ctx, 8, log=Q)
    assert H.snapshot(ctx) == before


def test_old_support_table_is_read_not_recomputed(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("kod,h,stupen,forma,okno,A,B,cel,otkl_A_pct,status\nП1,1,T12_18gp12,T2c30,full,0.3807,0.3808,0.39,-2.4,взята\nП1,1,T12_18gp12,T2c30,2019,0.2698,0.2698,0.27,-0.1,взята\n", encoding="utf-8")
    b, v, legend = O.old_support(p)
    assert b[0] == ["П1", "full", "0,390", "0,3807", "-2,4", "взята"] and v == [["П1", "0,3807", "0,3808", "0,2698"]] and legend == ["П1 = h1 T12_18gp12 · T2c30"]


def test_table_wider_than_60_refused():
    with pytest.raises(ValueError, match="шире 60"):
        O.table(["a"], [["x" * 70]])
