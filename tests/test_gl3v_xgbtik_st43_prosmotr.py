"""ЗК-Л2 (st43_prosmotr): запись в журнал просмотров — дописывается, не дублируется, прежний префикс не меняется; номер записи не попадает в счёт кругов 8–11; неоткрытая пара — отказ."""
from __future__ import annotations

import hashlib

import pytest

from models_v2.gl3v.xgbtik import otchet_popytki as P, st43_prosmotr as X

OLD = "data_vremya;krug;stupen;forma;okna_otkryty;reshenie_vladeltsa;primechanie\n" + "".join(f"04.12.2026 16:52:34;{k};S{k};T2a;full;да;повторный просмотр\n" for k in (1, 8, 11))


def setup(tmp_path):
    pros, pop = tmp_path / "PROSMOTRY.csv", tmp_path / "POPYTKI.csv"
    pros.write_text(OLD, encoding="utf-8")
    pop.write_text("popytka;stupen;forma\n" + "".join(f"{i};{s};{f}\n" for i, (s, f, _) in enumerate(X.PAIRS, 1)), encoding="utf-8")
    prefix = (len(OLD.encode()), hashlib.sha256(OLD.encode()).hexdigest())
    return pros, pop, prefix


def test_write_appends_once_and_keeps_prefix(tmp_path):
    pros, pop, prefix = setup(tmp_path)
    rows = X.new_rows()
    assert X.write(pros, pop, rows) == 6 and X.write(pros, pop, rows) == 0, "повторная запись не дублирует"
    assert pros.read_bytes().startswith(OLD.encode()) and X.check(pros, pop, rows, prefix) == []
    assert len(P.read_table(pros)) == 3 + 6


def test_row_content_known_answer():
    rows = X.new_rows()
    assert [(r["stupen"], r["forma"]) for r in rows] == [("T12_18gp12", "T2c30"), ("T12_20v100", "T2c30"), ("T12_20v100", "T2a"), ("T19u25", "T2a"), ("T18gp_0", "T2c30"), ("T18gp_0", "T2a")]
    assert all("17 / 85 / 374" in r["primechanie"] and r["okna_otkryty"] == P.OPENED and r["data_vremya"].startswith("07.12.2026") for r in rows)


def test_krug_not_counted_in_circles_8_to_11(tmp_path):
    """Номер записи > 11: счёт «повторных просмотров ≤ N» кругов 8–11 не меняется (иначе `st30_run --check` красный)."""
    pros, pop, _ = setup(tmp_path)

    class C:
        popytki, prosmotry = pop, pros
    pop.write_text("popytka;krug;stupen;forma;data_vremya\n1;8;S8;T2a;x\n", encoding="utf-8")
    before = [P.counts(C, n)["povtory"] for n in (8, 9, 10, 11)]
    P.append_rows(pros, P.PROSMOTRY_HEAD, X.new_rows())
    assert [P.counts(C, n)["povtory"] for n in (8, 9, 10, 11)] == before
    P.append_rows(pros, P.PROSMOTRY_HEAD, X.new_rows(krug=8))  # мутант: номер круга 8 — счёт кругов 8–11 меняется
    assert [P.counts(C, n)["povtory"] for n in (8, 9, 10, 11)] != before


def test_unopened_pair_refused_before_write(tmp_path):
    pros, pop, _ = setup(tmp_path)
    pop.write_text("popytka;stupen;forma\n1;T12_18gp12;T2c30\n", encoding="utf-8")
    with pytest.raises(ValueError):
        X.write(pros, pop, X.new_rows())
    assert pros.read_text(encoding="utf-8") == OLD, "до записи: файл не тронут"


def test_check_detects_changed_prefix(tmp_path):
    pros, pop, prefix = setup(tmp_path)
    X.write(pros, pop, X.new_rows())
    pros.write_bytes(pros.read_bytes().replace(b"S8;", b"S9;", 1))  # прежняя строка изменена
    assert any("префикс" in b for b in X.check(pros, pop, X.new_rows(), prefix))
