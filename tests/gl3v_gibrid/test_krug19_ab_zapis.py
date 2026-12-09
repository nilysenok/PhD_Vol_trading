"""Круг 19, части А и Б (Z43): запись и сверка таблиц со столбцом `stupen` (`krug19_ab.zapis_ili_sverka`).
Причина расхождения `STROKI_AB.csv` при `--stupen vtoroj --check`: строки второй ступени дописывались к прочитанным из CSV строкам первой, и столбцы дат (`date`, `tp`) становились смесью строк и Timestamp; Timestamp писался как «ГГГГ-ММ-ДД 00:00:00»,
а сверка сравнивает с «ГГГГ-ММ-ДД» — расходились все строки дописанной ступени (103). Ответ известен: записанные ступени в любом порядке записи сверяются с тем, что записано, а в файле даты одного формата."""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug19_ab as M

T = pd.Timestamp


def tablica(sdvig: int, vremya: str = "00:00") -> dict:
    d = pd.DataFrame(dict(ticker=["AAA", "BBB", "CCC"], date=[T(f"2020-03-0{i + 1} {vremya}") for i in range(3)], tp=[T(f"2020-03-1{i + 1} {vremya}") for i in range(3)], x=[1.5 + sdvig, 2.5 + sdvig, 3.5 + sdvig], n=[1, 2, sdvig]))
    return dict(STROKI_AB=d)


def zapisat(tmp_path, *stupeni):
    for i, s in enumerate(stupeni):
        assert M.zapis_ili_sverka(tablica(i), {}, s, False, tmp_path / "t", tmp_path / "d") is True


def sverit(tmp_path, stupen: str, i: int) -> bool:
    return M.zapis_ili_sverka(tablica(i), {}, stupen, True, tmp_path / "t", tmp_path / "d")


@pytest.mark.parametrize("poryadok", [("pervyj", "vtoroj"), ("vtoroj", "pervyj")])
def test_obe_stupeni_sveryayutsya_posle_zapisi(tmp_path, poryadok):
    zapisat(tmp_path, *poryadok)
    assert all(sverit(tmp_path, s, i) for i, s in enumerate(poryadok))


def test_perezapis_pervoj_ne_lomaet_vtoruyu(tmp_path):
    zapisat(tmp_path, "pervyj", "vtoroj")
    assert M.zapis_ili_sverka(tablica(0), {}, "pervyj", False, tmp_path / "t", tmp_path / "d")
    assert sverit(tmp_path, "pervyj", 0) and sverit(tmp_path, "vtoroj", 1)


def test_daty_v_fajle_odnogo_formata(tmp_path):
    zapisat(tmp_path, "pervyj", "vtoroj")
    f = pd.read_csv(tmp_path / "t" / "STROKI_AB.csv", dtype=str)
    assert f["date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all() and f["tp"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()


def test_vremya_v_date_ne_teryaetsya(tmp_path):
    for i, s in enumerate(("pervyj", "vtoroj")):
        assert M.zapis_ili_sverka(tablica(i, "10:30"), {}, s, False, tmp_path / "t", tmp_path / "d")
    assert all(M.zapis_ili_sverka(tablica(i, "10:30"), {}, s, True, tmp_path / "t", tmp_path / "d") for i, s in enumerate(("pervyj", "vtoroj")))
    assert pd.read_csv(tmp_path / "t" / "STROKI_AB.csv")["date"].str.contains("10:30").all()


def test_nastoyashchee_raskhozhdenie_lovitsya(tmp_path):
    """Проверка не ослаблена: изменённое число или дата в пересчёте — расхождение."""
    zapisat(tmp_path, "pervyj", "vtoroj")
    assert not sverit(tmp_path, "vtoroj", 5)
    d = tablica(1)
    d["STROKI_AB"].loc[0, "date"] = T("2020-03-09")
    assert not M.zapis_ili_sverka(d, {}, "vtoroj", True, tmp_path / "t", tmp_path / "d")
