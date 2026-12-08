"""Круг 7 (Z10, К10), часть 0: сверка по записке XGBoost Г-002 (`sverka_x032`) и панели `panel_r7` (`rasshir7`).
Известные ответы на синтетике (sha256, разбор записки, подмена числа), мутация (д) «сверка сравнивает файл сам с собой»; настоящая сверка — по файлам копии XGBoost (нет файлов — тест пропускается)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import puti, rasshir7 as R7, sverka_x032 as S


def test_sha_sravnenie_izvestnyj_otvet_pravka_i_otsutstvie_faila(tmp_path):
    f = tmp_path / "A.parquet"
    f.write_bytes(b"abc")
    zs = {"A.parquet": puti.sha256(f), "B.parquet": "0" * 64}
    t = S.sha_sravnenie(zs, tmp_path).set_index("chislo")
    assert t.loc["A.parquet", "sovpalo"] and not t.loc["B.parquet", "sovpalo"]  # файла нет — не совпало
    f.write_bytes(b"abd")  # правка одного байта
    assert not S.sha_sravnenie(zs, tmp_path).set_index("chislo").loc["A.parquet", "sovpalo"]


def test_zapiska_sha_razbor_dvuh_strok_po_32(tmp_path, monkeypatch):
    z = tmp_path / "z.md"
    a, b = "a" * 32, "b" * 32
    z.write_text(f"XGB_BAZA_h1.parquet\n{a}\n{b}\nPLOHOJ.parquet\n{a}\nтекст\nOKON.parquet\n{b}\n{a}\n", encoding="utf-8")
    monkeypatch.setattr(S, "ZAPISKA", z)
    assert S.zapiska_sha() == {"XGB_BAZA_h1.parquet": a + b, "OKON.parquet": b + a}  # одна строка суммы — запись не берётся


def test_sravnit_okruglenie_do_6_znaka_i_podmena_chisla():
    zp = {"а": 0.377919, "б": 0.670719}
    ok = S.sravnit({"а": 0.3779192, "б": 0.6707188}, zp)  # 6-й знак совпадает
    assert ok["sovpalo"].all()
    bad = S.sravnit({"а": 0.377920, "б": 0.670719}, zp)  # отличие в 6-м знаке
    assert list(bad["sovpalo"]) == [False, True]
    assert not S.sravnit({}, zp)["sovpalo"].any()  # числа нет в фактах — не совпало


def test_derevya_izvestnyj_otvet():
    fk = {}
    for h in S.H:
        fk[f"версия h{h} full А до 2025"], fk[f"опора h{h} full А"] = 1.003, 1.0
        fk[f"версия h{h} т2019"], fk[f"опора h{h} т2019"] = 0.964, 1.0
    t = S.derevya(fk)
    assert (t["po_failam"].round(6)[t["chislo"].str.contains("full")] == 0.3).all()
    assert (t["po_failam"].round(6)[t["chislo"].str.contains("T2019")] == -3.6).all()
    assert list(t["sovpalo"]) == [True, False, False, True, False, False]  # записка: full 0,3 / 2,2 / 3,1; т2019 −3,6 / −1,8 / −3,1


@pytest.fixture(scope="module")
def fakty_real():
    if not (R7.X032.exists() and S.ZAPISKA.exists()):
        pytest.skip("нет файлов копии XGBoost")
    return S.fakty()


def test_real_sverka_vse_chisla_zapiski_sovpali_i_podmena_vidna(fakty_real):
    zp = S.chisla_zapiski()
    assert S.sravnit(fakty_real, zp)["sovpalo"].all()  # 21 число записки совпало до 6-го знака
    zp2 = dict(zp)
    zp2["версия h22 т2019"] += 1e-5  # подмена числа записки
    t = S.sravnit(fakty_real, zp2)
    assert list(t.loc[~t["sovpalo"], "chislo"]) == ["версия h22 т2019"]


def test_mutaciya_d_sverka_s_samim_soboj_ne_vidit_pravki_fajla(fakty_real, monkeypatch):
    fk = dict(fakty_real)
    fk["версия h1 full А до 2025"] += 1e-4  # «файл изменился»: число по файлам ушло от записки

    def vidit() -> bool:
        return not S.sravnit(fk, S.chisla_zapiski())["sovpalo"].all()

    assert vidit()  # настоящая сверка: число записки не равно числу по файлам
    with monkeypatch.context() as mp:
        mp.setattr(S, "chisla_zapiski", lambda: dict(fk))  # (д) «записка» берётся из тех же файлов — файл сравнивается сам с собой
        assert not vidit()  # вырожденная сверка расхождения не видит — тест выше на ней падает


def test_real_sha_i_opora_protiv_paneli(fakty_real):
    t = S.sha_sravnenie()
    assert len(t) >= 24 and t["sovpalo"].all()  # sha записки (24 файла) и 12 побайтных равенств с `ryady_x026`
    assert S.opora_protiv_paneli()["sovpalo"].all()


# ---- панели panel_r7 -------------------------------------------------------------------------------------------------------------------------
def test_po_klyuchu_izvestnyj_otvet_i_perepyutannyj_klyuch():
    p = pd.DataFrame(dict(ticker=["A", "B", "A"], date=pd.to_datetime(["2026-01-05", "2026-01-05", "2026-01-06"])))
    d = pd.DataFrame(dict(ticker=["A", "B"], date=pd.to_datetime(["2026-01-05", "2026-01-05"]), f=[1.0, 2.0]))
    r = R7.po_klyuchu(p, d)
    assert r[0] == 1.0 and r[1] == 2.0 and np.isnan(r[2])  # нет ключа — NaN, а не подстановка


def test_proverit_stolbcy_otkaz_na_nan_nule_i_izmenennom_starom(tmp_path, monkeypatch):
    old = pd.DataFrame(dict(ticker=["A", "A"], date=pd.to_datetime(["2020-01-02", "2020-01-03"]), f_harj=[1.0, 2.0]))
    (tmp_path / "PANEL_R_full_h22.parquet").parent.mkdir(exist_ok=True)
    old.to_parquet(tmp_path / "PANEL_R_full_h22.parquet")
    monkeypatch.setattr(R7, "PANEL_R", tmp_path)
    R7.proverit_stolbcy("full", 22, old.assign(f_xgb_opora_dev=[1e-4, 2e-4]))  # норма
    for bad in ([np.nan, 1e-4], [0.0, 1e-4], [-1.0, 1e-4]):
        with pytest.raises(ValueError):
            R7.proverit_stolbcy("full", 22, old.assign(f_xgb_opora_dev=bad))
    with pytest.raises(AssertionError):  # старый столбец изменён
        R7.proverit_stolbcy("full", 22, old.assign(f_harj=[1.0, 2.5], f_xgb_opora_dev=[1e-4, 2e-4]))
