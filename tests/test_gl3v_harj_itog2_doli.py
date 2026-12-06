"""HARJ-ITOG2: доли заменённых прогнозов (`FILTR_DOLI.csv`) и два чтения чисел (`CHTENIE.csv`) — известный ответ на синтетике с руками посчитанными числами; мутанты (копия модуля с одной подложенной правкой в памяти) обязаны падать:
знаменатель только rv > 0; год по дате цели; М17 «без замен» = М17 с фильтром; доля в долях, а не в процентах; чтение Б без отсечки по цели; отклонения А и Б местами. Сети и боевых данных нет."""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_h1.kit import load_mutant
from models_v2.gl3v.harj_itog2 import i2_chtenie as C, i2_filtr as F, i2_poteri as P, i2_ryady as X, i2_spec as S

LAM = 0.5  # F = ŷ²
LC, LA = 3 - np.log(4), np.log(4) - 0.75  # QLIKE строки, rv = 1: замена f = 0.25 (r = 4) и без замены f = 4 (r = 0.25)
FILTR, CHT = "models_v2.gl3v.harj_itog2.i2_filtr", "models_v2.gl3v.harj_itog2.i2_chtenie"


def killed(check, *args) -> bool:
    try:
        check(*args)
    except Exception:  # noqa: BLE001 — любой отказ проверки = мутант пойман
        return True
    return False


def synth() -> dict:
    """17 бумаг × годы 2017–2025 × 4 строки в год (01-10, 01-11, 01-12 с целью на день позже; 12-30 с целью 03.01 следующего года); rv = 1, ŷ = 1, f = 1 (потеря 0).
    Замены (ŷ = 2 выше максимума 1.2, f = 0.25): T00 в 2022 году — 01-10, 01-11, 12-30 (цель уже 2023 год); T02 — 2019-01-10. Строка T01 2025-01-12 — rv = 0 (в знаменателе доли, в М17 нет)."""
    rows = []
    for k in range(17):
        for y in S.YEARS:
            for md, tp in (("01-10", f"{y}-01-11"), ("01-11", f"{y}-01-12"), ("01-12", f"{y}-01-13"), ("12-30", f"{y + 1}-01-03")):
                rows.append({"ticker": f"T{k:02d}", "date": pd.Timestamp(f"{y}-{md}"), "tp": pd.Timestamp(tp), "rv": 1.0, "yhat": 1.0, "lo": 0.8, "hi": 1.2, "mean": 0.5, "repl": False, "f": 1.0})
    d = pd.DataFrame(rows)
    hit = ((d["ticker"] == "T00") & (d["date"].isin(pd.to_datetime(["2022-01-10", "2022-01-11", "2022-12-30"])))) | ((d["ticker"] == "T02") & (d["date"] == "2019-01-10"))
    d.loc[hit, ["repl", "yhat", "f"]] = [True, 2.0, 0.25]
    d.loc[(d["ticker"] == "T01") & (d["date"] == "2025-01-12"), "rv"] = 0.0
    assert int(d["repl"].sum()) == 4
    t = d[d["date"].dt.year.isin([2018, 2019])].reset_index(drop=True)
    return {(k, h): v for h in S.HORIZONS for k, v in (("full", d), ("test", t))}


def row(tab: pd.DataFrame, h: int, per: str) -> pd.Series:
    r = tab[(tab["h"] == h) & (tab["период"] == per) & (tab["окно"] == "full")]
    assert len(r) == 1
    return r.iloc[0]


def check_doli(mod) -> None:
    for h in S.HORIZONS:
        tab = mod.doli_table(synth(), LAM)
        y22, y19, y25, win, tst = row(tab, h, "2022"), row(tab, h, "2019"), row(tab, h, "2025"), row(tab, h, "2017–2025"), tab[(tab["h"] == h) & (tab["окно"] == "тест 2019")].iloc[0]
        assert (y22["прогнозов"], y22["замен"]) == (68, 3) and y22["доля_замен_%"] == pytest.approx(100 * 3 / 68, rel=1e-12)  # замена 30.12.2022 с целью в 2023 году — в 2022
        assert row(tab, h, "2023")["замен"] == 0
        assert y22["М17_с_фильтром"] == pytest.approx(0.75 * LC / 17, rel=1e-12) and y22["М17_без_замен_А"] == pytest.approx(0.75 * LA / 17, rel=1e-12)
        assert (y19["прогнозов"], y19["замен"]) == (68, 1) and y19["М17_с_фильтром"] == pytest.approx(0.25 * LC / 17, rel=1e-12)
        assert (y25["прогнозов"], y25["замен"], y25["строк_rv_не_больше_0"]) == (68, 0, 1) and y25["доля_замен_%"] == 0.0  # строка rv = 0 — в знаменателе (68, не 67)
        assert (win["прогнозов"], win["замен"]) == (612, 4) and win["доля_замен_%"] == pytest.approx(100 * 4 / 612, rel=1e-12)
        assert win["М17_с_фильтром"] == pytest.approx(4 * LC / 36 / 17, rel=1e-12) and win["М17_без_замен_А"] == pytest.approx(4 * LA / 36 / 17, rel=1e-12)
        assert (tst["период"], tst["прогнозов"], tst["замен"]) == ("2019", 68, 1) and tst["М17_с_фильтром"] == pytest.approx(0.25 * LC / 17, rel=1e-12)
        assert tst["М17_без_замен_А"] == pytest.approx(0.25 * LA / 17, rel=1e-12)
    assert len(tab) == len(S.HORIZONS) * (len(S.YEARS) + 2)  # на горизонт: девять лет, окно 2017–2025, тест 2019


def test_doli_known_answer():
    check_doli(F)


MUT = {
    "знаменатель_только_rv_больше_0": ('n, z = int(len(d)), int(d["repl"].sum())', 'n, z = int((d["rv"] > 0).sum()), int(d["repl"].sum())'),
    "год_по_дате_цели": ('d[yr == y], vs["с"].iloc[i], vs["А"].iloc[i]', 'd[pd.to_datetime(d["tp"]).dt.year == y], vs["с"].iloc[i], vs["А"].iloc[i]'),
    "без_замен_равно_с_фильтром": ('d[yr == y], vs["с"].iloc[i], vs["А"].iloc[i]', 'd[yr == y], vs["с"].iloc[i], vs["с"].iloc[i]'),
    "доля_в_долях_а_не_процентах": ("100.0 * z / n if n", "1.0 * z / n if n"),
}


@pytest.mark.parametrize("tag", list(MUT))
def test_doli_mutants_are_killed(tag):
    old, new = MUT[tag]
    assert killed(check_doli, load_mutant(FILTR, old, new, tag))


def check_chtenie(mod) -> None:
    t = mod.table(synth()).set_index("число")
    a, b = 4 * LC / 36 / 17, 4 * LC / 35 / 17  # А — все строки окна; Б — без 17 строк 30.12.2025 с целью 03.01.2026 (потеря 0)
    for h in S.HORIZONS:
        r = t.loc[f"h{h} full"]
        assert r["чтение_А"] == pytest.approx(a, rel=1e-12) and r["чтение_Б"] == pytest.approx(b, rel=1e-12) and r["Б_минус_А"] == pytest.approx(b - a, rel=1e-12)
        assert r["строк_отброшено_Б"] == 17
        assert r["откл_А_%"] == pytest.approx(100 * (a / S.FULL_GOAL[h] - 1), rel=1e-12) and r["откл_Б_%"] == pytest.approx(100 * (b / S.FULL_GOAL[h] - 1), rel=1e-12)
        q = t.loc[f"h{h} т2019"]
        assert q["чтение_А"] == q["чтение_Б"] == pytest.approx(0.25 * LC / 17, rel=1e-12) and q["строк_отброшено_Б"] == 0  # отсечка по цели в тесте ничего не убирает
    da, db = mod.dist_both(mod.table(synth()))
    assert da == pytest.approx(t["откл_А_%"].abs().max(), rel=1e-12) and db == pytest.approx(t["откл_Б_%"].abs().max(), rel=1e-12)


def test_chtenie_known_answer():
    check_chtenie(C)


CMUT = {
    "чтение_Б_без_отсечки": ('fb[h] = M.m17(d[pd.to_datetime(d["tp"]) <= CUT])', "fb[h] = M.m17(d)"),
    "отклонения_А_и_Б_местами": ("da, db = S.deviations(fa, ta), S.deviations(fb, tb)", "da, db = S.deviations(fb, tb), S.deviations(fa, ta)"),
}


@pytest.mark.parametrize("tag", list(CMUT))
def test_chtenie_mutants_are_killed(tag):
    old, new = CMUT[tag]
    assert killed(check_chtenie, load_mutant(CHT, old, new, tag))


# --- `--check` покрывает файлы потерь: подмена в копии файлов (рядов на диске не трогаем) даёт расхождение с именем файла ---
REAL = (S.RYADY / P.name("full", 22, "csv")).exists()


@pytest.fixture(scope="module")
def real_z():
    """Ряды прогнозов с диска в роли «рядов движка» (значения те же, что у пересборки с точностью 1e-15)."""
    return ({h: pd.read_parquet(S.RYADY / X.name(h, "parquet")) for h in S.HORIZONS}, {h: pd.read_parquet(S.RYADY / X.name_t(h, "parquet")) for h in S.HORIZONS})


@pytest.fixture
def copy(tmp_path):
    for k in P.KINDS:
        for h in S.HORIZONS:
            for e in ("parquet", "csv"):
                shutil.copy(S.RYADY / P.name(k, h, e), tmp_path / P.name(k, h, e))
    return tmp_path


def _edit(folder, kind, h, ext, fn):
    p = folder / P.name(kind, h, ext)
    d = P.read(kind, h, ext, folder)
    fn(d)
    d.to_parquet(p, index=False) if ext == "parquet" else d.to_csv(p, index=False, date_format="%Y-%m-%d")
    return p.name


def _set(col, i, v):
    return lambda d: d.__setitem__(col, d[col].where(d.index != i, v))


TAMPER = {
    "loss_в_csv_сдвинут": ("full", 5, "csv", _set("loss", 100, 0.5)),
    "loss_по_формуле_f_к_rv": ("T2019", 5, "parquet", lambda d: d.__setitem__("loss", np.where(d["rv"] > 0, (d["f"] / d["rv"]) - np.log(d["f"] / d["rv"]) - 1, np.nan))),
    "v_m17_строка_выключена": ("full", 22, "parquet", _set("v_m17", 0, False)),
    "tp_le_2025_всегда_да": ("full", 1, "parquet", lambda d: d.__setitem__("tp_le_2025", True)),
    "v_m17_теста_по_строкам_val2018": ("T2019", 1, "csv", lambda d: d.__setitem__("v_m17", d["rol"] == "val2018")),
}


@pytest.mark.skipif(not REAL, reason="файлы потерь ещё не выложены (`--out`)")
def test_bad_files_clean_copy_passes(copy, real_z):
    assert P.bad_files(*real_z, folder=copy) == []


@pytest.mark.skipif(not REAL, reason="файлы потерь ещё не выложены (`--out`)")
@pytest.mark.parametrize("tag", list(TAMPER))
def test_bad_files_catches_tampering(tag, copy, real_z):
    kind, h, ext, fn = TAMPER[tag]
    name = _edit(copy, kind, h, ext, fn)
    assert any(name in s for s in P.bad_files(*real_z, folder=copy)), tag


@pytest.mark.skipif(not REAL, reason="файлы потерь ещё не выложены (`--out`)")
def test_bad_files_catches_missing_file(copy, real_z):
    (copy / P.name("full", 5, "parquet")).unlink()
    assert any("нет файла" in s and "POTERI_full_h5.parquet" in s for s in P.bad_files(*real_z, folder=copy))
