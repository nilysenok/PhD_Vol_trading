"""HARJ-ITOG2: ряды отдельного прогона теста 2019 в `ryady/` (`HARJ_K11.Jl15_T2019_h*`): М17 строк `test2019` и `val2018` из файла равны контрольным числам; файл — не срез рядов full; csv = parquet;
sha256 в README = фактические; в обучении нет дат после 31.12.2017 (по панели: число обучающих пар `n_train` не превосходит число пар панели с датой и целью ≤ 31.12.2017 и далеко от числа пар до конца 2018). Без движка и без сети."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_itog2 import i2_metr as M, i2_ryady as X, i2_spec as S

pytestmark = pytest.mark.skipif(not (S.RYADY / X.name_t(1, "parquet")).exists(), reason="ряды теста 2019 ещё не выложены (`--out`)")
H = S.HORIZONS
TEST = {1: 0.300500, 5: 0.406838, 22: 0.464379}
VAL = {1: 0.3468, 5: 0.4187, 22: 0.4255}


def rd(h: int, ext: str = "parquet") -> pd.DataFrame:
    p = S.RYADY / X.name_t(h, ext)
    return pd.read_parquet(p) if ext == "parquet" else X.read_csv(p)


def m17_rol(d: pd.DataFrame, rol: str, year: int) -> float:
    return M.m17(d[d["rol"] == rol], years=[year])


def test_m17_of_file_rows_equals_control_numbers():
    for h in H:
        d = rd(h)
        assert round(m17_rol(d, "test2019", S.TEST_YEAR), 6) == TEST[h]
        assert round(m17_rol(d, "val2018", S.VAL_YEAR), 4) == VAL[h]


def test_schema_and_roles():
    ref = pd.read_parquet(S.RYADY / X.name(1, "parquet"))
    for h in H:
        d = rd(h)
        assert list(d.columns) == X.COLS + ["rol"] and d[X.COLS].dtypes.equals(ref.dtypes)
        assert (d["step"] == S.TEST_YEAR).all() and sorted(d["rol"].unique()) == ["test2019", "val2018"]
        assert (d["rol"] == d["date"].dt.year.map({2018: "val2018", 2019: "test2019"})).all()  # год по дате прогноза
        assert d["ticker"].nunique() == 17 and len(d) == 8602


def test_test_file_is_not_a_slice_of_full_series():
    for h in H:
        t, f = rd(h), pd.read_parquet(S.RYADY / X.name(h, "parquet"))
        sl = f[f["date"].dt.year.isin([2018, 2019]) & (f["date"] >= "2018-01-01")]
        k = ["ticker", "date"]
        m = t.merge(sl, on=k, suffixes=("", "_full"))
        assert len(m) > 0 and not np.allclose(m["f"], m["f_full"], rtol=1e-9)  # отдельная оценка ≠ скользящая
        assert abs(m17_rol(t, "test2019", S.TEST_YEAR) - M.m17(f, years=[S.TEST_YEAR])) > 1e-5  # на данных разница мала (h1: 0.300500 против 0.300424), но не нулевая


def test_mutant_slice_of_full_breaks_control_numbers():
    """Мутант «ряд теста — срез общего ряда»: подмена `f` значениями full на тех же ключах не даёт контрольных чисел."""
    for h in H:
        t, f = rd(h), pd.read_parquet(S.RYADY / X.name(h, "parquet"))
        m = t.drop(columns="f").merge(f[["ticker", "date", "f"]], on=["ticker", "date"], how="inner")
        assert round(m17_rol(m, "test2019", S.TEST_YEAR), 6) != TEST[h]


def test_csv_equals_parquet():
    for h in H:
        d, c = rd(h), rd(h, "csv")
        pd.testing.assert_frame_equal(c[X.COLS_T], d[X.COLS_T], check_exact=False, rtol=1e-15, atol=0, check_dtype=False)


def test_readme_sha_equal_files():
    txt = (S.RYADY / "README.md").read_text(encoding="utf-8")
    lines = txt.splitlines()
    # определение (журнал, 16:35): sha256 — списком «файл — sha256» в блоке кода; каждый файл назван ровно один раз
    for h in H:
        for e in ("parquet", "csv"):
            p = S.RYADY / X.name_t(h, e)
            rows = [ln for ln in lines if ln.startswith(f"{p.name} — ")]
            assert len(rows) == 1, f"{p.name} назван в README {len(rows)} раз(а), нужно ровно один"
            assert rows[0] == f"{p.name} — {hashlib.sha256(p.read_bytes()).hexdigest()}"
    assert "val2018" in txt and "test2019" in txt and "8602" in txt


def test_training_has_no_dates_after_2017():
    """Из имеющихся данных: у каждой бумаги `n_train` (число обучающих пар движка) ≤ числа пар панели с датой в [2014-01-01, 2017-12-31] и целью ≤ 31.12.2017 (разница — дефектные пары и пары без полных окон, ≤ 44),
    а пар с датой и целью до конца 2018 было бы больше на ≥ 275: обучение на 2018 дало бы n_train выше потолка. Сами границы движок проверяет на каждом прогоне (`split_check`)."""
    from models_v2.gl3v.harj_k3 import k3_dvizhok as D  # noqa: PLC0415

    p = D.load_panel("full")
    for h in H:
        n = pd.read_parquet(S.test_out(h)).groupby("ticker")["n_train"].agg(["min", "max"])
        assert (n["min"] == n["max"]).all()
        ok = np.isfinite(p[f"y{h}"]) & p[f"tp{h}"].notna() & (p["date"] >= "2014-01-01")
        cut = p[ok & (p["date"] <= "2017-12-31") & (p[f"tp{h}"] <= "2017-12-31")].groupby("ticker").size()
        wide = p[ok & (p["date"] <= "2018-12-31") & (p[f"tp{h}"] <= "2018-12-31")].groupby("ticker").size()
        gap = cut.reindex(n.index) - n["max"]
        assert (gap >= 0).all() and (gap <= 44).all() and (wide.reindex(n.index) - n["max"] >= 275).all()
    t = rd(1)
    assert t["date"].min() >= pd.Timestamp("2018-01-01")  # строки прогноза — только после конца обучения
