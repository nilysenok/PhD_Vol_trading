"""HARJ-ITOG2: состав `ryady/`, формат как у образца `ITOG/ryady`, ряды = `POD/K11` до 1e-12, числа выходов равны пересчёту из выложенных рядов (без движка и без сети)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_itog2 import i2_metr as M, i2_ryady as X, i2_spec as S

pytestmark = pytest.mark.skipif(not (S.RYADY / "README.md").exists(), reason="итог ещё не собран (`--out`)")
H = S.HORIZONS


def tab(name: str) -> pd.DataFrame:
    return pd.read_csv(S.DOCS / name, comment="#")


def test_ryady_file_set_is_exact():
    got = sorted(p.name for p in S.RYADY.iterdir())
    want = sorted(["README.md"] + [f(h, e) for f in (X.name, X.name_t) for h in H for e in ("parquet", "csv")]  # 13 файлов: full и отдельный прогон теста 2019
                  + [f"HARJ_K11.Jl15_POTERI_{k}_h{h}.{e}" for k in ("full", "T2019") for h in H for e in ("parquet", "csv")])  # + 12 файлов дневных потерь = 25
    assert len(want) == 25 and got == want


def test_columns_and_dtypes_like_sample():
    ref = pd.read_parquet(S.ITOG_DOCS / "ryady/HARJ_K5.k1-N-W6_h1.parquet")
    for h in H:
        d = pd.read_parquet(S.RYADY / X.name(h, "parquet"))
        assert list(d.columns) == list(ref.columns) == X.COLS and d.dtypes.equals(ref.dtypes)
        c = X.read_csv(S.RYADY / X.name(h, "csv"))
        pd.testing.assert_frame_equal(c[X.COLS], d[X.COLS], check_exact=False, rtol=1e-15, atol=0)  # csv и parquet — одни данные


def test_series_equal_pod_k11_to_1e12():
    for h in H:
        d = pd.read_parquet(S.RYADY / X.name(h, "parquet"))
        ref = pd.read_parquet(S.pod_series(h, "full")).sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
        assert len(d) == len(ref) and (d["ticker"].to_numpy() == ref["ticker"].to_numpy()).all() and (d["date"].to_numpy() == ref["date"].to_numpy()).all()
        assert np.max(np.abs(d["f"].to_numpy() / ref["f"].to_numpy() - 1.0)) <= S.TOL and (d["repl"].to_numpy() == ref["repl"].to_numpy()).all()
        assert np.array_equal(d["rv"].to_numpy(), ref["rv"].to_numpy())


def test_readme_sha_equal_files_and_names_present():
    txt = (S.RYADY / "README.md").read_text(encoding="utf-8")
    lines = txt.splitlines()
    # определение (журнал, 16:35): sha256 — списком «файл — sha256» в блоке кода; каждый файл назван ровно один раз
    for h in H:
        for e in ("parquet", "csv"):
            p = S.RYADY / X.name(h, e)
            rows = [ln for ln in lines if ln.startswith(f"{p.name} — ")]
            assert len(rows) == 1, f"{p.name} назван в README {len(rows)} раз(а), нужно ровно один"
            assert rows[0] == f"{p.name} — {hashlib.sha256(p.read_bytes()).hexdigest()}"
    assert "`repl`" in txt and "признак замены" in txt and "HARJ_K11.Jl15_h22.parquet" in txt


def test_output_numbers_equal_recomputation_from_ryady():
    sv, tk, g = tab("SVOD.csv").iloc[0], tab("TIKERY.csv"), tab("USTOJCH_GOD.csv")
    for h in H:
        d = pd.read_parquet(S.RYADY / X.name(h, "parquet"))
        q = M.m17(d)
        assert sv[f"full_h{h}"] == pytest.approx(q, rel=1e-12) and tk[tk["бумага"] == "М17"][f"h{h}_full"].iloc[0] == pytest.approx(q, rel=1e-12)
        assert tk[tk["бумага"] == "AFLT"][f"h{h}_full"].iloc[0] == pytest.approx(float(M.per_ticker(d)["AFLT"]), rel=1e-12)
        wy = M.without_year(M.loss_table(d))
        row = g[(g["фильтр"] == "с фильтром") & (g["исключено"] == 2022)].iloc[0]
        assert row[f"F{h}"] == pytest.approx(wy[2022], rel=1e-12)
        assert int(tab("FILTR_M17.csv").query(f"h == {h} and окно == 'full'")["замен"].iloc[0]) == int(d["repl"].sum())
    t = pd.read_parquet(S.pod_test(1))
    assert sv["тест2019_h1"] == pytest.approx(M.m17(t, years=[S.TEST_YEAR]), rel=1e-12)


def test_head_numbers_and_d_consistent():
    sv = tab("SVOD.csv").iloc[0]
    F = {h: sv[f"full_h{h}"] for h in H}
    T = {h: sv[f"тест2019_h{h}"] for h in H}
    assert sv["D_%"] == pytest.approx(S.dist(F, T), rel=1e-12) and sv["D_%"] <= 2.0 and S.band(sv["D_%"]) == 3
    first = (S.DOCS / "ITOG.md").read_text(encoding="utf-8").splitlines()[0]
    assert S.SEL_ID in first and f"D = {sv['D_%']:.6f} %" in first and f"{2.0 - sv['D_%']:.6f} п.п." in first
    st = S.stupeni_row()
    assert sv["D_%"] == pytest.approx(float(st["D_%"]), rel=1e-12)  # = STUPENI.csv круга 11
