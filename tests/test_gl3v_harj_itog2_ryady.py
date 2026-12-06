"""HARJ-ITOG2: состав `ryady/`, формат как у образца `ITOG/ryady`, ряды = готовые ряды версии до 1e-12, числа выходов равны пересчёту из выложенных рядов (без движка и без сети).
Блок 11 (06.12.2026): базовая — `K14.L6250.J5-6-8-10-12.W62.U125` (ряды `CENTR/KANDIDAT`, таблицы `ITOG2/`); `K11.Jl15` — строка сравнения: её 24 файла в `ITOG2/ryady/` (sha прежние), таблицы — `SRAVN_K11/DVIZHOK_K11/`, ряды — `POD/K11`.
Всё, что проверялось для прежней базовой, проверяется для новой, а для K11.Jl15 — как строки сравнения (те же утверждения)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_itog2 import i2_b11 as B, i2_metr as M, i2_poteri as PT, i2_ryady as X, i2_spec as S, i2_vers_info as VI

pytestmark = pytest.mark.skipif(not (S.RYADY / "README.md").exists() or not (B.DATA[B.BASE] / f"{B.BASE}.h1.full.parquet").exists(), reason="итог ещё не собран (`--out`) или нет рядов базовой")
H = S.HORIZONS
NEW, OLD = B.BASE, B.OLD  # новая базовая; K11.Jl15 — строка сравнения
SRAVN = S.ROOT / "docs/plany/harj/SRAVN_K11"
DVK = SRAVN / "DVIZHOK_K11"


def tab(name: str, folder=None) -> pd.DataFrame:
    return pd.read_csv((folder or S.DOCS) / name, comment="#")


def files_of(vid: str) -> list:
    """24 файла версии: full и отдельный прогон 2019 (ряды), дневные потери full и T2019 — parquet и csv по горизонтам."""
    ext = ("parquet", "csv")
    return ([f(h, e, vid) for f in (X.name, X.name_t) for h in H for e in ext] + [PT.name(k, h, e, vid) for k in ("full", "T2019") for h in H for e in ext])


def full_series(vid: str, h: int) -> pd.DataFrame:
    """Готовый ряд full версии: K14 — `CENTR/KANDIDAT`, K11.Jl15 — `POD/K11`."""
    return pd.read_parquet(B.DATA[NEW] / f"{NEW}.h{h}.full.parquet" if vid == NEW else S.pod_series(h, "full"))


def t2019_series(vid: str, h: int) -> pd.DataFrame:
    return pd.read_parquet(B.DATA[NEW] / f"{NEW}.T2019_h{h}.parquet" if vid == NEW else S.pod_test(h))


def test_ryady_file_set_is_exact():
    got = sorted(p.name for p in S.RYADY.iterdir())
    want = sorted(["README.md"] + files_of(NEW) + files_of(OLD))  # README + 24 файла новой базовой + 24 файла K11.Jl15 = 49
    assert len(files_of(NEW)) == len(files_of(OLD)) == 24 and len(set(want)) == len(want) == 49 and got == want


@pytest.mark.parametrize("vid", [NEW, OLD])
def test_columns_and_dtypes_like_sample(vid):
    ref = pd.read_parquet(S.ITOG_DOCS / "ryady/HARJ_K5.k1-N-W6_h1.parquet")
    for h in H:
        d = pd.read_parquet(S.RYADY / X.name(h, "parquet", vid))
        assert list(d.columns) == list(ref.columns) == X.COLS and d.dtypes.equals(ref.dtypes)
        c = X.read_csv(S.RYADY / X.name(h, "csv", vid))
        pd.testing.assert_frame_equal(c[X.COLS], d[X.COLS], check_exact=False, rtol=1e-15, atol=0)  # csv и parquet — одни данные


@pytest.mark.parametrize("vid", [NEW, OLD])
def test_series_equal_ready_series_to_1e12(vid):
    for h in H:
        d = pd.read_parquet(S.RYADY / X.name(h, "parquet", vid))
        ref = full_series(vid, h).sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
        assert len(d) == len(ref) and (d["ticker"].to_numpy() == ref["ticker"].to_numpy()).all() and (d["date"].to_numpy() == ref["date"].to_numpy()).all()
        assert np.max(np.abs(d["f"].to_numpy() / ref["f"].to_numpy() - 1.0)) <= S.TOL and (d["repl"].to_numpy() == ref["repl"].to_numpy()).all()
        assert np.array_equal(d["rv"].to_numpy(), ref["rv"].to_numpy())


def test_readme_sha_equal_files_and_names_present():
    txt = (S.RYADY / "README.md").read_text(encoding="utf-8")
    lines = txt.splitlines()
    # определение (журнал, 16:35): sha256 — списком «файл — sha256» в блоке кода; каждый файл назван ровно один раз (все 48: 24 новой базовой и 24 K11.Jl15)
    for vid in (NEW, OLD):
        for n in files_of(vid):
            rows = [ln for ln in lines if ln.startswith(f"{n} — ")]
            assert len(rows) == 1, f"{n} назван в README {len(rows)} раз(а), нужно ровно один"
            assert rows[0] == f"{n} — {hashlib.sha256((S.RYADY / n).read_bytes()).hexdigest()}"
    assert len([ln for ln in lines if ln.startswith("HARJ_")]) == 48
    assert "`repl`" in txt and "заменён фильтром" in txt and "HARJ_K11.Jl15_h22.parquet" in txt and f"HARJ_{NEW}_h22.parquet" in txt
    assert "строка сравнения" in txt.lower() and VI.BASE_STATUS in txt  # K11.Jl15 названа строкой сравнения, новая — базовой по решению владельца


def test_output_numbers_equal_recomputation_from_ryady_base():
    c, tk, g = tab("PERIOD_CHISLA.csv"), tab("PERIOD_BUMAGI.csv"), tab("USTOJCH_GOD.csv")
    fl, goda = tab("PERIOD_FILTR.csv"), tab("GODA.csv")
    for h in H:
        d = pd.read_parquet(S.RYADY / X.name(h, "parquet", NEW))
        q = M.m17(d)
        assert c[(c["h"] == h) & (c["число"] == "full")]["до_2025"].iloc[0] == pytest.approx(q, rel=1e-12)
        assert tk[(tk["бумага"] == "М17") & (tk["h"] == h)]["до_2025"].iloc[0] == pytest.approx(q, rel=1e-12)
        assert tk[(tk["бумага"] == "AFLT") & (tk["h"] == h)]["до_2025"].iloc[0] == pytest.approx(float(M.per_ticker(d)["AFLT"]), rel=1e-12)
        wy = M.without_year(M.loss_table(d))
        row = g[(g["фильтр"] == "с фильтром") & (g["исключено"] == 2022)].iloc[0]
        assert row[f"F{h}"] == pytest.approx(wy[2022], rel=1e-12)
        assert int(fl[(fl["h"] == h) & (fl["период"] == "до 2025")]["замен"].iloc[0]) == int(d["repl"].sum())
        assert int(fl[(fl["h"] == h) & (fl["период"] == "до 2025")]["прогнозов"].iloc[0]) == len(d)
        gy = goda[(goda["h"] == h) & (goda["год"].astype(str) == "2022")].iloc[0]  # год 2022 по рядам равен GODA.csv
        assert gy["по_бумагам_М17_года"] == pytest.approx(M.m17(d, years=[2022]), rel=1e-12)
    t = t2019_series(NEW, 1)
    assert c[(c["h"] == 1) & (c["число"] == "тест 2019")]["до_2025"].iloc[0] == pytest.approx(M.m17(t, years=[S.TEST_YEAR]), rel=1e-12)


def test_output_numbers_equal_recomputation_from_ryady_k11_comparison():
    sv, tk, g = tab("SVOD.csv", DVK).iloc[0], tab("TIKERY.csv", DVK), tab("USTOJCH_GOD.csv", DVK)
    for h in H:
        d = pd.read_parquet(S.RYADY / X.name(h, "parquet", OLD))
        q = M.m17(d)
        assert sv[f"full_h{h}"] == pytest.approx(q, rel=1e-12) and tk[tk["бумага"] == "М17"][f"h{h}_full"].iloc[0] == pytest.approx(q, rel=1e-12)
        assert tk[tk["бумага"] == "AFLT"][f"h{h}_full"].iloc[0] == pytest.approx(float(M.per_ticker(d)["AFLT"]), rel=1e-12)
        wy = M.without_year(M.loss_table(d))
        row = g[(g["фильтр"] == "с фильтром") & (g["исключено"] == 2022)].iloc[0]
        assert row[f"F{h}"] == pytest.approx(wy[2022], rel=1e-12)
        assert int(tab("FILTR_M17.csv", DVK).query(f"h == {h} and окно == 'full'")["замен"].iloc[0]) == int(d["repl"].sum())
    t = pd.read_parquet(S.pod_test(1))
    assert sv["тест2019_h1"] == pytest.approx(M.m17(t, years=[S.TEST_YEAR]), rel=1e-12)


def test_head_numbers_and_d_consistent_base():
    c, pd_ = tab("PERIOD_CHISLA.csv"), tab("PERIOD_D.csv")
    F = {h: c[(c["h"] == h) & (c["число"] == "full")]["до_2025"].iloc[0] for h in H}
    T = {h: c[(c["h"] == h) & (c["число"] == "тест 2019")]["до_2025"].iloc[0] for h in H}
    r = pd_[pd_["чтение_период"] == "чтение А, до 2025"].iloc[0]
    D = r["D_%"]
    assert D == pytest.approx(S.dist(F, T), rel=1e-12) and D <= 2.0 and S.band(D) == 3  # как у прежней базовой: все шесть отклонений в ±2 %
    assert int(r["планка"]) == 1 and D <= 1.5  # планка блока 8: D 1,43 % — в ±1,5 % (планка 1); у прежней базовой D = 2,00 % — планка 0
    first = (S.DOCS / "ITOG.md").read_text(encoding="utf-8").splitlines()[0]
    assert NEW in first and f"D = {D:.6f} %" in first and VI.BASE_STATUS in first
    st = VI.stupeni(NEW)  # запись круга 14 — шесть знаков чисел, D совпадает до записи
    assert D == pytest.approx(float(st["D_%"]), abs=3e-4)


def test_head_numbers_and_d_consistent_k11_comparison():
    sv = tab("SVOD.csv", DVK).iloc[0]
    F = {h: sv[f"full_h{h}"] for h in H}
    T = {h: sv[f"тест2019_h{h}"] for h in H}
    assert sv["D_%"] == pytest.approx(S.dist(F, T), rel=1e-12) and sv["D_%"] <= 2.0 and S.band(sv["D_%"]) == 3
    first = (SRAVN / "ITOG.md").read_text(encoding="utf-8").splitlines()[0]
    assert OLD in first and f"D прежней базовой ({sv['D_%']:.2f} %".replace(".", ",") in first and "потолок" in first
    st = S.stupeni_row()
    assert sv["D_%"] == pytest.approx(float(st["D_%"]), rel=1e-12)  # = STUPENI.csv круга 11
