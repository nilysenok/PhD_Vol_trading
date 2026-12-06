"""HARJ-ITOG2: файлы дневных потерь `ITOG2/ryady/HARJ_K11.Jl15_POTERI_{full,T2019}_h{1,5,22}.{parquet,csv}` — тесты по схеме задания (К3, п. 2), не по реализации.

Формула QLIKE строки (определение — `models_v2/gl3v/common/evalq.py::qlike`, через `harj_itog/it_metr.py`; текст проекта `docs/plany/harj/GLAVA3/GLAVA3.md`, таблицы 3.1–3.5:
«QLIKE (r − ln r − 1, r = RV/F)»):  r = rv / f;  loss = r − ln r − 1;  при rv ≤ 0 — NaN. Здесь пересчитывается своей записью, без вызова функций пакета.

Схема: столбцы `ticker, date, tp, f, rv, step, repl, loss, god, v_m17, tp_le_2025` (+ `rol` последним у T2019); строки и порядок — как в рядах прогнозов
`HARJ_K11.Jl15_h*` / `HARJ_K11.Jl15_T2019_h*`; `god` — год даты прогноза; `v_m17` — full: год даты 2017–2025 и rv > 0, T2019: rol == test2019 и rv > 0;
`tp_le_2025` — tp ≤ 31.12.2025 (чтение Б). Мутанты работают на копии эталона, собранного тестом из рядов прогнозов по схеме; файлы проекта не меняются.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RYADY = Path(__file__).resolve().parents[1] / "docs/plany/harj/ITOG2/ryady"
H = (1, 5, 22)
KINDS = ("full", "T2019")
BASE_COLS = ["ticker", "date", "tp", "f", "rv", "step", "repl"]
NEW_COLS = ["loss", "god", "v_m17", "tp_le_2025"]
COLS = {"full": BASE_COLS + NEW_COLS, "T2019": BASE_COLS + NEW_COLS + ["rol"]}
M17_A = {"full": {1: 0.488425, 5: 0.725221, 22: 0.882000}, "T2019": {1: 0.300500, 5: 0.406838, 22: 0.464379}}
M17_B = {1: 0.488591, 5: 0.725761, 22: 0.884785}  # чтение Б: full без строк с tp позже 31.12.2025
N_TP_2026 = {1: 17, 5: 85, 22: 374}
LAST_DATE = pd.Timestamp("2026-02-03")  # основная панель кончается 03.02.2026
END_2025 = pd.Timestamp("2025-12-31")


def poteri_name(kind: str, h: int, ext: str) -> str:
    return f"HARJ_K11.Jl15_POTERI_{kind}_h{h}.{ext}"


def series_name(kind: str, h: int) -> str:
    return f"HARJ_K11.Jl15_h{h}.parquet" if kind == "full" else f"HARJ_K11.Jl15_T2019_h{h}.parquet"


def read_poteri(kind: str, h: int, ext: str) -> pd.DataFrame:
    p = RYADY / poteri_name(kind, h, ext)
    assert p.exists(), f"файла нет: {p.name}"
    if ext == "parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p, parse_dates=["date", "tp"], float_precision="round_trip")


def read_series(kind: str, h: int) -> pd.DataFrame:
    return pd.read_parquet(RYADY / series_name(kind, h))


def qlike(rv, f):
    """QLIKE = r − ln r − 1, r = rv / f; NaN при rv ≤ 0 (своя запись формулы)."""
    rv, f = np.asarray(rv, dtype=float), np.asarray(f, dtype=float)
    out = np.full(rv.shape, np.nan)
    ok = rv > 0
    r = rv[ok] / f[ok]
    out[ok] = r - np.log(r) - 1.0
    return out


def oracle(kind: str, h: int) -> pd.DataFrame:
    """Эталон файла потерь, собранный из ряда прогнозов строго по схеме задания (для мутантов и положительного контроля)."""
    d = read_series(kind, h).copy()
    d["loss"] = qlike(d["rv"], d["f"])
    d["god"] = d["date"].dt.year.astype("int64")
    if kind == "full":
        d["v_m17"] = d["god"].between(2017, 2025) & (d["rv"] > 0)
    else:
        d["v_m17"] = (d["rol"] == "test2019") & (d["rv"] > 0)
    d["tp_le_2025"] = d["tp"] <= END_2025
    cols = COLS[kind]
    return d[cols]


# ---- проверочные функции: каждая падает AssertionError на нарушении ----

def check_columns(d: pd.DataFrame, kind: str):
    assert list(d.columns) == COLS[kind], f"столбцы/порядок: {list(d.columns)}"
    t = d.dtypes
    assert t["ticker"] == object and str(t["date"]) == "datetime64[ns]" and str(t["tp"]) == "datetime64[ns]"
    assert str(t["f"]) == "float64" and str(t["rv"]) == "float64" and str(t["loss"]) == "float64"
    assert str(t["step"]) == "int64" and t["repl"] == bool and t["v_m17"] == bool and t["tp_le_2025"] == bool
    assert pd.api.types.is_integer_dtype(t["god"]), f"god: {t['god']}"
    if kind == "T2019":
        assert t["rol"] == object


def check_rows(d: pd.DataFrame, ref: pd.DataFrame, kind: str):
    """Строки и порядок как в ряду прогнозов; семь столбцов (у T2019 и rol) равны побитно."""
    assert len(d) == len(ref), f"строк {len(d)} вместо {len(ref)}"
    cols = BASE_COLS + (["rol"] if kind == "T2019" else [])
    for c in cols:
        a, b = d[c].to_numpy(), ref[c].to_numpy()
        assert np.array_equal(a, b), f"столбец {c} не равен ряду прогнозов"


def check_loss(d: pd.DataFrame):
    exp = qlike(d["rv"], d["f"])
    got = d["loss"].to_numpy()
    assert (np.isnan(got) == (d["rv"].to_numpy() <= 0)).all(), "NaN в loss не ровно при rv <= 0"
    assert (np.isnan(exp) == np.isnan(got)).all()
    m = ~np.isnan(exp)
    assert np.allclose(got[m], exp[m], rtol=1e-12, atol=1e-15), f"loss расходится с QLIKE, max |diff| {np.max(np.abs(got[m] - exp[m])):.3e}"


def check_flags(d: pd.DataFrame, kind: str):
    """god, v_m17, tp_le_2025 — по схеме."""
    assert (d["god"].to_numpy() == d["date"].dt.year.to_numpy()).all(), "god не год даты прогноза"
    if kind == "full":
        want = d["god"].between(2017, 2025).to_numpy() & (d["rv"].to_numpy() > 0)
    else:
        want = (d["rol"].to_numpy() == "test2019") & (d["rv"].to_numpy() > 0)
    assert (d["v_m17"].to_numpy() == want).all(), f"v_m17 расходится со схемой в {int((d['v_m17'].to_numpy() != want).sum())} строках"
    assert (d["tp_le_2025"].to_numpy() == (d["tp"] <= END_2025).to_numpy()).all(), "tp_le_2025 не равно tp <= 31.12.2025"


def m17_of_loss(d: pd.DataFrame, mask) -> float:
    """Среднее по бумагам от среднего loss строк маски; бумаг ровно 17."""
    s = d[np.asarray(mask)].groupby("ticker")["loss"].mean()
    assert len(s) == 17 and s.notna().all(), f"бумаг {len(s)}"
    return float(s.mean())


def check_m17(d: pd.DataFrame, kind: str, h: int):
    a = m17_of_loss(d, d["v_m17"])
    assert abs(a - M17_A[kind][h]) <= 1e-6, f"М17 чтения А {a:.9f} вместо {M17_A[kind][h]}"
    if kind == "full":
        b = m17_of_loss(d, d["v_m17"] & d["tp_le_2025"])
        assert abs(b - M17_B[h]) <= 1e-6, f"М17 чтения Б {b:.9f} вместо {M17_B[h]}"


def check_all(d: pd.DataFrame, ref: pd.DataFrame, kind: str, h: int):
    check_columns(d, kind)
    check_rows(d, ref, kind)
    check_loss(d)
    check_flags(d, kind)
    check_m17(d, kind, h)


# ---- тесты файлов ----

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("h", H)
def test_parquet_schema_rows_loss_flags_m17(kind, h):
    check_all(read_poteri(kind, h, "parquet"), read_series(kind, h), kind, h)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("h", H)
def test_csv_equals_parquet_and_passes_schema(kind, h):
    p, c = read_poteri(kind, h, "parquet"), read_poteri(kind, h, "csv")
    assert list(c.columns) == COLS[kind]
    pd.testing.assert_frame_equal(c, p, check_exact=False, rtol=1e-15, atol=0, check_dtype=False)
    check_loss(c)
    check_rows(c, read_series(kind, h), kind)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("h", H)
def test_loss_matches_independent_project_m17(kind, h):
    """М17 из столбца loss равен функции проекта по ряду прогнозов до 1e-12 (чтение А); чтение Б — на тех же строках без tp 2026."""
    from models_v2.gl3v.harj_itog.it_metr import m17_of

    d, ref = read_poteri(kind, h, "parquet"), read_series(kind, h)
    if kind == "full":
        assert abs(m17_of_loss(d, d["v_m17"]) - m17_of(ref)) <= 1e-12
        assert abs(m17_of_loss(d, d["v_m17"] & d["tp_le_2025"]) - m17_of(ref[ref["tp"] <= END_2025])) <= 1e-12
    else:
        assert abs(m17_of_loss(d, d["v_m17"]) - m17_of(ref[ref["rol"] == "test2019"], "full", years=[2019])) <= 1e-12


@pytest.mark.parametrize("h", H)
def test_tp_le_2025_false_exactly_in_known_rows(h):
    d = read_poteri("full", h, "parquet")
    assert int((~d["tp_le_2025"]).sum()) == N_TP_2026[h]
    assert (d.loc[~d["tp_le_2025"], "tp"].dt.year == 2026).all()
    t = read_poteri("T2019", h, "parquet")
    assert t["tp_le_2025"].all()  # тест 2019 — цели не позже января 2020


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("h", H)
def test_no_dates_after_03_02_2026(kind, h):
    for ext in ("parquet", "csv"):
        d = read_poteri(kind, h, ext)
        assert d["date"].max() <= LAST_DATE and d["tp"].max() <= LAST_DATE, f"{ext}: есть даты позже 03.02.2026"


def test_sha256_equal_readme():
    readme = RYADY / "README.md"
    # определение (журнал, 16:35): sha256 — списком «файл — sha256» в блоке кода; каждый файл назван ровно один раз
    lines = readme.read_text(encoding="utf-8").splitlines()
    for kind in KINDS:
        for h in H:
            for ext in ("parquet", "csv"):
                n = poteri_name(kind, h, ext)
                p = RYADY / n
                assert p.exists(), f"файла нет: {n}"
                sha = hashlib.sha256(p.read_bytes()).hexdigest()
                rows = [ln for ln in lines if ln.startswith(f"{n} — ")]
                assert len(rows) == 1, f"в README файл {n} назван {len(rows)} раз(а), нужно ровно один"
                assert rows[0] == f"{n} — {sha}", f"sha256 {n} в README не равен sha256 файла {sha}"


# ---- известный ответ формулы и положительный контроль эталона ----

def test_qlike_known_answers():
    q = qlike([2.0, 1.0, 3.0, 0.0, -1.0], [1.0, 2.0, 3.0, 1.0, 1.0])
    assert q[0] == pytest.approx(2 - np.log(2) - 1, abs=1e-15) and q[0] == pytest.approx(0.3068528194400547, abs=1e-15)
    assert q[1] == pytest.approx(0.5 + np.log(2) - 1, abs=1e-15) and q[2] == 0.0
    assert np.isnan(q[3]) and np.isnan(q[4])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("h", H)
def test_oracle_passes_all_checks(kind, h):
    """Положительный контроль: эталон по схеме проходит все проверки (иначе мутанты падали бы не по своей причине)."""
    check_all(oracle(kind, h), read_series(kind, h), kind, h)


# ---- мутанты: проверочная функция обязана отказать на каждом ----

def test_mutant_loss_swapped_f_and_rv():
    d = oracle("full", 1)
    d["loss"] = qlike(d["f"], d["rv"].where(d["rv"] > 0))  # r = f / rv
    with pytest.raises(AssertionError, match="loss расходится"):
        check_loss(d)


def test_mutant_loss_without_minus_one():
    d = oracle("full", 5)
    d["loss"] = d["loss"] + 1.0
    with pytest.raises(AssertionError, match="loss расходится"):
        check_loss(d)


def test_mutant_v_m17_by_target_year():
    for h in H:
        d = oracle("full", h)
        d["v_m17"] = d["tp"].dt.year.between(2017, 2025) & (d["rv"] > 0)
        with pytest.raises(AssertionError, match="v_m17 расходится"):
            check_flags(d, "full")


def test_mutant_dropped_row():
    ref = read_series("full", 22)
    d = oracle("full", 22).drop(index=1234).reset_index(drop=True)
    with pytest.raises(AssertionError, match="строк"):
        check_rows(d, ref, "full")


def test_mutant_loss_shifted_within_ticker():
    d = oracle("full", 1)
    ok = d["rv"] > 0  # циклический сдвиг только значений: NaN-маска цела, значения — у соседней строки
    d.loc[ok, "loss"] = d[ok].groupby("ticker")["loss"].transform(lambda s: np.roll(s.to_numpy(), 1))
    with pytest.raises(AssertionError, match="loss расходится"):
        check_loss(d)
