"""Блок 8, круг 3, К7б: пакеты версий (кандидат, вторая клетка) — шапки csv называют версию, а не базовую; строка «без 2026» не считается исключением года; ряды 2026 без дат после 03.02.2026 и под `--check`;
тест Дибольда — Мариано против базовой (знак, общие строки); роль версии в первой строке; сверка суммы рядов с `STUPENI.csv`. Данные — ряды `data/regen/gl3v/HARJ/CENTR/KANDIDAT*/` (нет каталога — пропуск).
Мутанты (каждый обязан быть пойман): шапка базовой в файлах версии; «без 2026» входит в счёт; охрана дат 2026 убрана; перепутан знак ряда d_t; роли версий поменяны местами; изменённый прогон в ряде — сумма не совпадает с `STUPENI.csv`."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_itog2 import i2_dm as DM, i2_period as P, i2_ryady26 as R26, i2_spec as S, i2_tekst5 as T5, i2_vers_info as VI, i2_vers_nachalo as VN, i2_vers_tab as VT, i2_versiya as VR, i2_versiya_tekst as VX

ROOT = Path(__file__).resolve().parents[1]
NEW, OLD = VI.BASE, VI.OLD_BASE  # блок 11: базовая K14.W62; K11.Jl15 — строка сравнения (прежняя базовая); вторая клетка — тоже строка сравнения
CASES = {NEW: ROOT / "data/regen/gl3v/HARJ/CENTR/KANDIDAT", OLD: ROOT / "data/regen/gl3v/HARJ/SRAVN_K11", VI.SECOND: ROOT / "data/regen/gl3v/HARJ/CENTR/KANDIDAT2"}
needs = pytest.mark.skipif(not all((p / f"{v}.h1.full.parquet").exists() for v, p in CASES.items()), reason="нет рядов базовой, K11.Jl15 или второй клетки")


def stupeni_row(vid: str) -> dict:
    """Запись клетки в `CENTR/K*/STUPENI.csv`: K11.Jl15 записана в круге 12 как `K12.L6250.J1-5.W66.U100` (`VI.BASE_CELL`)."""
    return VI.stupeni(VI.BASE_CELL if vid == OLD else vid)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = {}
    for vid, rows in CASES.items():
        d = tmp_path_factory.mktemp("v")
        if not (rows / f"{vid}.h1.full.parquet").exists():
            pytest.skip("нет рядов")
        assert VR.out(vid, rows, d) == 0
        out[vid] = d
    return out


def bad_headers(dest: Path, vid: str) -> list:
    """Файлы `PERIOD_*.csv` и таблицы пакета, первая строка которых не называет версию `vid` и роль: у базовой — «базовая (решение владельца 06.12.2026, блок 11)» без «не базовая»,
    у строки сравнения — «не базовая»; прежняя шапка базовой K11.Jl15 (решение 04.12.2026) недопустима у всех."""
    bad = []
    for f in sorted(dest.glob("*.csv")):
        first = f.read_text(encoding="utf-8").splitlines()[0]
        role_ok = (VI.BASE_STATUS in first and "не базовая" not in first) if vid == NEW else "не базовая" in first
        if vid not in first or not role_ok or "(решение владельца 04.12.2026" in first or "(с 02.03.2026) не открывалась" not in first:
            bad.append(f.name)
    return bad


@needs
def test_csv_headers_name_the_version(built):
    for vid, d in built.items():
        assert len(list(d.glob("*.csv"))) >= 9 and not bad_headers(d, vid), vid  # шесть PERIOD_*, по годам, устойчивость, тест Дибольда — Мариано


@needs
def test_mutant_base_header_is_caught(built, tmp_path, monkeypatch):
    for vid in (OLD, VI.SECOND):
        monkeypatch.setattr(VR, "status", lambda v: S.STATUS)  # мутант: прежняя шапка базовой K11.Jl15 (решение 04.12.2026) в файлах строки сравнения
        VR.out(vid, CASES[vid], tmp_path / f"m_{vid}")
        assert bad_headers(tmp_path / f"m_{vid}", vid), "мутант «шапка прежней базовой» не пойман"
    monkeypatch.setattr(VR, "status", lambda v: f"# статус: разработка; версия {v} (строка сравнения, не базовая: базовая HAR-J — другая); отложенная выборка (с 02.03.2026) не открывалась")
    VR.out(NEW, CASES[NEW], tmp_path / "m_new")
    assert bad_headers(tmp_path / "m_new", NEW), "мутант «базовая названа строкой сравнения» не пойман"


def sample_u(with_2026: bool) -> pd.DataFrame:
    """Таблица устойчивости: девять лет (D 1 … 9 %) и, если нужно, строка «2026» (D 0,5 % — сам период до 2025)."""
    rows = [{"фильтр": S.FILTERS[0], "вид": "год", "исключено": str(y), "D_%": float(y - 2016)} for y in S.YEARS]
    if with_2026:
        rows.append({"фильтр": S.FILTERS[0], "вид": "год", "исключено": "2026", "D_%": 0.5})
    return pd.DataFrame(rows)


def test_no_2026_row_is_not_an_exclusion_known_answer():
    c = VT.counts(sample_u(True))
    r = c.iloc[0]
    assert (r["D_не_выше_2%"], r["D_не_выше_3%"], r["D_не_выше_5%"], r["всего"]) == (2, 3, 5, 9)  # D = 1…9: в ±2 % два года, в ±3 % три, в ±5 % пять; строка 0,5 % не считается
    assert VT.counts(sample_u(False)).equals(c)  # с этой строкой и без неё счёт один


def test_mutant_2026_row_counted_is_caught(monkeypatch):
    monkeypatch.setattr(VT, "counted", lambda u: u)  # мутант: «без 2026» считается исключением
    r = VT.counts(sample_u(True)).iloc[0]
    assert (r["D_не_выше_2%"], r["всего"]) != (2, 9), "мутант «без 2026 в счёте» не пойман"


@needs
def test_view_and_csv_of_pack_do_not_count_no_2026(built):
    for vid, d in built.items():
        u = pd.read_csv(d / "PERIOD_USTOJCH.csv", comment="#")
        if vid != OLD:  # у K11.Jl15 строки «без фильтра» 2026 нет — отступление автора, см. xfail-тест ниже
            assert (u["исключено"].astype(str) == "2026").sum() == 2  # строка есть в таблице (с фильтром и без), но в счёт не входит
        assert ((u["исключено"].astype(str) == "2026") & (u["фильтр"] == S.FILTERS[0])).sum() == 1
        c = VT.counts(u)
        assert set(c[c["исключения"] == "год"]["всего"]) == {9} and set(c[c["исключения"] == "бумага"]["всего"]) == {17}
        assert "в счёт не входит" in T5.ustojch_view({"PERIOD_USTOJCH.csv": u})


@needs
@pytest.mark.xfail(strict=True, reason="ОТСТУПЛЕНИЕ АВТОРА: пакет K11.Jl15 (SRAVN_K11) собран по сохранённому ряду 2026 без столбца f_nof — строки «без фильтра» 2026 в PERIOD_USTOJCH и М17_без_замен_А за 2026 нет (до блока 11 в ITOG2 были)")
def test_comparison_pack_k11_keeps_both_2026_rows_and_no_replacement_numbers(built):
    u = pd.read_csv(built[OLD] / "PERIOD_USTOJCH.csv", comment="#")
    assert (u["исключено"].astype(str) == "2026").sum() == 2
    f = pd.read_csv(built[OLD] / "PERIOD_FILTR.csv", comment="#")
    assert f["М17_без_замен_А"].notna().all()


@needs
def test_series_2026_have_no_dates_after_limit_and_check_catches_tamper(built, tmp_path):
    for vid, d in built.items():
        for h in S.HORIZONS:
            for z in (pd.read_parquet(d / "ryady_2026" / R26.name(vid, h, "parquet")), pd.read_csv(d / "ryady_2026" / R26.name(vid, h, "csv"), parse_dates=["date", "tp"])):
                assert (z["date"].dt.year == 2026).all() and z["date"].max() <= P.LAST and z["tp"].max() <= P.LAST, (vid, h)
        if vid == OLD:
            continue  # проверка `check` на лишний байт — тот же код для всех версий; прежний тест её гонял на двух версиях (базовая и вторая клетка), время набора ограничено
        # README содержит путь каталога выхода (`shown`), поэтому сверка идёт на месте сборки, а не на копии
        assert VR.check(vid, CASES[vid], d) == 0
        for rel in (f"ryady_2026/{R26.name(vid, 1, 'csv')}", "ryady_2026/README.md", "DM_S_BAZOVOJ.csv", "PERIOD_FILTR_GODA.csv", "USTOJCH_DO2025.csv"):
            orig = (d / rel).read_bytes()
            (d / rel).write_bytes(orig + b" ")  # мутант: один лишний байт
            try:
                assert VR.check(vid, CASES[vid], d) == 1, rel
            finally:
                (d / rel).write_bytes(orig)
        assert VR.check(vid, CASES[vid], d) == 0


def refuses(fn) -> bool:
    try:
        fn()
    except P.PeriodError:
        return True
    return False


@needs
def test_series_2026_writer_refuses_dates_after_limit_and_mutant_is_caught(monkeypatch):
    vid = NEW
    z = pd.read_parquet(CASES[vid] / f"{vid}.Y2026_h1.parquet")
    late = z.assign(date=z["date"].where(z.index > 0, pd.Timestamp("2026-02-04")))  # дата прогноза позже 03.02.2026
    late_tp = z.assign(tp=z["tp"].where(z.index > 0, pd.Timestamp("2026-02-05")))  # дата цели позже 03.02.2026: строка в ряд не попадает (отсев), в файле её нет
    assert refuses(lambda: R26.frame(late)) and not refuses(lambda: R26.frame(z))
    assert len(R26.frame(late_tp)) == len(R26.frame(z)) - 1 and R26.frame(late_tp)["tp"].max() <= P.LAST
    monkeypatch.setattr(R26.P, "rows26", lambda fr: P.prep(fr))  # мутант: охрана дат убрана
    assert not refuses(lambda: R26.frame(late)), "мутант «охрана дат убрана» не пойман"
    assert refuses(lambda: R26.frame(late_tp)), "при снятой охране дата цели позже 03.02.2026 должна ловиться второй проверкой frame"


def synthetic_losses(sign: float = 1.0) -> pd.DataFrame:
    """Потери версии `a` и базовой `b` на 17 бумагах × 400 дат: версия лучше базовой на 0,01 (+ шум) — ряд d_t = b − a положителен."""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2017-01-02", periods=400)
    tick = sorted(S.TICKERS)
    rows = [(t, d, 2017, 0.5 + 0.1 * rng.standard_normal()) for t in tick for d in dates]
    L = pd.DataFrame(rows, columns=["ticker", "date", "year", "b"])
    L["a"] = L["b"] - sign * (0.01 + 0.02 * rng.standard_normal(len(L)))
    return L


def test_dm_sign_version_better_is_positive_and_swap_flips_it():
    L = synthetic_losses()
    for variant in DM.VARIANTS:
        r = DM.one(L, 5, variant)
        assert r["DM_HLN"] > 3 and r["p"] < 0.05 and r["разность_М17"] > 0, variant  # версия лучше: «+», значимо
        sw = DM.one(L.rename(columns={"a": "b", "b": "a"}), 5, variant)
        assert sw["DM_HLN"] == pytest.approx(-r["DM_HLN"], rel=1e-12) and sw["разность_М17"] == pytest.approx(-r["разность_М17"], rel=1e-12), variant  # мутант «перепутан знак» дал бы то же число
    assert DM.verdict(0.01, 0.1) == "версия лучше" and DM.verdict(0.01, -0.1) == "версия хуже" and DM.verdict(0.2, 0.1) == "нет" and DM.verdict(float("nan"), 0.0) == "—"


def test_dm_degenerate_equal_series_has_no_statistic_and_common_rows_drop_rv_le_zero():
    L = synthetic_losses()
    same = DM.one(L.assign(a=L["b"]), 1, "проект")
    assert np.isnan(same["DM_HLN"]) and np.isnan(same["p"]) and same["разность_М17"] == 0.0  # версия равна базовой: статистики нет
    f = pd.DataFrame({"ticker": ["A", "A"], "date": pd.to_datetime(["2020-01-02", "2020-01-03"]), "god": 2020, "loss": [0.1, 0.2], "v_m17": [True, False]})
    b = pd.DataFrame({"ticker": ["A", "A"], "date": pd.to_datetime(["2020-01-02", "2020-01-03"]), "god": 2020, "loss": [0.3, 0.4], "v_m17": [True, True]})
    m = DM.common_rows(f, b)
    assert len(m) == 1 and float(m["a"].iloc[0]) == 0.1 and float(m["b"].iloc[0]) == 0.3  # строка не в М17 версии в тест не входит


@needs
def test_role_first_lines_and_mutant_swapped_roles(built, monkeypatch):
    tabs = {vid: VR.build(vid, CASES[vid])["tabs"] for vid in CASES}
    one, two = VN.first_line(OLD, tabs[OLD]), VN.first_line(VI.SECOND, tabs[VI.SECOND])
    base = f"базовая HAR-J — `{NEW}` (решение владельца 06.12.2026, блок 11)"
    # K11.Jl15 — строка сравнения (прежняя базовая); раньше стояла строка кандидата «не базовая: базовая HAR-J — K11.Jl15 до решения владельца»
    assert one.startswith(f"Строка сравнения, прежняя базовая (до 06.12.2026): `{OLD}`; {base}") and "потолок" in one and "не базовая" not in one
    assert two.startswith(f"Строка сравнения — вторая клетка с планкой 1; {base}; найдена кругом 15 (соседи K14.W62, без выбора)") and "7 из 15" in two and "9 из 15" in two and "потолок" in two
    itog = (ROOT / "docs/plany/harj/ITOG2/ITOG.md").read_text(encoding="utf-8").splitlines()[0]  # базовая: её первая строка называет роль, «не базовая» нет
    assert VI.BASE_STATUS in itog and NEW in itog and "потолок" in itog and "не базовая" not in itog and "кандидат" not in itog.lower()
    monkeypatch.setattr(VI, "ROLES", {OLD: ("вторая клетка", "SOSEDI_KANDIDAT2"), VI.SECOND: ("прежняя базовая", "SOSEDI_BAZOVAYA")})  # мутант: роли поменяны местами
    assert VN.first_line(OLD, tabs[OLD]) != one and VN.first_line(VI.SECOND, tabs[VI.SECOND]) != two, "мутант «роли поменяны» не пойман"


@needs
def test_series_sum_equals_stupeni_and_changed_forecast_breaks_it():
    for vid, rows in CASES.items():
        row = stupeni_row(vid)
        for h in S.HORIZONS:
            z = pd.read_parquet(rows / f"{vid}.h{h}.full.parquet")
            assert VX.series_sha(z) == row[f"sha_full_h{h}"], (vid, h)
            assert VX.series_sha(z.assign(f=z["f"] * (1 + 1e-9))) != row[f"sha_full_h{h}"]  # мутант: прогноз изменён на 1e-9 — сумма другая
