"""HARJ-PRIL, дефект IRAO и справочный счёт: (1) с исключением ряды K14 равны пакету `ITOG2/` (контроль воспроизведения, 1e-12); (2) без исключения шесть чисел другие и выше; (3) 23 задетые пары на горизонт, в строках оценки 0;
(4) копия прогона теста 2019 при `excl=True` побитно равна движку; (5) счётчики отбора 4650 / 4527 и реестр не тронуты; (6) охрана дат. Мутанты: прогон теста без переключателя исключения; справочный счёт, считающий с исключением; потеря охраны дат."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from models_v2.gl3v.harj_centr import ct_dvizhok as CD, ct_metr as M, ct_ohrana as OH, ct_shagi as SH
from models_v2.gl3v.harj_pril import pr_ohrana as PO, pr_spravka as SP, pr_src as R
from tests.test_gl3v_harj_centr_kit import killed_assert, load_mutant

P = "models_v2.gl3v.harj_pril.pr_spravka"


@pytest.fixture(scope="module")
def panel():
    return SH.load_panel("full")


@pytest.fixture(scope="module")
def sp():
    return json.loads(SP.FILE.read_text(encoding="utf-8"))


def test_with_exclusion_equals_itog2_numbers(sp):
    src = R.csv("ITOG2/PERIOD_CHISLA.csv")
    for h in R.H:
        full = src[(src["число"] == "full") & (src["h"] == h)].iloc[0]["до_2025"]
        test = src[(src["число"] == "тест 2019") & (src["h"] == h)].iloc[0]["до_2025"]
        assert sp["с_исключением"]["full"][str(h)] == pytest.approx(full, abs=1e-12) and sp["с_исключением"]["t2019"][str(h)] == pytest.approx(test, abs=1e-12)
    assert sp["контроль"]["с_исключением_равно_движку_побитно"] is True and sp["контроль"]["с_исключением_против_ITOG2_наибольшее_отличие"] < 1e-12


def test_without_exclusion_is_worse_on_all_six_numbers(sp):
    for k in ("full", "t2019"):
        for h in ("1", "5", "22"):
            assert sp["без_исключения"][k][h] > sp["с_исключением"][k][h] * 1.01, (k, h)


def test_known_pairs_23_per_horizon_and_zero_in_evaluation(panel, sp):
    got = SP.pairs(panel, SP.cell())
    assert {h: v["pary_iz_obucheniya"] for h, v in got.items()} == {"1": 23, "5": 23, "22": 23} and all(v["v_strokah_ocenki_2017_2025"] == 0 for v in got.values()) and got == sp["пары"]
    pary = pd.read_csv(R.HARJ / "DEFEKT/PARY.csv")
    assert (pary.groupby("горизонт").size() == 23).all() and set(pary["бумага"]) == {"IRAO"} and set(pary["дефектный_день"]) == {"2015-01-20"}


def test_test_frame_copy_equals_engine_with_exclusion(panel):
    c = SP.cell()
    for h in R.H:
        assert SH.same_frame(SP.test_frame(panel, c, h, True), CD.run_test(panel, c, h)[0])


def test_no_exclusion_changes_irao_only(panel):
    """Без исключения меняются прогнозы только IRAO: у остальных 16 бумаг ряд full побитно тот же (регрессия по бумаге)."""
    c = SP.cell()
    a, b = CD.forecast(panel, c, 1, "full")[0], CD.forecast(panel, c, 1, "full", excl=False)[0]
    other = a["ticker"] != "IRAO"
    assert SH.same_frame(a[other].reset_index(drop=True), b[other].reset_index(drop=True)) and not SH.same_frame(a, b)


def test_recount_equals_recorded_file():
    assert SP.check() == []


def test_counters_and_registry_unchanged(sp):
    s = R.jsn("CENTR/SCHET.json")["itogo"]
    assert (s["full"], s["t2019"]) == (4650, 4527) and sp["просмотров"] == {"full": 3, "t2019": 3, "в_реестр_отбора": 0} and PO.counters() == []
    rg = pd.read_csv(R.HARJ / "CENTR/REESTR.csv", dtype=str)
    assert len(rg) == 21602 and not rg["id"].str.contains("O2|PRIL|bez_isklyucheniya").any()


def test_series_dates_guard_passes_on_files_and_rejects_late_rows():
    assert PO.series_dates() == []
    fr = pd.read_parquet(R.OUT / f"{R.BASE}.full_h1.bez_isklyucheniya.parquet").copy()
    fr.loc[0, "tp"] = pd.Timestamp("2026-03-02")
    with pytest.raises(OH.HeldOutError):
        OH.guard_frame(fr, "x")


def test_late_dates_scan_flags_data_dates_but_not_the_boundary_and_work_day():
    assert PO.late_dates("с 02.03.2026 и 06.12.2026") == [] and PO.late_dates("цель 05.03.2026") == ["05.03.2026"] and PO.late_dates("2026-04-01") == ["2026-04-01"] and PO.late_dates("03.02.2026 и 2025-12-31") == []


# --- мутанты ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def check_test_frame_respects_flag(m, panel) -> None:
    c = m.cell()
    assert not SH.same_frame(m.test_frame(panel, c, 1, False), m.test_frame(panel, c, 1, True)), "excl не действует"


def test_mutant_test_frame_ignores_exclusion_flag_is_caught(panel):
    check_test_frame_respects_flag(SP, panel)
    m = load_mutant(P, "CD._inputs(p, c, h, excl)", "CD._inputs(p, c, h, True)", "excl")
    assert killed_assert(check_test_frame_respects_flag, m, panel)


def test_mutant_series_always_with_exclusion_is_caught(panel):
    def check(m):
        s = m.series(panel, m.cell(), False)
        assert m.numbers(s)["full"]["1"] > 0.5
    check(SP)
    m = load_mutant(P, 'out[("full", h)] = CD.forecast(p, c, h, "full", excl=excl)[0]', 'out[("full", h)] = CD.forecast(p, c, h, "full", excl=True)[0]', "full")
    assert killed_assert(check, m)


def late_series_dir(tmp_path, monkeypatch) -> None:
    """Каталог рядов справочного счёта, где в одном ряду дата цели — 02.03.2026 (отложенная выборка)."""
    for f in R.OUT.glob("*.bez_isklyucheniya.parquet"):
        pd.read_parquet(f).to_parquet(tmp_path / f.name, index=False)
    f = tmp_path / f"{R.BASE}.full_h1.bez_isklyucheniya.parquet"
    fr = pd.read_parquet(f)
    fr.loc[0, "tp"] = pd.Timestamp("2026-03-02")
    fr.to_parquet(f, index=False)
    monkeypatch.setattr(R, "OUT", tmp_path)


def check_late_row_reported(m) -> None:
    assert m.series_dates(), "поздняя строка ряда не замечена"


def test_late_row_in_series_is_reported_and_mutant_without_guard_is_not(tmp_path, monkeypatch):
    late_series_dir(tmp_path, monkeypatch)
    check_late_row_reported(PO)
    m = load_mutant("models_v2.gl3v.harj_pril.pr_ohrana", 'OH.guard_frame(fr, f"{kind} h{h}")', "pass", "guard")
    assert killed_assert(check_late_row_reported, m)
