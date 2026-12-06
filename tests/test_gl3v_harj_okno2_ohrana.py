"""HARJ-OKNO2, охрана отложенной выборки: панель с датой или целью позже 03.02.2026 — отказ ДО счёта якоря 2026 (`o2_raschet.anchor_2026`); счёт отказывает, если карточка не закоммичена в HEAD; даты позже границы в выходах находятся
(`scan_outputs`); таблица окна против расширяющегося ряды сравнивает побитно. Мутант M4: охрана снята (панель с 2026-03-02 проходит) — проверка падает."""
from __future__ import annotations

from unittest import mock

import pandas as pd

from models_v2.gl3v.harj_centr import ct_ohrana as CO
from models_v2.gl3v.harj_gl3 import g3_ohrana as O
from models_v2.gl3v.harj_okno2 import o2_metriki as MT, o2_raschet as RS, o2_spec as S, o2_tablicy as TB, o2_vyhody as V
from tests.s_harj_pod_kit import killed, panel

LATE = ("2026-02-04", "2026-03-02")


def refuses(fn) -> bool:
    try:
        fn()
    except O.HeldOutError:
        return True
    return False


def check_late_panel_refused() -> None:
    """Панель до 03.02.2026 включительно принимается; до 04.02.2026 и до 02.03.2026 (даты и цели) — отказ до счёта."""
    ok = panel(0.625, ("jump",), end="2026-02-03", tickers=S.CS.TICKERS[:2])
    for h in S.HORIZONS:
        ok[f"tp{h}"] = ok[f"tp{h}"].where(ok[f"tp{h}"] <= S.LIMIT)
    CO.guard_panel(ok)
    for end in LATE:
        late = panel(0.625, ("jump",), end=end, tickers=S.CS.TICKERS[:2])
        assert refuses(lambda late=late: RS.anchor_2026(late, S.cell_of("O2.W24"), 1)), end


def test_late_panel_refused_before_counting():
    check_late_panel_refused()


def test_m4_guard_removed_is_caught():
    with mock.patch.object(CO, "guard_panel", lambda *a, **k: None):
        assert killed(check_late_panel_refused), "мутант «охрана снята» не пойман"
    check_late_panel_refused()


def test_card_not_committed_refuses_without_counting():
    with mock.patch.object(V, "card_committed", lambda: "карточка не закоммичена"), mock.patch.object(RS, "panels", side_effect=AssertionError("счёт начался")):
        assert V.out() == 1
    assert V.card_committed() == "", "в HEAD карточки OKNO2 нет или она изменена — счёт откажет"


def test_scan_outputs_finds_late_dates(tmp_path):
    docs, out = tmp_path / "docs", tmp_path / "out"
    docs.mkdir(), out.mkdir()
    (docs / "OKNO2.md").write_text("граница 03.02.2026 и 2026-02-03 допустимы", encoding="utf-8")
    with mock.patch.object(S, "DOCS", docs), mock.patch.object(S, "OUT", out):
        assert V.scan_outputs() == {}
        (docs / "OKNO2_X.csv").write_text("2026-03-02\n04.02.2026\n", encoding="utf-8")
        pd.DataFrame({"date": pd.to_datetime(["2026-02-04"]), "tp": pd.to_datetime(["2026-02-04"])}).to_parquet(out / "a.parquet")
        got = V.scan_outputs()
    assert got["OKNO2_X.csv"] == ["2026-02-04", "2026-03-02"] and got["a.parquet"] == ["date", "tp"], got


def test_ras_table_known_answer_and_one_bit_difference_seen():
    days = pd.bdate_range("2020-01-02", "2020-03-31")
    fr = pd.DataFrame({"date": list(days) * 2, "ticker": ["A"] * len(days) + ["B"] * len(days), "f": 1.0, "repl": False, "n_train": 500})
    R = {S.BASE: {"full": {h: fr for h in S.HORIZONS}, "y2026": {h: fr.iloc[:0] for h in S.HORIZONS}}, S.RAS: {"full": {h: fr.copy() for h in S.HORIZONS}, "y2026": {h: fr.iloc[:0] for h in S.HORIZONS}}}
    with mock.patch.object(S, "YEARS_B", (2020,)):
        t = MT.ras_table(R)
        assert t["ryady_ravny"].all() and t["pary_ravny_po_bumagam"].all() and (t["n_par_med_okno62"] == 500).all()
        R[S.RAS]["full"][5] = fr.assign(f=fr["f"].where(fr.index != 3, 1.0 + 1e-15))  # последний разряд одной строки
        R[S.RAS]["full"][22] = fr.assign(n_train=fr["n_train"].where(fr["ticker"] != "B", 499))
        t = MT.ras_table(R)
    got = {h: (bool(g["ryady_ravny"].iloc[0]), bool(g["pary_ravny_po_bumagam"].iloc[0])) for h, g in t.groupby("h")}
    assert got == {1: (True, True), 5: (False, True), 22: (True, False)}, got


def test_equal_years_text_and_span():
    assert TB.span([2017, 2018, 2019, 2020, 2022]) == "2017–2020, 2022" and TB.span([]) == ""
