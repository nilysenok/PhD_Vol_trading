"""Мутанты `sravn_core` (копии модуля во временном каталоге; фрагмент не найден — тест падает): каждый обязан уронить своё свойство `props`.

Мутанты: объединение по дате цели вместо даты прогноза; окно 2019 по дате цели; односторонний p; среднее по строкам вместо М17; перепутан знак разности (М17 и d_t) и
счёта «XGBoost лучше»; лаг по умолчанию вместо max(5, h − 1); ядро без весов Бартлетта; строгое окно без отсечки цели; dev без отсечки цели; «без замен» без исключения замен;
«без 2022» по году цели. Немутированный модуль проходит все свойства (`test_sravn_core`).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import test_gl3v_xgbtik_sravn_helpers as H

SRC = Path(__file__).resolve().parents[1] / "models_v2/gl3v/xgbtik/sravn_core.py"

MUTANTS = {
    "merge_po_date_celi": ([('return xs[cols].merge(hs, on=["ticker", "date"], how="inner")',
                             'return xs[cols].assign(date=x["tp"]).merge(hs.assign(date=hs["tp"]), on=["ticker", "date"], how="inner")')], "merge_po_date_prognoza"),
    "okno_2019_po_date_celi": ([('return base & (y == 2019)', 'return base & (M["tp"].dt.year == 2019)')], "m17_2019"),  # число строк то же (3 даты в году): ловит значение
    "p_odnostoronnij": ([("return float(2.0 * sps.norm.sf(abs(z)))", "return float(sps.norm.sf(z))")], "p_dvuhstor_otricat_z"),
    "srednee_po_strokam": ([('return S.groupby("ticker")[["lx", "lh"]].mean()', 'return S.groupby("ticker")[["lx", "lh"]].sum().div(len(S) / N_TICKERS)')], "m17_full"),
    "znak_raznosti_m17": ([('"razn": mx - mh', '"razn": mh - mx')], "znak_raznosti_full"),
    "znak_d_t": ([('return (S["lx"] - S["lh"]).groupby', 'return (S["lh"] - S["lx"]).groupby')], "dm_full"),
    "luchshe_naoborot": ([('int((q["lx"] < q["lh"]).sum())', 'int((q["lx"] > q["lh"]).sum())')], "luchshe_full"),
    "lag_ne_po_gorizontu": ([("return max(5, h - 1)", "return 5")], "lag_gorizonta"),
    "bez_vesov_bartletta": ([("2.0 * (1.0 - k / (lag + 1.0)) *", "2.0 *")], "dm_ruchnoj_lag2"),
    "full_bez_otsechki_celi": ([('& (M["tp"] <= CUT_FULL) & (M["rv_h"] > 0)', "& (M[\"rv_h\"] > 0)")], "stroki_full"),
    "dev_bez_otsechki_celi": ([(" & (M[\"tp\"] <= CUT_DEV)", "")], "stroki_dev"),
    "bez_zamen_ne_isklyuchil": ([('return base & ~M["repl"].astype(bool)', "return base")], "stroki_full_bez_zamen"),
    "bez_2022_po_godu_celi": ([('return base & (y != 2022)', 'return base & (M["tp"].dt.year != 2022)')], "m17_full_bez2022"),
}


def test_unmutated_copy_passes(tmp_path):
    m = H.load_module(SRC, tmp_path, "sravn_core_ok")
    assert all(H.props(m).values())


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_caught(tmp_path, name):
    muts, prop = MUTANTS[name]
    m = H.load_module(SRC, tmp_path, f"sravn_core_{name}", muts)
    got = H.props(m)
    assert got[prop] is False, f"мутант {name} не пойман свойством {prop}"
