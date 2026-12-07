"""Мутанты `st37_dm` и `st37_data` (ИТ-Л1): копии модулей во временном каталоге; фрагмент не найден — тест падает; каждый мутант обязан уронить своё свойство.

Мутанты: окно «без 2022» по году цели; вес строки без деления на n бумаги; база — K11 вместо K14 (реальные файлы); знак разности d_t; чтение Б вместо А; окно 2019 по году цели;
М17 по строкам вместо бумаг; окно без 2022 не исключает 2022; dev без отсечки по цели; ряд d_t — среднее вместо суммы. Немутированная копия проходит все свойства.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import test_gl3v_xgbtik_st37_helpers as H

ROOT = Path(__file__).resolve().parents[1] / "models_v2/gl3v/xgbtik"
DM, DATA = ROOT / "st37_dm.py", ROOT / "st37_data.py"

MUTANTS = {
    "bez2022_po_godu_celi": ([('return full & (y != 2022)', 'return full & (W["tdate"].dt.year != 2022)')], "m17_bez2022"),
    "ves_bez_n_bumagi": ([("/ (N_TICKERS * n))", "/ N_TICKERS)")], "d_series_full"),
    "znak_d_t": ([('(S[f"loss_{a}"] - S[f"loss_{b}"])', '(S[f"loss_{b}"] - S[f"loss_{a}"])')], "sum_d_full"),
    "chtenie_B_vmesto_A": ([('(fr["rv"] > 0)\n    out', '(fr["rv"] > 0) & (fr["tdate"] <= pd.Timestamp("2025-12-31"))\n    out')], "reading_a"),
    "okno_2019_po_godu_celi": ([('return y == 2019', 'return W["tdate"].dt.year == 2019')], "m17_2019"),
    "m17_po_strokam": ([("return S.groupby(\"ticker\")[list(cols)].mean()", "return S.groupby(\"ticker\")[list(cols)].sum().div(len(S) / N_TICKERS)")], "m17_full"),
    "bez2022_ne_isklyuchaet": ([('return full & (y != 2022)', "return full")], "m17_bez2022"),
    "dev_bez_otsechki_celi": ([(" & (W[\"tdate\"] <= CUT_DEV)", "")], "m17_dev"),
    "d_t_srednee_vmesto_summy": ([('.groupby(S["date"]).sum().sort_index()', '.groupby(S["date"]).mean().sort_index()')], "d_series_full"),
}


def test_unmutated_copy_passes(tmp_path):
    m = H.load_module(DM, tmp_path, "st37_dm_ok")
    assert all(H.props(m).values())


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_caught(tmp_path, name):
    muts, prop = MUTANTS[name]
    m = H.load_module(DM, tmp_path, f"st37_dm_{name}", muts)
    got = H.props(m)
    assert got[prop] is False, f"мутант {name} не пойман свойством {prop}"


def _k14_m17_ok(data_mod) -> bool:
    """База — K14: М17 чтения А = README ряда на трёх горизонтах (6 знаков); любое исключение — свойство не выполнено."""
    from models_v2.gl3v.xgbtik import st37_dm as D
    try:
        return all(round(D.m17_of(D.wide({"k": data_mod.k14_series(h)}), "k", "full"), 6) == w for h, w in data_mod.K14_M17.items())
    except Exception:  # noqa: BLE001
        return False


def test_unmutated_data_passes(tmp_path):
    assert _k14_m17_ok(H.load_module(DATA, tmp_path, "st37_data_ok"))


def test_mutant_base_k11_instead_of_k14(tmp_path):
    m = H.load_module(DATA, tmp_path, "st37_data_k11", [('K14_PREFIX = "HARJ_K14.L6250.J5-6-8-10-12.W62.U125"', 'K14_PREFIX = "HARJ_K11.Jl15"')])
    assert _k14_m17_ok(m) is False


def test_mutant_base_k11_with_sha_check_bypassed(tmp_path):
    """Мутант хитрее: имя файла K11 и проверка sha256 отключена — М17 базы не 0,482459, свойство падает."""
    m = H.load_module(DATA, tmp_path, "st37_data_k11b", [('K14_PREFIX = "HARJ_K14.L6250.J5-6-8-10-12.W62.U125"', 'K14_PREFIX = "HARJ_K11.Jl15"'), ("if sha_of(p) != POTERI_SHA[(kind, h)]:", "if False:")])
    assert _k14_m17_ok(m) is False
