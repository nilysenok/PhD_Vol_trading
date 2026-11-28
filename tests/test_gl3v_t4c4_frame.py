"""Р4-T4C4a: границы чтения кадров цикла 4 (толкование (60)): дата прогноза ≤ 2025-12-31, t⁺ ≤ 2026-02-27, ничего с 02.03.2026; ключи FIX (39 488 на h1).

Мутации: «граница t⁺ снята» (`tp_bound` без проверки `TP_END`) и «фильтр t⁺ при чтении снят» — строка с t⁺ в марте 2026 (её факт — данные ≥ 02.03.2026) читается; ловятся.
Боевые ряды: число ключей full / full_tp (17 / 85 / 374 пар с t⁺ в январе 2026), побитное совпадение читателя манифеста с `t4c3.frame.read_role` при равных границах.
"""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c3 import frame as FR3
from tests.gl3v_t4c4_helpers import caught, mutant, real

FR = real("frame")
D = pd.Timestamp


def _series_file(tmp_path):
    d = pd.DataFrame({"date": pd.to_datetime(["2025-12-29", "2025-12-30", "2025-12-31", "2025-12-31", "2026-01-05"]), "ticker": ["AAA"] * 5,
                      "tp": pd.to_datetime(["2025-12-30", "2026-01-05", "2026-02-27", "2026-03-02", "2026-01-06"]),
                      "rv": [1e-4, 2e-4, 3e-4, 9e-4, 4e-4], "f_s0": 1e-4})
    d.to_parquet(tmp_path / "H.parquet", index=False)
    return "H.parquet"


def _use(monkeypatch, tmp_path):
    monkeypatch.setitem(FR.CH.SPEC4, (1, "H"), (_series_file(tmp_path), None))
    monkeypatch.setattr(FR.CH, "ROOT", tmp_path)


def test_tp_bound_defaults_and_refusals():
    assert FR.tp_bound(FR.END, None) == FR.END and FR.tp_bound(FR.END, FR.TP_END) == FR.TP_END
    with pytest.raises(C2.SpecMismatch):
        FR.tp_bound(FR.END, D("2026-03-02"))
    with pytest.raises(C2.SpecMismatch):
        FR.tp_bound(D("2026-01-05"), None)
    assert FR.scope_cuts("dev") == (FR.DEV_END, FR.DEV_END) and FR.scope_cuts("full") == (FR.END, FR.TP_END) and FR.scope_cuts("full_tp") == (FR.END, FR.END)
    with pytest.raises(ValueError):
        FR.scope_cuts("test")


def test_read_spec_filters_date_and_tplus_at_read(monkeypatch, tmp_path):
    _use(monkeypatch, tmp_path)
    keys = FR.read_spec(1, "H", FR.END, FR.TP_END)
    assert list(keys["date"].dt.strftime("%Y-%m-%d")) == ["2025-12-29", "2025-12-30", "2025-12-31"] and list(keys["tp"].dt.strftime("%Y-%m-%d"))[-1] == "2026-02-27"
    assert 9e-4 not in set(keys["y"]) and 4e-4 not in set(keys["y"]), "факт строки с t⁺ в марте 2026 или датой 2026 прочитан"
    only_end = FR.read_spec(1, "H", FR.END)
    assert list(only_end["date"].dt.strftime("%Y-%m-%d")) == ["2025-12-29"], "по умолчанию t⁺ ≤ даты-границы: 17 строк FIX не входят"
    with pytest.raises(C2.SpecMismatch):
        FR.read_spec(1, "H", FR.END, D("2026-03-02"))


def test_mutations_tp_bound_and_tp_filter_are_caught(monkeypatch, tmp_path):
    _use(monkeypatch, tmp_path)
    no_bound = mutant("frame", ("    if t > TP_END or cut > END:\n", "    if False:\n"), tag="tp_bound_removed")
    no_filter = mutant("frame", ('([(tp, "<=", tpc)] if tp else [])', "[]"), tag="tp_filter_removed")

    def march_not_read(mod):
        try:
            d = mod.read_spec(1, "H", mod.END, D("2026-03-02"))
        except C2.SpecMismatch:
            return
        assert 9e-4 not in set(d["y"]), "строка с t⁺ 02.03.2026 прочитана"

    def filter_works(mod):
        d = mod.read_spec(1, "H", mod.END, mod.TP_END)
        assert 9e-4 not in set(d["y"]), "строка с t⁺ 02.03.2026 прочитана"
    march_not_read(FR)
    filter_works(FR)
    assert caught(march_not_read, no_bound), "мутант без границы TP_END не пойман"
    assert caught(filter_works, no_filter), "мутант без фильтра t⁺ при чтении не пойман"


@pytest.mark.parametrize("h,extra", [(1, 17), (5, 85), (22, 374)])
def test_real_full_keys_equal_fix_and_extra_pairs(h, extra):
    full, full_tp = FR.base_frame(h, "full"), FR.base_frame(h, "full_tp")
    assert len(full) == 39488 and len(full) - len(full_tp) == extra
    assert full["date"].max() <= FR.END and full["tp"].max() <= FR.TP_END and full_tp["tp"].max() <= FR.END
    keep = full[full["tp"] <= FR.END].reset_index(drop=True)
    assert len(keep) == len(full_tp)
    for c in ("date", "ticker", "tp", "y", "lh", "lx", "ll"):
        assert np.array_equal(keep[c].to_numpy(), full_tp[c].to_numpy()), f"подмножество t⁺ ≤ 2025-12-31 не равно кадру full_tp по {c}"


def test_real_dev_frames_do_not_reach_2022():
    for h in (1, 5, 22):
        d = FR.base_frame(h, "dev")
        assert d["tp"].max() <= FR.DEV_END and d["date"].max() <= FR.DEV_END


@pytest.mark.parametrize("h,role", [(5, "H"), (5, "X"), (22, "H"), (22, "X"), (22, "L")])
def test_real_manifest_reader_equals_t4c3_at_equal_bounds(h, role):
    a, b = FR.read_manifest(h, role, FR.END, FR.END), FR3.read_role(h, role, FR.END)
    assert len(a) == len(b) and list(a.columns) == list(b.columns) and all(np.array_equal(a[c].to_numpy(), b[c].to_numpy()) for c in a.columns)
