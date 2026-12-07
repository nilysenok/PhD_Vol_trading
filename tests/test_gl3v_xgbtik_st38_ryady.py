"""ИТ-Л2 (st38_ryady, st38_sverka): запись и побитная проверка файлов на синтетике во временном каталоге, разбор VYBOR_K11.csv, сверки с K14; подмена файла ловится `--check`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st38_ryad import TP_RV, cells

from models_v2.gl3v.xgbtik import st38_ryad as R, st38_ryady as Y, st38_sverka as V

FORMS = {1: "T2v", 5: "T2a", 22: "T2a"}


def frames() -> dict:
    return Y.build_frames({h: {"rows_v": cells(4), "rows_o": cells(5), "tp_rv": TP_RV, "form": f} for h, f in FORMS.items()})


def test_write_check_roundtrip(tmp_path):
    fr = frames()
    sums = Y.write_frames(fr, tmp_path)
    assert len(sums) == 24 and len(fr) == 12 and (tmp_path / Y.SUMS).exists()  # 4 таблицы × 3 горизонта × (parquet, csv)
    assert sums == Y.read_sums(tmp_path)
    assert Y.check_files(fr, tmp_path) == []
    assert Y.check_files(frames(), tmp_path) == [], "пересчёт даёт те же файлы побитно"


def test_check_catches_tampering(tmp_path):
    fr = frames()
    Y.write_frames(fr, tmp_path)
    name = "XGB_X026_h5"
    csv = tmp_path / f"{name}.csv"
    csv.write_text(csv.read_text().replace(",False,", ",True,", 1))  # подмена csv: sha256 не равен записанному
    assert any("csv" in b for b in Y.check_files(fr, tmp_path))
    Y.write_frames(fr, tmp_path)
    assert Y.check_files(fr, tmp_path) == []
    bad = fr[name].copy()
    bad.loc[0, "f"] *= 1.0000001  # parquet подменён и sha256 пересчитан — ловит побитная сверка с пересчётом
    bad.to_parquet(tmp_path / f"{name}.parquet", index=False)
    Y.write_frames({**fr, name: bad}, tmp_path)
    assert any("не равен пересчёту" in b for b in Y.check_files(fr, tmp_path))


def test_year_files_and_columns(tmp_path):
    fr = frames()
    t = fr["XGB_X026_POTERI_T2019_h1"]
    assert list(t.columns) == R.SERIES_COLS + R.LOSS_EXTRA + ["rol"] and set(t["date"].dt.year) == {2019} and len(t) == 3
    assert list(fr["XGB_X026_h1"].columns) == R.SERIES_COLS and len(fr["XGB_X026_h1"]) == 6
    assert list(fr["XGB_X026_T2019_h22"].columns) == R.SERIES_COLS + ["rol"]
    assert not np.allclose(fr["XGB_X026_h1"]["f"], fr["XGB_X026_h5"]["f"]), "h1 — форма T2v, h5 — T2a: формы разные"


def test_selection_parse(tmp_path):
    p = tmp_path / "v.csv"
    p.write_text("h;status;stupen;forma;gruppa;M17_dev;dev_k_K14;M17_full_A;M17_full_B;M17_2019\n"
                 "1;допущена;S1;T2v;g;0,28;0,95;0,377919;0,378051;0,269554\n5;допущена;S5;T2a;g;0,37;0,97;0,670719;0,671226;0,379763\n22;допущена;S22;T2a;g;0,5;0,97;0,801046;0,803130;0,430517\n")
    s = Y.load_selection(p)
    assert s[1] == {"stage": "S1", "form": "T2v", "A": 0.377919, "B": 0.378051, "T19": 0.269554} and s[22]["B"] == 0.803130
    p.write_text(p.read_text().splitlines()[0] + "\n1;допущена;S1;T2v;g;0,28;0,95;0,3;0,3;0,2\n")
    with pytest.raises(ValueError):
        Y.load_selection(p)


def test_vs_vybor_six_digits():
    L = R.make_losses(R.make_series(cells(4), cells(5), "T2a", TP_RV))
    t = R.year_slice(L, 2019, "test2019")
    sel = {"A": R.m17(L, "A"), "B": R.m17(L, "B"), "T19": R.m17(t)}
    assert all(ok for *_, ok in V.vs_vybor(L, t, {k: round(v, 6) for k, v in sel.items()}).values())
    off = V.vs_vybor(L, t, {**sel, "A": sel["A"] + 2e-6})  # расхождение в 6-м знаке
    assert not off["A"][2] and off["B"][2]


def test_vs_k14_keys_rv_and_dt():
    s = R.make_series(cells(4), cells(5), "T2a", TP_RV)
    L = R.make_losses(s)
    k_s, k_l = s.copy(), L.copy()
    ok = V.vs_k14(s, k_s, L, k_l)
    assert (ok["only_version"], ok["only_k14"], ok["rv_rel"], ok["diff_ok"]) == (0, 0, 0.0, True) and abs(ok["sum_dt"]) < 1e-15 and V.problems({}, ok, 6) == []
    k_s2 = k_s.iloc[1:].copy()  # у K14 нет строки: расхождение множеств показано
    k_s2.loc[k_s2.index[0], "rv"] *= 1 + 1e-9
    r = V.vs_k14(s, k_s2, L, k_l)
    assert (r["only_version"], r["only_k14"]) == (1, 0) and r["rv_rel"] > 1e-12
    assert any("ключи" in p for p in V.problems({}, r, 6)) and any("rv не совпал" in p for p in V.problems({}, r, 6))
    assert any("строк" in p for p in V.problems({}, ok, 39492))


def test_rv_rel_nan_handling():
    a = pd.DataFrame({"ticker": ["A", "A"], "date": pd.to_datetime(["2025-12-29", "2025-12-30"]), "rv": [np.nan, 1.0]})
    b = a.assign(rv=[np.nan, 1.0])
    assert V.rv_rel(a, b) == 0.0
    assert V.rv_rel(a, b.assign(rv=[1.0, 1.0])) == float("inf"), "цель пуста только у одной стороны"
