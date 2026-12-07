"""xgbtik, лист К8-Л2: цель строк января 2026 из панели (`st26_cel`) и сверка пересчитанных строк ячейки с файлом побитно (`st26_stroki.compare_old`); мутанты."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import st26_cel as C, st26_stroki as S


def small(h=1):
    """Матрица из двух бумаг по 4 строки: цель h = 1 у первых трёх строк, у последней пуста; панель знает цель последней строки (январь 2026)."""
    d = pd.to_datetime(["2025-12-26", "2025-12-29", "2025-12-30", "2026-01-05"])
    rows = []
    for t in ("AAA", "BBB"):
        rows.append(pd.DataFrame({"ticker": t, "date": d[:3], "y1": [1.0, 2.0, np.nan], "tp1": [d[1], d[2], pd.NaT]}))
    m = pd.concat(rows, ignore_index=True)
    for h in (5, 22):
        m[f"y{h}"], m[f"tp{h}"] = np.nan, pd.NaT
    t = m.copy()
    t.loc[t["y1"].isna(), "y1"], t.loc[t["tp1"].isna(), "tp1"] = 3.0, d[3]
    return m, t


def test_extend_fills_only_empty_and_counts_new_rows():
    m, t = small()
    e = C.extend(m, t)
    assert e["y1"].notna().all() and (e["tp1"] == pd.Timestamp("2026-01-05")).sum() == 2
    n = C.new_rows(m, e, 1)
    assert len(n) == 2 and (n["rv"] == 3.0).all() and (n["tp"] == pd.Timestamp("2026-01-05")).all()
    assert e["y1"].tolist()[:2] == [1.0, 2.0]  # заданные цели не тронуты


def test_extend_refuses_when_panel_disagrees():
    m, t = small()
    t.loc[0, "y1"] = 1.0000001  # цель матрицы и панели расходятся — отказ, а не молчаливая замена
    with pytest.raises(ValueError):
        C.extend(m, t)


def test_check_vs_k14():
    new = pd.DataFrame({"ticker": ["AAA"], "date": [pd.Timestamp("2025-12-30")], "rv": [3.0]})
    ok = new.assign(rv=3.0 * (1 + 1e-14))
    assert C.check_vs_k14(new, ok) < 1e-12
    with pytest.raises(ValueError):
        C.check_vs_k14(new, new.assign(rv=3.0 * (1 + 1e-9)))  # расхождение больше допуска
    with pytest.raises(ValueError):
        C.check_vs_k14(new, new.assign(ticker="ZZZ"))  # строки нет в ряду K14


def test_check_vs_k14_mutant_caught(tmp_path):
    M = H.mod(H.mutant(tmp_path, "st26_cel.py", "if rel > rtol:", "if rel > 1.0:"), "st26_cel")
    new = pd.DataFrame({"ticker": ["AAA"], "date": [pd.Timestamp("2025-12-30")], "rv": [3.0]})
    with pytest.raises(ValueError):
        C.check_vs_k14(new, new.assign(rv=3.1))
    M.check_vs_k14(new, new.assign(rv=3.1))  # мутант пропускает 3 % расхождение — тест выше его бы поймал


def frames():
    old = pd.DataFrame({"ticker": ["A", "A"], "date": pd.to_datetime(["2025-01-02", "2025-01-03"]), "tdate": pd.to_datetime(["2025-01-03", "2025-01-06"]),
                        "rv": [1.0, 2.0], "y": [0.0, 0.7], "yhat": np.array([0.1, 0.2], dtype=np.float32), "s2_tr": 0.3, "s2_val": 0.4})
    return old, old.copy()


def test_compare_old_bitwise_and_missing():
    old, new = frames()
    assert S.compare_old(new, old) == (2, True, 0)
    new2 = new.copy()
    new2["yhat"] = np.nextafter(new2["yhat"].to_numpy(), np.float32(1))  # один ulp — уже не побитно
    assert S.compare_old(new2, old) == (2, False, 0)
    assert S.compare_old(new.iloc[:1], old) == (1, True, 1)  # строка файла без пары в пересчёте


def test_compare_old_mutant_skipping_yhat_caught(tmp_path):
    M = H.mod(H.mutant(tmp_path, "st26_stroki.py", '"y", "yhat", ', '"y", '), "st26_stroki")
    old, new = frames()
    new["yhat"] = np.nextafter(new["yhat"].to_numpy(), np.float32(1))
    assert S.compare_old(new, old)[1] is False
    assert M.compare_old(new, old)[1] is True  # мутант не видит расхождения прогноза — тест выше его бы поймал
