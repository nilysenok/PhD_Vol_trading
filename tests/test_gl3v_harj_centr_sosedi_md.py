"""HARJ-CENTR, К6: таблица соседей `--sosedi ID --out ПРЕФИКС` — `.md` (таблицы не шире 60 знаков, клетки номерами со списком) и `.csv`; числа и доли равны `ct_sosedi.summary`; не посчитанный сосед помечен.
Мутанты: имя клетки в таблице (строка шире 60); доля соседей считает центр; перепутаны ±2 и ±3."""
from __future__ import annotations

import io

import pandas as pd

from models_v2.gl3v.harj_centr import ct_sosedi as N, ct_spec as S, k6_sosedi_md as SM

CID = "K14.L6250.J5-6-8-10-12.W62.U125"


def fake_rows() -> list:
    """Центр и 15 соседей: i-й сосед с отклонением i·0,25 % по всем шести числам (в ±2 % — до 8-го включительно, в ±3 % — до 12-го); 15-й не посчитан."""
    key = S.key_of_id(CID)
    rows = [{"os": "центр", "key": key, "id": CID, "krug": 14, "dev": [0.5] * 6, "ok2": True, "ok3": True}]
    for i, (axis, nk) in enumerate(N.neighbors(key), 1):
        dev = None if i == 15 else [0.25 * i] * 6
        rows.append({"os": axis, "key": nk, "id": f"K15.{S.spec_str(*nk)}", "krug": 15, "dev": dev, "ok2": dev is not None and 0.25 * i <= 2.0, "ok3": dev is not None and 0.25 * i <= 3.0})
    return rows


def test_md_has_15_neighbors_shares_and_list():
    rows = fake_rows()
    assert len(rows) == 16
    text = SM.md_text(CID, "Соседи", rows)
    assert all(len(x) <= 60 for x in text.splitlines() if x.startswith("|"))
    assert "Соседей 15, посчитано 14. В ±2 %: 8 из 14 (57,1 %); в ±3 %: 12 из 14 (85,7 %)." in text
    assert text.count(" (не посчитана)") == 1 and "15 — " in text and CID in text.split("## Номер — клетка", 1)[1]
    assert "| 8 | " in text and "| 15 | " not in text.split("## Тест 2019", 1)[0]  # не посчитанного нет в таблицах чисел


def test_mutant_names_in_table_would_be_wide():
    rows = fake_rows()
    assert max(len(f"| {r['id']} | {r['os']} | 12,50 | 12,50 | 12,50 | нет | нет |") for r in rows) > 60  # имена клеток в таблице не поместились бы


def test_csv_columns_and_flags():
    rows = fake_rows()
    df = pd.read_csv(io.StringIO(SM.csv_text(rows)))
    assert list(df["nomer"]) == list(range(16)) and df.loc[0, "os"] == "центр" and not df.loc[15, "poschitano"]
    assert df.loc[1:14, "v_2"].sum() == 8 and df.loc[1:14, "v_3"].sum() == 12  # соседи 1…14; ±2 и ±3 не перепутаны
    assert list(df.columns[4:10]) == N.DEV_COLS and df.loc[8, N.DEV_COLS[0]] == 2.0
