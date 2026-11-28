"""Р5-VER6: самопроверка — подложенные ошибки в таблицах (в памяти, файлы не меняются) должны давать расхождения.
Мутанты: 3.2 итог 2020 h1 +0,0005; 3.2 «Среднее» исправленный h5 +0,001; 3.3 итог XGBoost h5 +0,001; 3.8 QLIKE гибрид h22 +0,0005;
3.8 RMSE HAR-J h1 +0,01; 3.9 h22 +0,0005; 3.7 DM LightGBM h1 +0,01 и p Холма; 3.7 статус h1 XGBoost подменён.
Запуск: python3 -W ignore w8_mut.py"""
import contextlib
import io
import runpy
from pathlib import Path

import pandas as pd

H = Path(__file__).parent
orig = pd.read_csv


def mk(mut):
    def rc(path, *a, **k):
        d = orig(path, *a, **k)
        n = Path(str(path)).name
        if n in mut:
            mut[n](d)
        return d
    return rc


def add(df, mask, col, delta):
    i = df.index[mask][0]
    df.loc[i, col] = float(str(df.loc[i, col]).replace(",", ".")) + delta


MUTS = {
    "3.2 итог 2020 h1": ("w3_tabs.py", {"TAB_ITOG_3.2.csv": lambda d: add(d, (d.строка == "2020") & (d.столбец == "QLIKE H = 1"), "итоговый", 5e-4)}),
    "3.2 Среднее испр h5": ("w3_tabs.py", {"TAB_ITOG_3.2.csv": lambda d: add(d, d.строка.str.startswith("Среднее") & (d.столбец == "QLIKE H = 5"), "исправленный", 1e-3)}),
    "3.3 итог XGBoost h5": ("w3_tabs.py", {"TAB_ITOG_3.3.csv": lambda d: add(d, (d.строка == "XGBoost") & (d.столбец == "H = 5"), "итоговый", 1e-3)}),
    "3.8 QLIKE гибрид h22": ("w3_tabs.py", {"TAB_ITOG_3.8.csv": lambda d: add(d, (d.строка == "QLIKE Гибридная") & d.столбец.str.contains("22"), "итоговый", 5e-4)}),
    "3.8 RMSE HAR-J h1": ("w3_tabs.py", {"TAB_ITOG_3.8.csv": lambda d: add(d, d.строка.str.startswith("RMSE") & d.строка.str.endswith("HAR-J") & d.столбец.str.contains("= 1 "), "итоговый", 1e-2)}),
    "3.9 h22": ("w3_tabs.py", {"TAB_ITOG_3.9.csv": lambda d: add(d, d.строка == "H=22", "итоговый", 5e-4)}),
    "3.7 статус h1 XGBoost": ("w4_dm.py", {"TAB_ITOG_3.7.csv": lambda d: d.__setitem__("статус", d["статус"].where(~d.строка.eq("h=1: XGBoost"), "подтверждена по принятому критерию"))}),
    "3.7 p Холма h5 HAR-J": ("w4_dm.py", {"TAB_ITOG_3.7.csv": lambda d: d.__setitem__("итоговый", d["итоговый"].where(~d.строка.eq("h=5: HAR-J"), "1,407 / 0,07979 / 0,05585 / 0,0789"))}),
}
caught = 0
for name, (script, mut) in MUTS.items():
    pd.read_csv = mk(mut)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            runpy.run_path(str(H / script), run_name="__main__")
    finally:
        pd.read_csv = orig
    out = buf.getvalue()
    n_bad = out.count("РАСХ ") if script == "w3_tabs.py" else int([l for l in out.splitlines() if l.startswith("строк DM")][0].split("расхождений:")[1].split()[0])
    caught += n_bad > 0
    print(f"мутант «{name}»: расхождений {n_bad} -> {'поймано' if n_bad else 'НЕ ПОЙМАНО'}")
print("поймано", caught, "из", len(MUTS))
