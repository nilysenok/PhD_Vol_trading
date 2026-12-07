"""П5, к G7: ряды справочного счёта «без исключения IRAO» (data/regen/gl3v/HARJ/PRIL/, шесть файлов) против моего счёта — прогноз, признак замены, строки; меняются ли прогнозы только у IRAO.
Нужен ещё и потому, что запуск тестов пакета (test_recount_equals_recorded_file -> pr_spravka.check -> compute) переписывает эти шесть файлов: содержимое после перезаписи сверено здесь.
Запуск из корня копии: python3 tmp/harj_proverka5/irao_ryady.py   (3 прогона full и 3 акта теста 2019, вариант «без исключения» — тот же, что в главном скрипте)"""
import datetime
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "tmp/harj_proverka3")
import plib as L  # noqa: E402

L.N_MIN = 100
KEY = (0.625, (5, 6, 8, 10, 12), 62, 1.25)
PRIL = "data/regen/gl3v/HARJ/PRIL"
BASE = "K14.L6250.J5-6-8-10-12.W62.U125"
panel = L.read_panel()
orig = L.prep_ticker


def no_excl(g, lags, lam, lag_sign=1):
    pt = orig(g, lags, lam, lag_sign)
    pt["defect"] = np.zeros(len(pt["defect"]), bool)
    return pt


bad, worst = [], 0.0
for p in sorted(glob.glob(f"{PRIL}/*")):
    print(f"  {os.path.basename(p)}: изменён {datetime.datetime.fromtimestamp(os.path.getmtime(p)):%d.%m.%Y %H:%M:%S}")
for h in L.H:
    with_ex = {"full": L.run_full(panel, KEY, h, range(2017, 2026))[0], "t2019": L.run_test(panel, KEY, h)[0]}
    L.prep_ticker = no_excl
    try:
        mine = {"full": L.run_full(panel, KEY, h, range(2017, 2026))[0], "t2019": L.run_test(panel, KEY, h)[0]}
    finally:
        L.prep_ticker = orig
    for kind in ("full", "t2019"):
        pk = pd.read_parquet(f"{PRIL}/{BASE}.{kind}_h{h}.bez_isklyucheniya.parquet")
        assert pd.to_datetime(pk["date"]).max() <= L.LIMIT and pd.to_datetime(pk["tp"]).max() <= L.LIMIT
        m = mine[kind].merge(pk[["date", "ticker", "f", "repl"]], on=["date", "ticker"], how="outer", suffixes=("", "_p"), indicator=True)
        out = int((m["_merge"] != "both").sum())
        m = m[m["_merge"] == "both"]
        rel = float((np.abs(m["f"] - m["f_p"]) / m["f_p"]).max())
        rp = int((m["repl"].to_numpy(bool) != m["repl_p"].to_numpy(bool)).sum())
        worst = max(worst, rel)
        a, b = with_ex[kind].set_index(["ticker", "date"])["f"], mine[kind].set_index(["ticker", "date"])["f"]
        changed = sorted(set((a != b)[(a != b)].index.get_level_values(0)))
        years = (2019,) if kind == "t2019" else range(2017, 2026)
        print(f"h{h} {kind}: строк {len(m)}, вне пересечения {out}, прогноз отн. {rel:.2e}, признак замены различается в {rp}; М17 по файлу {L.m17(pk, years):.6f}, моё {L.m17(mine[kind], years):.6f}; бумаги с изменившимся прогнозом: {changed}")
        if out or rp or rel > 1e-9 or changed != ["IRAO"]:
            bad.append(f"h{h} {kind}")
print(f"наибольшее отн. расхождение прогноза с рядами PRIL: {worst:.2e} (допуск 1e-09)")
print("ряды «без исключения» OK" if not bad else f"НЕ OK: {bad}")
raise SystemExit(1 if bad else 0)
