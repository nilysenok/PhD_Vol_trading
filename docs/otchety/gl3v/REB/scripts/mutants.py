"""REB G7: мутанты. Подложенные ошибки — в копиях (печатные ячейки — в копии TAB в scratchpad; вычислительные — подмена функций
в памяти процесса, выпускные файлы не меняются). Мутант пойман, если появились ячейки со статусом «расхождение»,
которых нет на честном пересчёте."""
import math
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

import rebuild_tables as RT
import reb_ctx as X
import reb_dm as D
import reb_lib as L


def flagged(R):
    return {(r["table"], r["file"], r["row"], r["col"], r["field"]) for r in R.rows if r["status"].startswith("расхождение")}


def run():
    x = X.compute()
    base = flagged(RT.build(x))
    out = []

    def attempt(name, cls, patch=None, tabmut=None):
        restore = []
        tmp = None
        try:
            if patch:
                restore = patch()
            if tabmut:
                tmp = tempfile.mkdtemp(prefix="reb_tab_")
                shutil.copytree(L.GL + "TAB", tmp + "/TAB")
                tabmut(tmp + "/TAB/")
                old_tab = RT.TAB
                RT.TAB = tmp + "/TAB/"
                restore.append(lambda: setattr(RT, "TAB", old_tab))
            xx = X.compute() if patch else x
            new = flagged(RT.build(xx)) - base
        finally:
            for f in restore:
                f()
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)
        out.append((name, cls, len(new), len(new) > 0))
        print("%-52s %-12s новых расхождений %4d  %s" % (name, cls, len(new), "поймано" if new else "НЕ ПОЙМАНО"))

    # M1: подмена числа в выпускной ячейке
    def m1(tabdir):
        p = tabdir + "TAB_ITOG_3.6.csv"
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        i = df.index[(df["строка"] == "HAR-J") & (df["столбец"].str.replace(" ", "").str.lower() == "h=1")][0]
        df.loc[i, "итоговый"] = "%.6f" % (float(df.loc[i, "итоговый"]) + 0.01)
        df.to_csv(p, index=False, encoding="utf-8")
    attempt("M1 подмена числа в ячейке 3.6 HAR-J H=1 (+0,01)", "число", tabmut=m1)

    # M2: сдвиг ряда на +1 день (№ 1): прогноз берётся из строки следующего дня
    def m2():
        orig = L.loss_frame

        def lf(seeds):
            sh = []
            for s in seeds:
                s = s.sort_values(["ticker", "date"]).copy()
                s["f"] = s.groupby("ticker")["f"].shift(-1)
                sh.append(s.dropna(subset=["f"]))
            return orig(sh)
        L.loss_frame = lf
        return [lambda: setattr(L, "loss_frame", orig)]
    attempt("M2 сдвиг ряда прогноза на +1 день (№ 1)", "№ 1", patch=m2)

    # M3: знак Δ (№ 125, 140)
    def m3():
        orig = RT.pct
        RT.pct = lambda a, b: -(a - b) / b * 100.0
        return [lambda: setattr(RT, "pct", orig)]
    attempt("M3 знак Δ в процентных ячейках (№ 125/140)", "№ 125/140", patch=m3)

    # M4: QLIKE окна как среднее годовых (№ 160)
    def m4():
        orig = L.m17

        def m17_bad(lf, tickers_expected=17):
            g = lf.assign(yr=lf["date"].dt.year).groupby(["ticker", "yr"])["loss"].mean().groupby("ticker").mean()
            return float(g.mean())
        L.m17 = m17_bad
        return [lambda: setattr(L, "m17", orig)]
    attempt("M4 QLIKE окна как среднее годовых средних (№ 160)", "№ 160", patch=m4)

    # M5: ddof (№ 12) — в оценке дисперсии DM и в RMSE
    def m5():
        orig_dm = D.dm_hln

        def dm_bad(Dv, h):
            r = orig_dm(Dv, h)
            T = len(Dv)
            scale = math.sqrt((T - 1.0) / T)
            r["dm"] = r["dm"] * scale
            r["dm_hln"] = r["dm_hln"] * scale
            r["p1"] = float(__import__("scipy.stats", fromlist=["t"]).t.sf(r["dm_hln"], T - 1))
            return r
        D.dm_hln = dm_bad
        orig_rm = L.rmse_mae

        def rm_bad(lf):
            a, b = orig_rm(lf)
            n = len(lf)
            return a * math.sqrt(n / (n - 1.0)), b
        L.rmse_mae = rm_bad
        return [lambda: setattr(D, "dm_hln", orig_dm), lambda: setattr(L, "rmse_mae", orig_rm)]
    attempt("M5 ddof = 1 вместо определения проекта (DM, RMSE) (№ 12)", "№ 12", patch=m5)

    # M6: N Холма = строки (№ 103)
    def m6():
        orig = D.holm
        D.holm = lambda ps, m: orig(ps, 3)
        return [lambda: setattr(D, "holm", orig)]
    attempt("M6 N Холма = строки группы (3), а не 9 (№ 103)", "№ 103", patch=m6)

    # M7: нерекомендованная версия (точная вместо рекомендованной)
    def m7():
        orig = L.rec_version

        def rv(h, model, snap=None):
            snap = snap or L.snapshot()
            for v in snap["fix"][str(h)]["versions"]:
                if v["model"] == model and v["role"] == "exact" and not v.get("recommended"):
                    return v
            return orig(h, model, snap)
        L.rec_version = rv
        return [lambda: setattr(L, "rec_version", orig)]
    attempt("M7 версия подменена на нерекомендованную (exact)", "версия", patch=m7)

    ok = sum(1 for o in out if o[3])
    print("мутантов %d, поймано %d" % (len(out), ok))
    return out


if __name__ == "__main__":
    o = run()
    if "--write" in sys.argv:
        pd.DataFrame(o, columns=["мутант", "класс", "новых расхождений", "поймано"]).to_csv(L.REB + "MUTANTS.csv", index=False, encoding="utf-8")
    sys.exit(0 if all(r[3] for r in o) else 1)
