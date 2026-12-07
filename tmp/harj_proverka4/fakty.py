"""П4: мои числа по бумагам, годам, фильтру — из моих рядов (out/moj_*.parquet, главный скрипт), не из файлов пакета."""
import warnings

import numpy as np
import pandas as pd

import moj as M

warnings.filterwarnings("ignore", message=".*encountered in log")
GODA = list(range(2017, 2026))


def _stroka(d, kol="f"):
    """Сводка по набору строк: М17, пул, даты, строки, замены, М17 без замен (вариант А)."""
    return {"m17": M.m17(d), "pul": M.pul(d), "dat": int(d["date"].nunique()), "strok": int(len(d)), "strok_rv": int((d["rv"] > 0).sum()),
            "zamen": int(d["repl"].sum()), "dolya": 100.0 * d["repl"].sum() / len(d), "bez": M.m17(d, kol="f_bez"), "rv0": int((d["rv"] <= 0).sum())}


def fakty(h):
    a, y, t = M.moi_ryady(h)
    vse = pd.concat([a, y], ignore_index=True)
    god = a["date"].dt.year
    F = {"h": h, "a": a, "y": y, "t": t, "vse": vse}
    # по бумагам
    pb = pd.DataFrame({"do2025": M.po_bumagam(a), "po_godam": np.mean([M.po_bumagam(a[god == g]) for g in GODA], axis=0),
                       "do0302": M.po_bumagam(vse), "jf": M.po_bumagam(y)})
    pb["bez_do2025"], pb["bez_do0302"] = M.po_bumagam(a, kol="f_bez"), M.po_bumagam(vse, kol="f_bez")
    F["bum"] = pb
    # по годам
    F["god"] = {g: _stroka(a[god == g]) for g in GODA}
    F["god"][2026] = _stroka(y)
    F["do2025"], F["do0302"] = _stroka(a), _stroka(vse)
    F["sr9"] = {"m17": float(np.mean([F["god"][g]["m17"] for g in GODA])), "pul": float(np.mean([F["god"][g]["pul"] for g in GODA]))}
    # чтение Б
    b = a[a["tp"] <= pd.Timestamp("2025-12-31")]
    F["B"] = {"m17": M.m17(b), "snyato": int(((a["rv"] > 0) & (a["tp"] > pd.Timestamp("2025-12-31"))).sum())}
    # тест 2019
    tg = t["date"].dt.year
    F["test"] = {"t2019": M.po_bumagam(t[tg == 2019]), "v2018": M.po_bumagam(t[tg == 2018]), "obsh": M.po_bumagam(a[god == 2019]),
                 "strok2019": int(((tg == 2019) & (t["rv"] > 0)).sum()), "strok2018": int(((tg == 2018) & (t["rv"] > 0)).sum()),
                 "zamen2019": int(t.loc[tg == 2019, "repl"].sum())}
    F["T"], F["V"], F["O"] = float(F["test"]["t2019"].mean()), float(F["test"]["v2018"].mean()), float(F["test"]["obsh"].mean())
    # вклад года в М17 full (определение GLAVA3, раздел 2)
    p = a[a["rv"] > 0].copy()
    p["q"], p["g"] = M.qlike(p["rv"], p["f"]), p["date"].dt.year
    nb = p.groupby("ticker")["q"].size()
    F["vklad"] = {g: float((p[p["g"] == g].groupby("ticker")["q"].sum() / nb).mean()) for g in GODA}
    F["ves"] = {g: float((p[p["g"] == g].groupby("ticker")["q"].size() / nb).mean()) for g in GODA}
    # RMSE и MAE на уровнях RV, x 1e4, пул строк rv > 0 (собственные ключи)
    for im, d in (("do2025", a), ("do0302", vse)):
        e = d[d["rv"] > 0]
        F[im]["rmse"], F[im]["mae"] = 1e4 * float(np.sqrt(((e["rv"] - e["f"]) ** 2).mean())), 1e4 * float((e["rv"] - e["f"]).abs().mean())
    return F


def status(otkl):
    x = abs(otkl)
    return "±1 %" if x <= 1 else "±1,5 %" if x <= 1.5 else "±2 %" if x <= 2 else "нет"


def D_bez(F3, T, bumaga=None, period="do2025", kol="f"):
    """D, % по шести числам без одной бумаги: full — среднее по 16, тест 2019 — по тем же 16."""
    o = []
    for h in M.GORIZONTY:
        d = F3[h]["a"] if period == "do2025" else F3[h]["vse"]
        s = M.po_bumagam(d, kol=kol).drop(bumaga) if bumaga else M.po_bumagam(d, kol=kol)
        o.append(M.otkl(float(s.mean()), M.CEL_FULL[h]))
    for h in M.GORIZONTY:
        s = F3[h]["test"]["t2019"].drop(bumaga) if bumaga else F3[h]["test"]["t2019"]
        o.append(M.otkl(float(s.mean()), M.CEL_TEST[h]))
    return max(abs(x) for x in o), o
