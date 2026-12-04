"""K8: таблицы круга 2 (KRUG_2*.csv) из результатов `krug2_schet.schitat` и KRUG_1_vyrozhdennye.csv из KRUG_1.csv. Определения — KRUG_2_opredeleniya.md."""
import json

import numpy as np
import pandas as pd

from . import dvizhok, krug_mera as km, krug_tablicy, tri_ispolneniya as isp

POPYTOK_KRUGA_1 = 54
KONTROL = "W13"                                                   # случайный контроль: в лучшие не входит
QUANTILI = ("S1_sharpe_q05", "S1_sharpe_q95", "S2_sharpe_q05", "S2_sharpe_q95", "mera_q05", "mera_q95")


def pometit_vyrozhdennye(df):
    """Столбец «вырожденный» (да/нет) — по экспозиции строки (у W13 — медианной)."""
    df = df.copy()
    pos = list(df.columns).index("planka") + 1
    df.insert(pos, "vyrozhdennyj", ["да" if km.vyrozhdennyj(r.S1_ekspoziciya_pct, r.S2_ekspoziciya_pct) else "нет" for r in df.itertuples()])
    return df


def tablica_kruga(varianty, res, chestnost, vse):
    """39 строк: попытки 55–93; у W13 показатели и отклонения — по медианам повторов, `mera_pct` — медиана меры, `mera_mediannyh_pct` — мера медиан, квантили."""
    df = krug_tablicy.tablica_kruga(varianty, res, chestnost, vse, smeshenie=POPYTOK_KRUGA_1)
    df["mera_mediannyh_pct"] = np.nan
    for c in QUANTILI:
        df[c] = np.nan
    for i, r in df[df.variant == KONTROL].iterrows():
        e = isp.ISPOLNENIYA.index(r.ispolnenie)
        x = res[(KONTROL, e)]
        df.loc[i, "mera_mediannyh_pct"] = r.mera_pct
        df.loc[i, "mera_pct"] = float(np.median(x["mery"]))
        df.loc[i, "planka"] = km.planka(float(np.median(x["mery"])))
        for c in QUANTILI:
            df.loc[i, c] = x["kvantili"][c]
    return pometit_vyrozhdennye(df)


def luchshij(df, mesto=0):
    """Лучший вариант круга: наименьшая мера при основном исполнении среди невырожденных, без W13; ничья — меньший номер попытки."""
    g = df[(df.ispolnenie == "zakrytie_d") & (df.variant != KONTROL) & (df.vyrozhdennyj == "нет")]
    return g.sort_values(["mera_pct", "popytka"]).iloc[mesto].variant


def svodka(df):
    """По исполнениям: лучший невырожденный (W01–W12), лучший по букве правил (с вырожденными), медианы по 13 вариантам и по W01–W12."""
    out = []
    for ispoln, g in df.groupby("ispolnenie", sort=False):
        w = g[g.variant != KONTROL]
        b = w[w.vyrozhdennyj == "нет"].sort_values(["mera_pct", "popytka"]).iloc[0]
        a = w.sort_values(["mera_pct", "popytka"]).iloc[0]
        out.append({"ispolnenie": ispoln, "luchshij_nevyrozhdennyj": b.variant, "mera_pct": b.mera_pct, "planka": b.planka,
                    "luchshij_s_vyrozhdennymi": a.variant, "mera_s_vyrozhdennymi_pct": a.mera_pct, "vyrozhdennyh": int((w.vyrozhdennyj == "да").sum()),
                    "mediana_mery_13_pct": float(g.mera_pct.median()), "mediana_sharpe_S1_13": float(g.S1_sharpe_izbytochnyj.median()),
                    "mediana_sharpe_S2_13": float(g.S2_sharpe_izbytochnyj.median()), "mediana_mery_W01_W12_pct": float(w.mera_pct.median()),
                    "mediana_sharpe_S1_W01_W12": float(w.S1_sharpe_izbytochnyj.median()), "mediana_sharpe_S2_W01_W12": float(w.S2_sharpe_izbytochnyj.median())})
    return pd.DataFrame(out)


def tablica_parametrov(v, res):
    """Выбранные комбинации лучшего: как в круге 1; для видов, где голосуют все комбинации сигнала (top > 10), — выбранный сигнал на клетку и число комбинаций."""
    if v.top <= 10:
        return krug_tablicy.tablica_parametrov(v, res)
    rows = []
    for e in range(3):
        for (sid, t, g), x in sorted(res[(v.nomer, e)]["vybory"].items()):
            sg = dvizhok.seti(sid)[0]
            i, _, _ = dvizhok.razlozhit(sid, x["top10"][0][0])
            rows.append({"variant": v.nomer, "ispolnenie": isp.ISPOLNENIYA[e], "strategiya": sid, "bumaga": t, "god": g, "rang": "все комбинации сигнала",
                         "n_kombinacij": len(x["top10"]), "signal": json.dumps(sg[i], ensure_ascii=False), "risk": "все", "sloj": "все", "ocenka_kriteriya": x["top10"][0][1]})
    return pd.DataFrame(rows)


def tablica_dopuskov(res, varianty):
    rows = [dict(r, ispolnenie=isp.ISPOLNENIYA[r.pop("e")]) for v in varianty if v.dopusk for e in range(3) for r in map(dict, res[(v.nomer, e)]["dopusk"])]
    return pd.DataFrame(rows)


def perc(x, v):
    """Доля значений x не больше v, % (при совпадении — середина)."""
    x = np.asarray(x, float)
    return float((np.sum(x < v) + 0.5 * np.sum(x == v)) / len(x) * 100)


def protiv_sluchajnogo(df1, df2, povtory):
    """Для каждого варианта кругов 1 и 2 при каждом исполнении — перцентили Шарпа S1, Шарпа S2 и меры в распределении 200 повторов W13 (то же исполнение)."""
    rows = []
    for krug, df in ((1, df1), (2, df2)):
        for r in df.itertuples():
            p = povtory[povtory.ispolnenie == r.ispolnenie]
            rows.append({"krug": krug, "variant": r.variant, "ispolnenie": r.ispolnenie, "S1_sharpe": r.S1_sharpe_izbytochnyj, "S2_sharpe": r.S2_sharpe_izbytochnyj,
                         "mera_pct": r.mera_pct, "perc_S1_sharpe": perc(p.S1_sharpe_izbytochnyj, r.S1_sharpe_izbytochnyj),
                         "perc_S2_sharpe": perc(p.S2_sharpe_izbytochnyj, r.S2_sharpe_izbytochnyj), "perc_mera": perc(p.mera_pct, r.mera_pct), "povtorov": len(p)})
    return pd.DataFrame(rows)


def vyrozhdennye_kruga_1(df1):
    """KRUG_1_vyrozhdennye.csv — справочно, KRUG_1.csv не меняется."""
    df = df1.copy()
    df["vyrozhdennyj"] = ["да" if km.vyrozhdennyj(r.S1_ekspoziciya_pct, r.S2_ekspoziciya_pct) else "нет" for r in df.itertuples()]
    return df[["popytka", "variant", "imya", "ispolnenie", "S1_ekspoziciya_pct", "S2_ekspoziciya_pct", "mera_pct", "planka", "vyrozhdennyj"]]


def chitaemaya(df):
    """Таблица 13 вариантов для KRUGI.md: Шарп S1 / S2, мера (планка), «вырожденный» при трёх исполнениях; по возрастанию меры при закрытии d."""
    cols = ["| № | вариант | Шарп S1 / S2, закрытие d | мера, % (планка) | вырожд. | Шарп S1 / S2, открытие d+1 | мера, % | вырожд. | Шарп S1 / S2, закрытие d+1 | мера, % | вырожд. |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda r: f"{r.S1_sharpe_izbytochnyj:.2f} / {r.S2_sharpe_izbytochnyj:.2f}"
    for r in df[df.ispolnenie == "zakrytie_d"].sort_values(["mera_pct", "popytka"]).itertuples():
        a = df[(df.variant == r.variant) & (df.ispolnenie == "otkrytie_d1")].iloc[0]
        b = df[(df.variant == r.variant) & (df.ispolnenie == "zakrytie_d1")].iloc[0]
        cols.append(f"| {r.variant} | {r.imya} | {f(r)} | {r.mera_pct:.1f} ({r.planka}) | {r.vyrozhdennyj} | {f(a)} | {a.mera_pct:.1f} | {a.vyrozhdennyj} | {f(b)} | {b.mera_pct:.1f} | {b.vyrozhdennyj} |")
    return "\n".join(cols)
