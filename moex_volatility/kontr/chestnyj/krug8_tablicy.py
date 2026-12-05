"""K11: таблицы круга 8 (KRUG_8*.csv) из результатов `krug8_schet.schitat`: строки (24, попытки 235–258), лучший, сводка, параметры лучшего. Определения — KRUG_8_opredeleniya.md.

U07 (контроль произвола ничьих) — как W13 в круге 2: показатели и отклонения по медианам 50 повторов, `mera_pct` — медиана меры, `mera_mediannyh_pct` — мера медиан, квантили.
"""
import json

import numpy as np
import pandas as pd

from . import dvizhok, krug2_tablicy as kt, krug_mera as km, krug_tablicy, tri_ispolneniya as isp
from .krug8_karta import KONTROL, POPYTOK_PROSHLYH

OTDELNYJ_SPISOK = ("u02", "u04", "u05", "u07", "u08", "yakor")      # набор ровно 50 без повторов: строка на комбинацию, как в круге 1


def tablica_kruga(varianty, res, chestnost, vse):
    """24 строки: попытки 235–258, столбцы как в `KRUG_3.csv` (+ «вырожденный»), затем столбцы U07 (медианы/квантили, как у W13 в `KRUG_2.csv`; у остальных пусто)."""
    df = krug_tablicy.tablica_kruga(varianty, res, chestnost, vse, smeshenie=POPYTOK_PROSHLYH)
    df["mera_mediannyh_pct"] = np.nan
    for c in kt.QUANTILI:
        df[c] = np.nan
    for i, r in df[df.variant == KONTROL].iterrows():
        x = res[(KONTROL, isp.ISPOLNENIYA.index(r.ispolnenie))]
        df.loc[i, "mera_mediannyh_pct"] = r.mera_pct
        df.loc[i, "mera_pct"] = float(np.median(x["mery"]))
        df.loc[i, "planka"] = km.planka(float(np.median(x["mery"])))
        for c in kt.QUANTILI:
            df.loc[i, c] = x["kvantili"][c]
    return kt.pometit_vyrozhdennye(df)


def luchshij(df):
    """Лучший вариант круга 8: наименьшая мера при основном исполнении среди невырожденных, без контроля U07; ничья — меньший номер попытки; нет — None."""
    g = df[(df.ispolnenie == "zakrytie_d") & (df.variant != KONTROL) & (df.vyrozhdennyj == "нет")]
    return None if g.empty else g.sort_values(["mera_pct", "popytka"]).iloc[0].variant


def _med(x):
    return float(x.median()) if len(x) else float("nan")


def svodka(df):
    """По исполнениям: лучший невырожденный (без U07), лучший по букве правил (без U07, с вырожденными), число вырожденных, медианы по 8 строкам (с U07) и по невырожденным (без U07)."""
    out = []
    for ispoln, g in df.groupby("ispolnenie", sort=False):
        w = g[g.variant != KONTROL]
        n = w[w.vyrozhdennyj == "нет"].sort_values(["mera_pct", "popytka"])
        a = w.sort_values(["mera_pct", "popytka"]).iloc[0]
        b = n.iloc[0] if len(n) else None
        out.append({"ispolnenie": ispoln, "luchshij_nevyrozhdennyj": b.variant if b is not None else "нет", "mera_pct": b.mera_pct if b is not None else float("nan"),
                    "planka": b.planka if b is not None else "нет", "luchshij_s_vyrozhdennymi": a.variant, "mera_s_vyrozhdennymi_pct": a.mera_pct,
                    "vyrozhdennyh_iz_7": int((w.vyrozhdennyj == "да").sum()), "mediana_mery_8_pct": _med(g.mera_pct), "mediana_sharpe_S1_8": _med(g.S1_sharpe_izbytochnyj),
                    "mediana_sharpe_S2_8": _med(g.S2_sharpe_izbytochnyj), "mediana_mery_nevyrozhd_pct": _med(n.mera_pct),
                    "mediana_sharpe_S1_nevyrozhd": _med(n.S1_sharpe_izbytochnyj), "mediana_sharpe_S2_nevyrozhd": _med(n.S2_sharpe_izbytochnyj)})
    return pd.DataFrame(out)


def tablica_parametrov(v, res):
    """Лучший: набор ровно 50 без повторов — как в круге 1 (строка на комбинацию); U01, U03, U06 — строка на клетку: строк набора, различных комбинаций, сигналов, самый частый сигнал."""
    if v.kriterij in OTDELNYJ_SPISOK:
        return krug_tablicy.tablica_parametrov(v, res)
    rows = []
    for e in range(3):
        for (sid, t, g), x in sorted(res[(v.nomer, e)]["vybory"].items()):
            sg, rg, eg = dvizhok.seti(sid)
            ks, na_signal = np.asarray(x["ks"], int), len(rg) * len(eg)
            chisla = np.bincount(ks // na_signal, minlength=len(sg))
            i = int(np.argmax(chisla))
            rows.append({"variant": v.nomer, "ispolnenie": isp.ISPOLNENIYA[e], "strategiya": sid, "bumaga": t, "god": g, "n_strok_nabora": len(ks), "n_razlichnyh_kombinacij": len(set(ks.tolist())),
                         "n_signalov": int((chisla > 0).sum()), "signal_modalnyj": json.dumps(sg[i], ensure_ascii=False), "dolya_modalnogo_signala": chisla[i] / len(ks),
                         "max_sharpe_okna": float(np.max(x["gruppy"][0])), "procent_verhnih_p": x.get("procent", float("nan"))})
    return pd.DataFrame(rows)
