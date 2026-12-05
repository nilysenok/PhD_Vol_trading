"""K10: таблицы круга 4 (KRUG_4*.csv) из результатов `krug4_schet.schitat`; DSR с N = 159; перцентили против W13. Определения — KRUG_4_opredeleniya.md.

Основа — таблицы кругов 1–3 (`krug_tablicy`, `krug2_tablicy`, `krug3_tablicy`, не менялись); здесь — номера попыток 130–159, сводка по 10 вариантам, параметры наборов больше 50.
"""
import json

import numpy as np
import pandas as pd

from . import dvizhok, krug2_tablicy as kt, krug3_tablicy as kt3, krug_tablicy, tri_ispolneniya as isp
from .krug4_varianty import POPYTOK_PROSHLYH, POPYTOK_VSEGO


def tablica_kruga(varianty, res, chestnost, vse):
    """30 строк: попытки 130–159 (как в круге 3, столбцы те же, + «вырожденный»)."""
    return kt.pometit_vyrozhdennye(krug_tablicy.tablica_kruga(varianty, res, chestnost, vse, smeshenie=POPYTOK_PROSHLYH))


def luchshij(df):
    """Лучший вариант круга 4: наименьшая мера при основном исполнении среди невырожденных; ничья — меньший номер попытки; невырожденных нет — None."""
    return kt3.luchshij(df)


def luchshaya_proshlyh(dfs):
    """(вариант, круг, мера %) — лучший невырожденный прошлых кругов при закрытии d; dfs = {1: df1, 2: df2, 3: df3}; значение — из файлов, не округлённое."""
    t = kt3.luchshie_po_krugam(dfs)
    t = t[(t.ispolnenie == "zakrytie_d") & (t.variant != "нет")].sort_values(["mera_pct", "krug"])
    r = t.iloc[0]
    return r.variant, int(r.krug), float(r.mera_pct)


def _mediana(x):
    return float(x.median()) if len(x) else float("nan")


def svodka(df):
    """По исполнениям: лучший невырожденный, лучший по букве правил (с вырожденными), число вырожденных, медианы по 10 вариантам и по невырожденным."""
    out = []
    for ispoln, g in df.groupby("ispolnenie", sort=False):
        n = g[g.vyrozhdennyj == "нет"].sort_values(["mera_pct", "popytka"])
        a = g.sort_values(["mera_pct", "popytka"]).iloc[0]
        b = n.iloc[0] if len(n) else None
        out.append({"ispolnenie": ispoln, "luchshij_nevyrozhdennyj": b.variant if b is not None else "нет", "mera_pct": b.mera_pct if b is not None else float("nan"),
                    "planka": b.planka if b is not None else "нет", "luchshij_s_vyrozhdennymi": a.variant, "mera_s_vyrozhdennymi_pct": a.mera_pct,
                    "vyrozhdennyh": int((g.vyrozhdennyj == "да").sum()), "mediana_mery_10_pct": _mediana(g.mera_pct), "mediana_sharpe_S1_10": _mediana(g.S1_sharpe_izbytochnyj),
                    "mediana_sharpe_S2_10": _mediana(g.S2_sharpe_izbytochnyj), "mediana_mery_nevyrozhd_pct": _mediana(n.mera_pct),
                    "mediana_sharpe_S1_nevyrozhd": _mediana(n.S1_sharpe_izbytochnyj), "mediana_sharpe_S2_nevyrozhd": _mediana(n.S2_sharpe_izbytochnyj)})
    return pd.DataFrame(out)


def _modalnye(sg, chisla):
    """Самое частое значение каждого сигнального параметра по набору (chisla[i] — число комбинаций сигнала i): {параметр: [значение, доля набора]}."""
    summa, po_param = int(np.sum(chisla)), {}
    for i, c in enumerate(chisla):
        for nazv, znach in sg[i].items():
            d = po_param.setdefault(nazv, {})
            d[znach] = d.get(znach, 0) + int(c)
    return {nazv: [z, cn / summa] for nazv, d in po_param.items() for z, cn in [max(d.items(), key=lambda kv: (kv[1], -kv[0]))]}


def tablica_parametrov(v, res):
    """Лучший: набор до 50 комбинаций — как в круге 1 (строка на комбинацию); больше 50 (Y02–Y05) — строка на клетку: число комбинаций, сигналы, модальные значения параметров."""
    razmery = [len(x["ks"]) for e in range(3) for x in res[(v.nomer, e)]["vybory"].values()]
    if max(razmery) <= 50:
        return krug_tablicy.tablica_parametrov(v, res)
    rows = []
    for e in range(3):
        for (sid, t, g), x in sorted(res[(v.nomer, e)]["vybory"].items()):
            sg, rg, eg = dvizhok.seti(sid)
            ks, na_signal = np.asarray(x["ks"], int), len(rg) * len(eg)
            chisla = np.bincount(ks // na_signal, minlength=len(sg))
            i = int(np.argmax(chisla))
            rows.append({"variant": v.nomer, "ispolnenie": isp.ISPOLNENIYA[e], "strategiya": sid, "bumaga": t, "god": g, "n_kombinacij": len(ks),
                         "dolya_setki_pct": len(ks) / (len(sg) * na_signal) * 100, "n_signalov": int((chisla > 0).sum()), "signal_modalnyj": json.dumps(sg[i], ensure_ascii=False),
                         "dolya_modalnogo_signala": chisla[i] / len(ks), "modalnye_parametry_signala": json.dumps(_modalnye(sg, chisla), ensure_ascii=False),
                         "max_sharpe_okna": float(np.max(x["ocenki"])), "min_sharpe_okna": float(np.min(x["ocenki"]))})
    return pd.DataFrame(rows)


def popytki_sharpe(dfs):
    """{sid: [годовые Шарпы всех попыток]} из таблиц кругов 1–4 (круг 2: W13 — медианы повторов, как в таблице)."""
    popytok = {sid: [x for d in dfs.values() for x in d[f"{sid}_sharpe_izbytochnyj"]] for sid in ("S1", "S2")}
    assert len(popytok["S1"]) == POPYTOK_VSEGO == len(popytok["S2"]), len(popytok["S1"])
    return popytok


def protiv_sluchajnogo(df, povtory):
    """Для каждого из 10 вариантов при каждом исполнении — перцентили Шарпа S1, Шарпа S2 и меры в распределении 200 повторов W13 (то же исполнение); 30 строк."""
    return kt3.protiv_sluchajnogo({4: df}, povtory)
