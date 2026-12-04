"""K9: таблицы круга 3 (KRUG_3*.csv) из результатов `krug3_schet.schitat`; сводная по кругам 1–3 и перцентили против W13. Определения — KRUG_3_opredeleniya.md."""
import json

import numpy as np
import pandas as pd

from . import dvizhok, krug2_tablicy as kt, krug_mera as km, krug_tablicy, tri_ispolneniya as isp

POPYTOK_PROSHLYH = 93                                      # 54 круга 1 + 39 круга 2


def tablica_kruga(varianty, res, chestnost, vse):
    """36 строк: попытки 94–129, как в круге 2 без столбцов W13 (+ «вырожденный»)."""
    return kt.pometit_vyrozhdennye(krug_tablicy.tablica_kruga(varianty, res, chestnost, vse, smeshenie=POPYTOK_PROSHLYH))


def luchshij(df):
    """Лучший вариант круга 3: наименьшая мера при основном исполнении среди невырожденных; ничья — меньший номер попытки; невырожденных нет — None."""
    g = df[(df.ispolnenie == "zakrytie_d") & (df.vyrozhdennyj == "нет")]
    return None if g.empty else g.sort_values(["mera_pct", "popytka"]).iloc[0].variant


def _mediana(x):
    return float(x.median()) if len(x) else float("nan")


def svodka(df):
    """По исполнениям: лучший невырожденный, лучший по букве правил (с вырожденными), число вырожденных, медианы по 12 вариантам и по невырожденным."""
    out = []
    for ispoln, g in df.groupby("ispolnenie", sort=False):
        n = g[g.vyrozhdennyj == "нет"].sort_values(["mera_pct", "popytka"])
        a = g.sort_values(["mera_pct", "popytka"]).iloc[0]
        b = n.iloc[0] if len(n) else None
        out.append({"ispolnenie": ispoln, "luchshij_nevyrozhdennyj": b.variant if b is not None else "нет", "mera_pct": b.mera_pct if b is not None else float("nan"),
                    "planka": b.planka if b is not None else "нет", "luchshij_s_vyrozhdennymi": a.variant, "mera_s_vyrozhdennymi_pct": a.mera_pct,
                    "vyrozhdennyh": int((g.vyrozhdennyj == "да").sum()), "mediana_mery_12_pct": _mediana(g.mera_pct), "mediana_sharpe_S1_12": _mediana(g.S1_sharpe_izbytochnyj),
                    "mediana_sharpe_S2_12": _mediana(g.S2_sharpe_izbytochnyj), "mediana_mery_nevyrozhd_pct": _mediana(n.mera_pct),
                    "mediana_sharpe_S1_nevyrozhd": _mediana(n.S1_sharpe_izbytochnyj), "mediana_sharpe_S2_nevyrozhd": _mediana(n.S2_sharpe_izbytochnyj)})
    return pd.DataFrame(out)


def tablica_parametrov(v, res):
    """Лучший: набор до 50 комбинаций — как в круге 1 (строка на комбинацию); «все прибыльные» (больше 50) — строка на клетку: число комбинаций и сводка по сигналу."""
    if v.poisk != "pribyl":
        return krug_tablicy.tablica_parametrov(v, res)
    rows = []
    for e in range(3):
        for (sid, t, g), x in sorted(res[(v.nomer, e)]["vybory"].items()):
            sg, rg, eg = dvizhok.seti(sid)
            ks, na_signal = np.asarray(x["ks"], int), len(rg) * len(eg)
            chisla = np.bincount(ks // na_signal, minlength=len(sg)) if len(ks) else np.zeros(len(sg), int)
            i = int(np.argmax(chisla))
            rows.append({"variant": v.nomer, "ispolnenie": isp.ISPOLNENIYA[e], "strategiya": sid, "bumaga": t, "god": g, "n_kombinacij": len(ks),
                         "dolya_setki_pct": len(ks) / (len(sg) * na_signal) * 100, "n_signalov": int((chisla > 0).sum()),
                         "signal_modalnyj": json.dumps(sg[i], ensure_ascii=False) if len(ks) else "", "dolya_modalnogo_signala": chisla[i] / len(ks) if len(ks) else float("nan"),
                         "max_sharpe_okna": float(np.max(x["ocenki"])) if len(ks) else float("nan"), "summa_vesov": float(np.maximum(x["ocenki"], 0).sum())})
    return pd.DataFrame(rows)


def _s_vyrozhdennymi(df):
    if "vyrozhdennyj" in df:
        return df
    return df.assign(vyrozhdennyj=["да" if km.vyrozhdennyj(r.S1_ekspoziciya_pct, r.S2_ekspoziciya_pct) else "нет" for r in df.itertuples()])


def luchshie_po_krugam(dfs):
    """Лучший невырожденный каждого круга (dfs = {1: df1, 2: df2, 3: df3}) по каждому исполнению; W13 (контроль) не входит."""
    rows = []
    for krug, df in dfs.items():
        d = _s_vyrozhdennymi(df)
        d = d[d.variant != kt.KONTROL]
        for ispoln, g in d.groupby("ispolnenie", sort=False):
            n = g[g.vyrozhdennyj == "нет"].sort_values(["mera_pct", "popytka"])
            r = n.iloc[0] if len(n) else None
            rows.append({"krug": krug, "ispolnenie": ispoln, "variant": r.variant if r is not None else "нет", "imya": r.imya if r is not None else "",
                         "popytka": int(r.popytka) if r is not None else -1, "mera_pct": r.mera_pct if r is not None else float("nan"), "planka": r.planka if r is not None else "нет",
                         "S1_sharpe": r.S1_sharpe_izbytochnyj if r is not None else float("nan"), "S2_sharpe": r.S2_sharpe_izbytochnyj if r is not None else float("nan"),
                         "S1_ekspoziciya_pct": r.S1_ekspoziciya_pct if r is not None else float("nan"), "S2_ekspoziciya_pct": r.S2_ekspoziciya_pct if r is not None else float("nan"),
                         "nevyrozhdennyh": len(n), "variantov": len(g)})
    return pd.DataFrame(rows)


def protiv_sluchajnogo(dfs, povtory):
    """Для каждого варианта кругов 1–3 при каждом исполнении — перцентили Шарпа S1, Шарпа S2 и меры в распределении 200 повторов W13 (то же исполнение)."""
    rows = []
    for krug, df in dfs.items():
        for r in df.itertuples():
            p = povtory[povtory.ispolnenie == r.ispolnenie]
            rows.append({"krug": krug, "variant": r.variant, "ispolnenie": r.ispolnenie, "S1_sharpe": r.S1_sharpe_izbytochnyj, "S2_sharpe": r.S2_sharpe_izbytochnyj,
                         "mera_pct": r.mera_pct, "perc_S1_sharpe": kt.perc(p.S1_sharpe_izbytochnyj, r.S1_sharpe_izbytochnyj),
                         "perc_S2_sharpe": kt.perc(p.S2_sharpe_izbytochnyj, r.S2_sharpe_izbytochnyj), "perc_mera": kt.perc(p.mera_pct, r.mera_pct), "povtorov": len(p)})
    return pd.DataFrame(rows)
