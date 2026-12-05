"""K10: таблицы круга 5 (KRUG_5*.csv) из результатов `krug5_schet.schitat`: сборка строк, сводка, DSR, ссылки на прежние круги. Определения — KRUG_5_opredeleniya.md."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import dvizhok, krug2_tablicy as kt, krug3_sborka, krug3_vybor, krug_dsr, krug_mera, krug_schet, krug_tablicy, tri_ispolneniya as isp
from .krug5_karta import N_POPYTOK, POPYTOK_IZVESTNYH, POPYTOK_PROSHLYH
from .krug_varianty import KARTA_1

SHARPE = "{}_sharpe_izbytochnyj"
BAZA_PKL = "vybor_etap_rash_sharpe_ic0_f1_e0.pkl"          # база К-013 (V01), основное исполнение: кэш круга 1


def tablica_kruga(varianty, res, chestnost, vse):
    """27 строк: попытки 160–186, столбцы как в `KRUG_3.csv` (+ «вырожденный»)."""
    return kt.pometit_vyrozhdennye(krug_tablicy.tablica_kruga(varianty, res, chestnost, vse, smeshenie=POPYTOK_PROSHLYH))


def svodka(df):
    """По исполнениям: лучший невырожденный, лучший по букве правил, число вырожденных, медианы по всем 9 и по невырожденным."""
    out = []
    for ispoln, g in df.groupby("ispolnenie", sort=False):
        n = g[g.vyrozhdennyj == "нет"].sort_values(["mera_pct", "popytka"])
        a = g.sort_values(["mera_pct", "popytka"]).iloc[0]
        b = n.iloc[0] if len(n) else None
        med = lambda x: float(x.median()) if len(x) else float("nan")
        out.append({"ispolnenie": ispoln, "luchshij_nevyrozhdennyj": b.variant if b is not None else "нет", "mera_pct": b.mera_pct if b is not None else float("nan"),
                    "planka": b.planka if b is not None else "нет", "luchshij_s_vyrozhdennymi": a.variant, "mera_s_vyrozhdennymi_pct": a.mera_pct,
                    "vyrozhdennyh": int((g.vyrozhdennyj == "да").sum()), "mediana_mery_9_pct": med(g.mera_pct), "mediana_sharpe_S1_9": med(g.S1_sharpe_izbytochnyj),
                    "mediana_sharpe_S2_9": med(g.S2_sharpe_izbytochnyj), "mediana_mery_nevyrozhd_pct": med(n.mera_pct),
                    "mediana_sharpe_S1_nevyrozhd": med(n.S1_sharpe_izbytochnyj), "mediana_sharpe_S2_nevyrozhd": med(n.S2_sharpe_izbytochnyj)})
    return pd.DataFrame(out)


def tablica_nichej(varianty, res):
    """Диагностика ничьих (определения не меняет): по варианту и исполнению — доля клеток, где все 50 оценок набора равны (набор отрезан по индексу), и среднее число различных оценок в наборе."""
    rows = []
    for v in varianty:
        for e in range(3):
            oc = [np.round(np.asarray(x["ocenki"], float), 9) for x in res[(v.nomer, e)]["vybory"].values()]
            rows.append({"variant": v.nomer, "ispolnenie": isp.ISPOLNENIYA[e], "kletok": len(oc), "dolya_kletok_vse_50_ocenok_ravny": float(np.mean([np.all(o == o[0]) for o in oc])),
                         "srednee_chislo_razlichnyh_ocenok": float(np.mean([len(set(o.tolist())) for o in oc]))})
    return pd.DataFrame(rows)


def popytki_sharpe(docs, df):
    """Годовые Шарпы известных кругу 5 попыток: 54 + 39 + 36 прежних (у W13 — медианы) и 27 своих; по стратегиям."""
    dfs = [pd.read_csv(Path(docs) / f"KRUG_{i}.csv") for i in (1, 2, 3)] + [df]
    out = {sid: [x for d in dfs for x in d[SHARPE.format(sid)]] for sid in ("S1", "S2")}
    assert len(out["S1"]) == POPYTOK_IZVESTNYH + len(df) == len(out["S2"]), len(out["S1"])
    return out


def portfeli_dsr(kub, per, res, best, kesh_bazy, log=print):
    """Ряды портфеля (закрытие d): лучший круга 5, X07 (лучший прошлых кругов), V01 (база; если есть кэш выбора круга 1)."""
    poz = {best.nomer: res[(best.nomer, 0)]["poz"]}
    x07 = {(sid, t, g): krug3_vybor.polnaya_top(kub, sid, t, g, ("rash",), 0, 0) for sid in dvizhok.STRATEGII for t in kub.bumagi() for g in krug_schet.GODY}
    poz["X07"] = {sid: {t: np.concatenate([krug3_sborka.pozicija_goda(kub, sid, t, g, x07[(sid, t, g)], "usr") for g in krug_schet.GODY]) for t in kub.bumagi()} for sid in dvizhok.STRATEGII}
    f = Path(kesh_bazy) / BAZA_PKL
    if f.exists():
        poz["V01"] = krug_schet.pozicii_varianta(kub, KARTA_1[0], pickle.loads(f.read_bytes()))
    else:
        log(f"кэша базы нет ({f}) — строка V01 в DSR не пишется")
    return {(nomer, sid): krug_mera.ryad_portfelya(per, [p[sid][t] for t in per.bumagi], 0) for nomer, p in poz.items() for sid in p}


def tablica_dsr(porty, popytok):
    """`krug_dsr.tablica` с N = 186 (карточка) и дисперсией по известным 156 попыткам; столбец `popytok_v_dispersii`."""
    df = krug_dsr.tablica(porty, popytok, N_POPYTOK)
    df["popytok_v_dispersii"] = len(popytok["S1"])
    return df
