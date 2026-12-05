"""K11: таблицы круга 7 (KRUG_7*.csv) из результатов `krug7_schet.schitat`: строки (попытки 208–234), ничьи, DSR с N = 234, ссылки на прежние круги. Определения — KRUG_7_opredeleniya.md.

Основа — таблицы кругов 1–6 (`krug_tablicy`, `krug2_tablicy`, `krug3_tablicy`, `krug4_tablicy`, `krug5_tablicy`; не менялись); здесь — номера попыток, диагностика ничьих, дисперсия Шарпов по всем доступным кругам.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import krug2_tablicy as kt, krug4_tablicy as kt4, krug5_tablicy as kt5, krug7_karta as k7, krug_dsr, krug_mera, krug_schet, krug_tablicy, tri_ispolneniya as isp
from .krug_varianty import KARTA_1

SHARPE = "{}_sharpe_izbytochnyj"
KRUGI_PROSHLYE = (1, 2, 3, 4, 5, 6)


def tablica_kruga(varianty, res, chestnost, vse):
    """27 строк: попытки 208–234, столбцы как в `KRUG_3.csv` (+ «вырожденный»)."""
    return kt.pometit_vyrozhdennye(krug_tablicy.tablica_kruga(varianty, res, chestnost, vse, smeshenie=k7.POPYTOK_PROSHLYH))


def prezhnie_tablicy(docs):
    """{номер круга: таблица} для доступных KRUG_1.csv … KRUG_6.csv."""
    return {i: pd.read_csv(Path(docs) / f"KRUG_{i}.csv") for i in KRUGI_PROSHLYE if (Path(docs) / f"KRUG_{i}.csv").exists()}


def luchshaya_proshlyh(docs):
    """(вариант, круг, мера %) — лучший невырожденный прошлых кругов при закрытии d из файлов (ожидается Z03, круг 5)."""
    return kt4.luchshaya_proshlyh(prezhnie_tablicy(docs))


def tablica_nichej(varianty, res):
    """Диагностика ничьих (определения не меняет): по варианту и исполнению — число клеток, доля клеток, где ВСЕ оценки набора равны (набор отрезан по индексу среди равных), и среднее число различных оценок."""
    rows = []
    for v in varianty:
        for e in range(3):
            oc = [np.round(np.asarray(x["ocenki"], float), 9) for x in res[(v.nomer, e)]["vybory"].values()]
            rows.append({"variant": v.nomer, "ispolnenie": isp.ISPOLNENIYA[e], "razmer_nabora": v.n, "kletok": len(oc),
                         "dolya_kletok_vse_ocenki_ravny": float(np.mean([np.all(o == o[0]) for o in oc])),
                         "srednee_chislo_razlichnyh_ocenok": float(np.mean([len(set(o.tolist())) for o in oc]))})
    return pd.DataFrame(rows)


def popytki_sharpe(docs, df):
    """Годовые Шарпы попыток по стратегиям: все доступные KRUG_1…KRUG_6 (у W13 — медианы повторов) и свои 27; число — по длине списков."""
    dfs = list(prezhnie_tablicy(docs).values()) + [df]
    out = {sid: [x for d in dfs for x in d[SHARPE.format(sid)]] for sid in ("S1", "S2")}
    assert len(out["S1"]) == len(out["S2"]), (len(out["S1"]), len(out["S2"]))
    return out


def portfeli_dsr(kub, per, res, best, res_yakor, kesh_bazy, log=print):
    """Ряды портфеля (закрытие d): лучший круга 7, Z03 (лучший прошлых кругов, через якорь), V01 (база, если есть кэш выбора круга 1)."""
    poz = {best.nomer: res[(best.nomer, 0)]["poz"], "Z03": res_yakor[(k7.YAKOR.nomer, 0)]["poz"]}
    f = Path(kesh_bazy) / kt5.BAZA_PKL
    if f.exists():
        poz["V01"] = krug_schet.pozicii_varianta(kub, KARTA_1[0], pickle.loads(f.read_bytes()))
    else:
        log(f"кэша базы нет ({f}) — строка V01 в DSR не пишется")
    return {(nomer, sid): krug_mera.ryad_portfelya(per, [p[sid][t] for t in per.bumagi], 0) for nomer, p in poz.items() for sid in p}


def tablica_dsr(porty, popytok):
    """`krug_dsr.tablica` с N = 234 (карточка) и дисперсией по всем доступным попыткам; столбец `popytok_v_dispersii`."""
    df = krug_dsr.tablica(porty, popytok, k7.N_POPYTOK)
    df["popytok_v_dispersii"] = len(popytok["S1"])
    return df
