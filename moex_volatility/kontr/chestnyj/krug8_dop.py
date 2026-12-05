"""K11: дополнительные таблицы круга 8: ничьи (`KRUG_8_nichi.csv`), якорь Z03 (`KRUG_8_yakor.csv`), DSR (`KRUG_8_luchshij_dsr.csv`), повторы U07. Определения — KRUG_8_opredeleniya.md, п. 4, 5, 7."""
from pathlib import Path

import numpy as np
import pandas as pd

from . import dvizhok, krug2_sluchajnyj, krug5_tablicy as kt5, krug8_karta as k8, krug_dsr, krug_mera, krug_tablicy, tri_ispolneniya as isp
from .krug2_tablicy import pometit_vyrozhdennye

SHARPE = "{}_sharpe_izbytochnyj"
EPS_YAKOR = 1e-9
KESH_BAZY = Path(__file__).resolve().parents[1] / "out/krug1"       # кэш выбора круга 1 (база V01), как в круге 5


def tablica_nichej(varianty, res):
    """Диагностика ничьих (определения не меняет): по варианту и исполнению — доля клеток, где во всех группах оценок набора все оценки равны; хотя бы в одной группе; среднее число различных оценок."""
    rows = []
    for v in varianty:
        for e in range(3):
            vse, hot, razl = [], [], []
            for x in res[(v.nomer, e)]["vybory"].values():
                gr = [np.round(np.asarray(g, float), 9) for g in x["gruppy"]]
                rv = [bool(np.all(g == g[0])) for g in gr]
                vse.append(all(rv))
                hot.append(any(rv))
                razl.append(float(np.mean([len(set(g.tolist())) for g in gr])))
            rows.append({"variant": v.nomer, "ispolnenie": isp.ISPOLNENIYA[e], "kletok": len(vse), "dolya_kletok_vse_ocenki_ravny": float(np.mean(vse)),
                         "dolya_kletok_hotya_by_v_odnoj_gruppe": float(np.mean(hot)), "srednee_chislo_razlichnyh_ocenok": float(np.mean(razl)), "grupp_ocenok": len(gr)})
    return pd.DataFrame(rows)


def tablica_yakorya(res_yakor, docs, nichi_yakorya):
    """Строки Z03 из `KRUG_5.csv` и `KRUG_5_nichi.csv` против якоря (тот же код круга 8): максимальное расхождение по числовым столбцам, планка, вырожденность, ничьи; 3 строки."""
    z = pd.read_csv(Path(docs) / "KRUG_5.csv").query("variant == 'Z03'").reset_index(drop=True)
    n5 = pd.read_csv(Path(docs) / "KRUG_5_nichi.csv").query("variant == 'Z03'").reset_index(drop=True)
    mine = pometit_vyrozhdennye(krug_tablicy.tablica_kruga([k8.YAKOR], res_yakor, {k8.YAKOR.nomer: "да"}, [k8.YAKOR], smeshenie=0)).reset_index(drop=True)
    chisl = [c for c in z.columns if z[c].dtype.kind == "f" and not c.startswith("kletok")]
    rows = []
    for i, r in z.iterrows():
        d = {c: abs(float(mine.loc[i, c]) - float(r[c])) for c in chisl}
        c_max = max(d, key=d.get)
        nm, n0 = nichi_yakorya.iloc[i], n5.iloc[i]
        dn = max(abs(nm.dolya_kletok_vse_ocenki_ravny - n0.dolya_kletok_vse_50_ocenok_ravny), abs(nm.srednee_chislo_razlichnyh_ocenok - n0.srednee_chislo_razlichnyh_ocenok))
        ok = d[c_max] < EPS_YAKOR and mine.loc[i, "planka"] == r["planka"] and mine.loc[i, "vyrozhdennyj"] == r["vyrozhdennyj"] and dn < 1e-12 and mine.loc[i, "ispolnenie"] == r["ispolnenie"]
        rows.append({"ispolnenie": r["ispolnenie"], "stolbcov_sravneno": len(chisl), "maks_raznica": d[c_max], "stolbec_maks": c_max, "mera_krug8": mine.loc[i, "mera_pct"], "mera_krug5": r["mera_pct"],
                     "planka_krug8": mine.loc[i, "planka"], "planka_krug5": r["planka"], "nichi_krug8": nm.dolya_kletok_vse_ocenki_ravny, "nichi_krug5": n0.dolya_kletok_vse_50_ocenok_ravny,
                     "raznica_nichej": dn, "ok": bool(ok)})
    return pd.DataFrame(rows)


def popytki_sharpe(docs, df):
    """Годовые Шарпы попыток для дисперсии порога DSR: все доступные таблицы KRUG_1 … KRUG_6 (207; у W13 — медианы) и свои 24 (у U07 — медианы); по стратегиям."""
    dfs = [pd.read_csv(Path(docs) / f"KRUG_{i}.csv") for i in range(1, 7)] + [df]
    out = {sid: [x for d in dfs for x in d[SHARPE.format(sid)]] for sid in ("S1", "S2")}
    assert len(out["S1"]) == k8.POPYTOK_PROSHLYH_V_DISPERSII + len(df) == len(out["S2"]), len(out["S1"])
    return out


def portfeli_dsr(kub, per, res, best, kesh_bazy=KESH_BAZY, log=print):
    """Ряды портфеля (закрытие d): лучший круга 8, Z03 (якорь), X07, V01 (если есть кэш выбора круга 1)."""
    porty = kt5.portfeli_dsr(kub, per, res, best, kesh_bazy, log)
    z = res[(k8.YAKOR.nomer, 0)]["poz"]
    luchshij = {k: p for k, p in porty.items() if k[0] == best.nomer}
    z03 = {("Z03", sid): krug_mera.ryad_portfelya(per, [z[sid][t] for t in per.bumagi], 0) for sid in dvizhok.STRATEGII}
    return {**luchshij, **z03, **{k: p for k, p in porty.items() if k not in luchshij}}


def tablica_dsr(porty, popytok):
    """`krug_dsr.tablica` с N = 258 (карточка) и дисперсией по известным попыткам; столбец `popytok_v_dispersii`."""
    df = krug_dsr.tablica(porty, popytok, k8.N_POPYTOK)
    df["popytok_v_dispersii"] = len(popytok["S1"])
    return df


def tablica_povtorov_u07(res):
    """150 строк: повтор × исполнение — 12 показателей, корреляция, мера (U07)."""
    return krug2_sluchajnyj.tablica_povtorov([res[(k8.KONTROL, e)]["povtory"] for e in range(3)])
