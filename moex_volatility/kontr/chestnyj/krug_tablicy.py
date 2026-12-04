"""K7: таблицы круга из результатов `krug_schet.schitat`: KRUG_N.csv, _rezerv, _luchshij_tikery, _parametry, читаемая таблица и сводка.

Определения — `docs/plany/kontr/chestnyj/KRUG_1_opredeleniya.md` (записаны до счёта).
"""
import json

import numpy as np
import pandas as pd

from .. import metriki
from . import dvizhok, krug_mera as km, tri_ispolneniya as isp


def klyuchi_pokazatelej():
    return [(s, k) for s in ("S1", "S2") for k in km.KL]


def tablica_kruga(varianty, res, chestnost, vse=None, smeshenie=0):
    """Строка на (вариант × исполнение): 12 показателей, корреляция, 12 отклонений в %, мера, планка, признак честности, клетки с резервом.
    Номер попытки — порядок в полной карточке `vse` (V01 — 1–3, V02 — 4–6, …), плюс смещение (круг 2: 54 попытки круга 1)."""
    rows = []
    poryadok = {v.nomer: i for i, v in enumerate(vse or varianty)}
    for v in varianty:
        for e in range(3):
            nomer = smeshenie + 3 * poryadok[v.nomer] + e + 1
            zn = res[(v.nomer, e)]["zn"]
            otkl = km.otkloneniya(zn)
            m = km.mera(otkl)
            r = {"popytka": nomer, "variant": v.nomer, "imya": v.imya, "ispolnenie": isp.ISPOLNENIYA[e]}
            r.update({f"{s}_{k}": zn[(s, k)] for s, k in klyuchi_pokazatelej()})
            r["korr_S1_S2"] = zn[("S1/S2", "korrelyaciya")]
            r.update({f"otkl_{s}_{k}_pct": otkl[(s, k)] for s, k in klyuchi_pokazatelej()})
            r.update({"mera_pct": m, "planka": km.planka(m), "chestnost": chestnost[v.nomer]})
            vyb = res[(v.nomer, e)]["vybory"]
            for s in (None, "S1", "S2"):
                nm = "kletok_s_rezervom" + (f"_{s}" if s else "")
                r[nm] = sum(bool(x["rezerv"]) for (sid, _, _), x in vyb.items() if s in (None, sid)) if v.imeet_rezerv else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def _smeshenie(kub, per, t, g):
    a, b = kub.granicy_goda(t, g)
    return a - per.a[t], b - per.a[t]


def tablica_rezerva(varianty, res, per, kub):
    """Варианты с фильтром: группы клеток «резерв сработал / нет / все» по стратегиям и исполнениям; Шарп портфеля только из клеток группы (остальные — 0)."""
    rows = []
    for v in (x for x in varianty if x.imeet_rezerv):
        for e in range(3):
            r = res[(v.nomer, e)]
            for sid in dvizhok.STRATEGII:
                for gruppa, usl in (("rezerv", lambda f: f), ("bez_rezerva", lambda f: not f), ("vse", lambda f: True)):
                    vyb = [(t, g) for t in per.bumagi for g in (2022, 2023, 2024, 2025) if usl(bool(r["vybory"][(sid, t, g)]["rezerv"]))]
                    p = {t: np.zeros_like(r["poz"][sid][t]) for t in per.bumagi}
                    for t, g in vyb:
                        a, b = _smeshenie(kub, per, t, g)
                        p[t][a:b] = r["poz"][sid][t][a:b]
                    sh = tr = np.nan
                    if vyb:
                        pok, trad = km.pokazateli_strategii(per, [p[t] for t in per.bumagi], e)
                        sh, tr = pok[0], float(np.mean(trad)) * metriki.BPY * 100
                    rows.append({"variant": v.nomer, "ispolnenie": isp.ISPOLNENIYA[e], "strategiya": sid, "gruppa": gruppa, "n_kletok": len(vyb),
                                 "sharpe_portfelya_tolko_eti_kletki": sh, "vklad_v_dohodnost_pct_god": tr})
    return pd.DataFrame(rows)


def tablica_tikerov(v, res, per):
    """Лучший вариант: 17 бумаг × S1, S2 × три исполнения — торговый Шарп бумаги, доходность % годовых, входов за период."""
    rows = []
    for e in range(3):
        for sid in dvizhok.STRATEGII:
            for t, m in zip(per.bumagi, km.po_bumagam(per, res[(v.nomer, e)]["poz"][sid], e)):
                rows.append({"variant": v.nomer, "ispolnenie": isp.ISPOLNENIYA[e], "strategiya": sid, "bumaga": t,
                             "sharpe_bumagi": m["sharpe_torg"], "dohodnost_pct_godovyh": m["dohodnost_pct"], "sdelok_vsego": m["vhodov_vsego"]})
    return pd.DataFrame(rows)


def tablica_parametrov(v, res):
    """Лучший вариант: выбранные комбинации (по рангу, сколько идёт в сборку) по стратегии, бумаге, году и исполнению."""
    rows = []
    for e in range(3):
        vyb = res[(v.nomer, e)]["vybory"]
        for sid in dvizhok.STRATEGII:
            sg, rg, eg = dvizhok.seti(sid)
            if vyb is None:
                rows.append({"variant": v.nomer, "ispolnenie": isp.ISPOLNENIYA[e], "strategiya": sid, "opisanie": "вся сетка, без отбора"})
                continue
            for (s2, t, g), x in sorted(vyb.items()):
                if s2 != sid:
                    continue
                for rang, (k, ocenka) in enumerate(x["top10"][:v.top], 1):
                    i, j, ie = dvizhok.razlozhit(sid, k)
                    rows.append({"variant": v.nomer, "ispolnenie": isp.ISPOLNENIYA[e], "strategiya": sid, "bumaga": t, "god": g, "rang": rang,
                                 "k": k, "signal": json.dumps(sg[i], ensure_ascii=False), "risk": json.dumps(rg[j], ensure_ascii=False),
                                 "sloj": json.dumps(eg[ie], ensure_ascii=False), "ocenka_kriteriya": ocenka, "rezerv": x["rezerv"]})
    return pd.DataFrame(rows)


def chitaemaya(df):
    """Таблица вариантов для KRUGI.md: Шарп S1 / S2 и мера (планка) при трёх исполнениях; по возрастанию меры при закрытии d."""
    e0 = df[df.ispolnenie == "zakrytie_d"].sort_values(["mera_pct", "popytka"])
    cols = ["| № | вариант | Шарп S1 / S2, закрытие d | мера, % (планка) | Шарп S1 / S2, открытие d+1 | мера, % | Шарп S1 / S2, закрытие d+1 | мера, % |", "|---|---|---|---|---|---|---|---|"]
    f = lambda r: f"{r.S1_sharpe_izbytochnyj:.2f} / {r.S2_sharpe_izbytochnyj:.2f}"
    for r in e0.itertuples():
        a = df[(df.variant == r.variant) & (df.ispolnenie == "otkrytie_d1")].iloc[0]
        b = df[(df.variant == r.variant) & (df.ispolnenie == "zakrytie_d1")].iloc[0]
        cols.append(f"| {r.variant} | {r.imya} | {f(r)} | {r.mera_pct:.1f} ({r.planka}) | {f(a)} | {a.mera_pct:.1f} | {f(b)} | {b.mera_pct:.1f} |")
    return "\n".join(cols)


def svodka(df):
    """Лучшая мера и медианы по вариантам для каждого исполнения."""
    out = []
    for ispoln, g in df.groupby("ispolnenie", sort=False):
        b = g.sort_values(["mera_pct", "popytka"]).iloc[0]
        out.append({"ispolnenie": ispoln, "luchshij_variant": b.variant, "luchshaya_mera_pct": b.mera_pct, "planka": b.planka,
                    "mediana_mery_pct": float(g.mera_pct.median()), "mediana_sharpe_S1": float(g.S1_sharpe_izbytochnyj.median()),
                    "mediana_sharpe_S2": float(g.S2_sharpe_izbytochnyj.median()), "variantov": len(g)})
    return pd.DataFrame(out)
