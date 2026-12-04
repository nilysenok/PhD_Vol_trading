"""K6, R3 (разложение), R4, R5: расчёты, опирающиеся на отбор по кубу (`otbor.klejka`).

Варианты: 'pech' = «как напечатано» (kak_napechatano), 'chest' = «до года Y» (честный К-013). Оценка — 0,05 %, период 2022–2025;
отбор — 0,40 % при том же исполнении e (PRAVILA). Результаты отбора кэшируются в <куб>/klejka_<вариант>_e<e>.pkl.
"""
import json
import multiprocessing as mp
import pickle

import numpy as np
import pandas as pd

from .. import metriki
from . import dvizhok, tri_ispolneniya as isp, otbor_kuba as otbor, portfel_e
from .kub_chtenie import Kub

IMYA = {"pech": "kak_napechatano", "chest": "do_goda_Y"}
_KUB = None


def _bumaga(z):
    t, variant, e = z
    return otbor.klejka(_KUB, variant, e, 0, bumagi=[t])


def klejka_vse(papka, variant, e, processy=6):
    global _KUB
    _KUB = Kub(papka)
    f = _KUB.papka / f"klejka_{variant}_e{e}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = {}
    with mp.get_context("fork").Pool(min(processy, 8)) as pool:
        for d in pool.imap_unordered(_bumaga, [(t, variant, e) for t in _KUB.bumagi()]):
            out.update(d)
    f.write_bytes(pickle.dumps(out))
    return out


def sravnit_s_a2(kl, par_csv, variant):
    """Клетки, где отбор по кубу (e=0, 0,40 %) = записанному в A2_PARAMETRY: порядок топ-10, множество, флаг резерва."""
    par = pd.read_csv(par_csv)
    par = par[par.variant == IMYA[variant]]
    r = {"kletok": 0, "poryadok_top10": 0, "mnozhestvo_top10": 0, "rezerv": 0}
    for (sid, t, g), x in kl.items():
        z = par[(par.strategiya == sid) & (par.bumaga == t) & (par.god == g)].sort_values("rang")
        ks = [dvizhok.indeks(sid, json.loads(a), json.loads(b), json.loads(c))
              for a, b, c in zip(z.signal_json, z.risk_json, z.ispolnenie_json)]
        mine = [k for k, _ in x["top10"]]
        r["kletok"] += 1
        r["poryadok_top10"] += mine == ks
        r["mnozhestvo_top10"] += set(mine) == set(ks)
        r["rezerv"] += bool(z.rezerv_sorabotal.iloc[0]) == x["rezerv"]
    return r


def pozicii_klejki(kub, per, kl):
    return {sid: portfel_e.poz_perioda_iz_klejki(kub, per, kl, sid) for sid in dvizhok.STRATEGII}


def r5(kub, per, kls):
    """kls: {(variant, e): klejka}. Таблица: вариант × исполнение × (стратегия, показатель)."""
    rows = []
    for (variant, e), kl in sorted(kls.items()):
        zn = portfel_e.pokazateli_klejki(per, pozicii_klejki(kub, per, kl), e)
        for (s, k), v in zn.items():
            rows.append({"variant": IMYA[variant], "ispolnenie": isp.ISPOLNENIYA[e], "strategiya": s, "pokazatel": k,
                         "znachenie": (-v if k == "prosadka_pct" else v)})
    return pd.DataFrame(rows)


def _smeshenie(kub, per, t, g):
    a, b = kub.granicy_goda(t, g)
    return a - per.a[t], b - per.a[t]


def r4(kub, per, kls):
    """Клетки (бумага × год) с резервом и без, e=0: kls = {variant: klejka}."""
    rows = []
    for variant, kl in kls.items():
        poz = pozicii_klejki(kub, per, kl)
        for sid in dvizhok.STRATEGII:
            kletki = {(t, g): kl[(sid, t, g)]["rezerv"] for t in per.bumagi for g in (2022, 2023, 2024, 2025)}
            p_vse = [np.asarray(poz[sid][t], float) for t in per.bumagi]
            net, q = portfel_e.net_i_q(per, p_vse, 0)
            for gruppa, uslovie in (("rezerv", lambda r: r), ("bez_rezerva", lambda r: not r), ("vse", lambda r: True)):
                vyb = [(t, g) for (t, g), r in kletki.items() if uslovie(r)]
                p = [np.zeros_like(x) for x in p_vse]
                met = []
                for t, g in vyb:
                    i = per.bumagi.index(t)
                    a, b = _smeshenie(kub, per, t, g)
                    p[i][a:b] = p_vse[i][a:b]
                    met.append(metriki.metriki_bumagi(q[i, per.idx[i][a:b]], net[i, per.idx[i][a:b]]))
                v, trad = portfel_e.pokazateli_kombinacii(per, p, 0)
                rows.append({"variant": IMYA[variant], "strategiya": sid, "gruppa": gruppa, "n_kletok": len(vyb),
                             "sharpe_portfelya_tolko_eti_kletki": v[0],
                             "vklad_v_portfel_dohodnost_pct_god": float(np.mean(trad)) * metriki.BPY * 100,
                             "dohodnost_kletki_pct_god_srednyaya": float(np.mean([m["dohodnost_pct"] for m in met])) if met else np.nan,
                             "ekspoziciya_kletki_pct": float(np.mean([m["ekspoziciya_pct"] for m in met])) if met else np.nan,
                             "sdelok_v_god_kletki": float(np.mean([m["sdelok_v_god"] for m in met])) if met else np.nan,
                             "prosadka_kletki_pct": -float(np.mean([m["prosadka_pct"] for m in met])) if met else np.nan,
                             "pribylnyh_kletki_pct": float(np.mean([m["pribylnyh_pct"] for m in met])) if met else np.nan,
                             "sharpe_torg_kletki_srednij": float(np.mean([m["sharpe_torg"] for m in met])) if met else np.nan})
    return pd.DataFrame(rows)


def orakul(kub, per, sid):
    """Лучшая комбинация на бумагу-год задним числом: максимум Шарпа года при комиссии 0,05 %, исполнение «закрытие d»."""
    out = {}
    for t in per.bumagi:
        part = []
        for g in (2022, 2023, 2024, 2025):
            k = int(np.argmax(kub.sharpe_goda(sid, t, g, 0, 1)))
            a, b = kub.granicy_goda(t, g)
            part.append(np.asarray(kub.poz(sid, t)[k, a:b]))
        out[t] = np.concatenate(part)
    return out


def razlozhenie(kub, per, res3, kls):
    """Напечатанный Шарп по частям (S1, S2; исполнение «закрытие d»): среднее по сетке / честный К-013 / как напечатано / оракул."""
    rows = []
    for sid in dvizhok.STRATEGII:
        sh = lambda poz: portfel_e.pokazateli_kombinacii(per, [poz[t] for t in per.bumagi], 0)[0][0]
        znach = {"srednij_po_setke": float(res3[(sid, 0)][:, 0].mean()), "mediana_po_setke": float(np.median(res3[(sid, 0)][:, 0])),
                 "chestnyj_K013": sh(portfel_e.poz_perioda_iz_klejki(kub, per, kls["chest"], sid)),
                 "kak_napechatano": sh(portfel_e.poz_perioda_iz_klejki(kub, per, kls["pech"], sid)),
                 "orakul": sh(orakul(kub, per, sid))}
        for k, v in znach.items():
            rows.append({"strategiya": sid, "chast": k, "sharpe": v, "dolya_ot_napechatannogo_pct": v / znach["kak_napechatano"] * 100})
        rows.append({"strategiya": sid, "chast": "pribavka_ot_otbora_po_godu_Y(napech - srednij po setke)",
                     "sharpe": znach["kak_napechatano"] - znach["srednij_po_setke"],
                     "dolya_ot_napechatannogo_pct": (1 - znach["srednij_po_setke"] / znach["kak_napechatano"]) * 100})
    return pd.DataFrame(rows)
