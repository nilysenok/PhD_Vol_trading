"""K4: таблицы A2_ITOG / A2_TIKERY / A2_GODY из позиций двух вариантов. Определения — как в metriki.py (K1)."""
import numpy as np
import pandas as pd

from . import dannye, metriki, sverka

POKAZ = [("sharpe_izbytochnyj", "Шарп избыточный"), ("dohodnost_pct", "доходность, %"),
         ("ekspoziciya_pct", "экспозиция, %"), ("sdelok_v_god", "сделок в год"),
         ("prosadka_pct", "просадка, %"), ("pribylnyh_pct", "доля прибыльных (дней в позиции), %")]
VARIANTY = ("kak_napechatano", "do_goda_Y")


def _po_bumagam(kod, s):
    return {t: sverka._met(kod[(kod.strategy == s) & (kod.ticker == t)]) for t in sorted(kod.ticker.unique())}


def znacheniya(kod, rf, kr):
    """{(стратегия, ключ): значение} для шести показателей и корреляции; + торговые ряды портфелей."""
    out, trad = {}, {}
    for s in sverka.STRAT:
        port = sverka.portfel_strategii(kod, s, rf, kr)
        trad[s] = port["trading_ret"].values
        out[(s, "sharpe_izbytochnyj")] = metriki.pokazateli_portfelya(port)["sharpe_izbytochnyj"]
        per = _po_bumagam(kod, s)
        for key in ("dohodnost_pct", "ekspoziciya_pct", "sdelok_v_god", "prosadka_pct", "pribylnyh_pct"):
            out[(s, key)] = (-1 if key == "prosadka_pct" else 1) * float(np.mean([m[key] for m in per.values()]))
    out[("S1/S2", "korrelyaciya")] = metriki.korrelyaciya(trad["S1"], trad["S2"])
    return out


def tablica_itog(zn_pech, zn_do):
    rows = []
    items = [(s, k, name) for s in sverka.STRAT for k, name in POKAZ] + [("S1/S2", "korrelyaciya", "корреляция S1–S2")]
    for s, k, name in items:
        nap = 0.67 if k == "korrelyaciya" else sverka.NAPECHATANO[(s, k)][0] * (-1 if k == "prosadka_pct" else 1)
        v = zn_pech[(s, k)]
        otkl = (v - nap) / abs(nap) * 100
        rows.append({"strategiya": s, "pokazatel": name, "napechatano": nap, "vosproizvedeno": v,
                     "otklonenie_pct": otkl, "v_predelah_5pct": "да" if abs(otkl) <= 5 else "нет",
                     "do_goda_Y": zn_do[(s, k)]})
    return pd.DataFrame(rows)


def _vhody(pos):
    pos = np.asarray(pos, dtype=float)
    return int(np.sum((np.abs(pos[1:]) > 0) & (np.abs(pos[:-1]) == 0)))


def tablica_tikery(kody, stats):
    """kody: {вариант: позиции}. Шарп бумаги = sharpe_torg (как sharpe_trading у автора), доходность — ann_ret_pct."""
    rows = []
    for var, kod in kody.items():
        for s in sverka.STRAT:
            for t in sorted(kod.ticker.unique()):
                d = kod[(kod.strategy == s) & (kod.ticker == t)].sort_values("date")
                m = sverka._met(d)
                row = {"strategiya": s, "bumaga": t, "variant": var, "sharpe_bumagi": m["sharpe_torg"],
                       "dohodnost_pct_godovyh": m["dohodnost_pct"], "sdelok_vsego": _vhody(d["position"].values),
                       "sdelok_v_god": m["sdelok_v_god"], "dnej": m["n"]}
                if var == "kak_napechatano":
                    f = stats[(stats.strategy == s) & (stats.ticker == t)].iloc[0]
                    row.update(etalon_sharpe=float(f.sharpe_trading), etalon_dohodnost_pct=float(f.ann_ret_pct),
                               etalon_sdelok_v_god=float(f.trades_yr),
                               sovpalo_s_etalonom=bool(abs(round(m["sharpe_torg"], 3) - f.sharpe_trading) < 1e-9
                                                       and abs(round(m["dohodnost_pct"], 2) - f.ann_ret_pct) < 1e-9
                                                       and abs(round(m["sdelok_v_god"], 1) - f.trades_yr) < 1e-9))
                rows.append(row)
    return pd.DataFrame(rows)


def tablica_gody(kody, rf, kr):
    """Шарп избыточный портфеля 1/17 на сессиях года; определение — то же, что у итогового (pokazateli_portfelya)."""
    rows = []
    for var, kod in kody.items():
        for s in sverka.STRAT:
            port = sverka.portfel_strategii(kod, s, rf, kr)
            for y in dannye.GODA:
                p = port[port.index.year == y]
                rows.append({"strategiya": s, "variant": var, "god": y, "sessij": len(p),
                             "sharpe_izbytochnyj": metriki.pokazateli_portfelya(p)["sharpe_izbytochnyj"]})
    return pd.DataFrame(rows)
