"""K11: выбор круга 8 (U01–U08) для клетки (стратегия, бумага, год Y, исполнение): векторы критериев из куба + правила `krug8_pravila`. Определения — KRUG_8_opredeleniya.md.

Окно — `krug_okno.pravilo_okna` (одно место; тесты подменяют его мутантами): расширяющееся («rash»), у U06 ещё «n = 2, 3, 5». Комиссия отбора 0,40 % (ic = 0).
Шарп окна — `krug_okno.sharpe_vektor`; t — `krug5_vybor.godovye` + `krug5_kriterii.t_godov`; Сортино — `krug5_vybor.dnevnye` (строки окна [a0, E): ни одной цены с первой сессии Y);
входы окна — `krug3_vybor.vhody_okna`. Модули вызываются через атрибуты модуля: тесты честности подменяют их мутантами. Общие проходы считаются один раз на клетку.
"""
import numpy as np

from . import krug3_vybor as kv3, krug5_kriterii as kr, krug5_vybor as kv5, krug8_pravila as pr, krug_okno as ko

IC = kv5.IC
OKNA = {"sh": ("rash",), "sh2": ("n", 2), "sh3": ("n", 3), "sh5": ("n", 5)}
NUZHNO = {"u01": ("sh", "t", "sor"), "u02": ("sh", "t", "sor"), "u03": ("sh", "t"), "u04": ("sh", "t"), "u05": ("sh", "t"), "u06": ("sh", "sh2", "sh3", "sh5"),
          "u07": ("t",), "u08": ("sh", "vh"), "yakor": ("t",)}


def vektory(kub, sid, t, god, e, imena):
    """{имя: вектор (K,)} — `sh*` Шарп окна, `t` t годовых сумм, `sor` Сортино, `vh` входы окна; только запрошенные."""
    v = {im: ko.sharpe_vektor(kub, sid, t, god, OKNA[im], e, IC) for im in imena if im in OKNA}
    if "t" in imena:
        v["t"] = kr.t_godov(kv5.godovye(kub, sid, t, god, kv5.OKNO, e)[2])
    if "sor" in imena:
        v["sor"] = kv5.dnevnye(kub, sid, t, god, kv5.OKNO, e)[0]
    if "vh" in imena:
        v["vh"] = kv3.vhody_okna(kub, sid, t, god, kv5.OKNO, e, np.arange(kub.poz(sid, t).shape[0]))
    return v


def _primenit(poisk, v, sid, t, god, e):
    if poisk == "u01":
        return pr.u01(v["sh"], v["t"], v["sor"])
    if poisk == "u02":
        return pr.u02(v["sh"], v["t"], v["sor"])
    if poisk == "u03":
        return pr.u03(v["sh"], v["t"])
    if poisk == "u04":
        return pr.u04(v["sh"], v["t"])
    if poisk == "u05":
        return pr.u05(v["sh"], v["t"])
    if poisk == "u06":
        return pr.u06([v[k] for k in ("sh", "sh2", "sh3", "sh5")])
    if poisk == "u07":
        return pr.u07(v["t"], sid, t, god, e)
    if poisk == "u08":
        return pr.u08(v["sh"], v["vh"])
    if poisk == "yakor":
        return pr.yakor(v["t"])
    raise ValueError(f"вид {poisk}")


def vybory_kletki(kub, sid, t, god, e, poiski, polnyj=False):
    """{вид: выбор клетки}; `polnyj` — все использованные векторы критериев по сетке (для теста честности)."""
    v = vektory(kub, sid, t, god, e, sorted({x for p in poiski for x in NUZHNO[p]}))
    out = {}
    for p in poiski:
        out[p] = _primenit(p, v, sid, t, god, e)
        if polnyj:
            out[p]["polnyj"] = np.vstack([v[x] for x in NUZHNO[p]])
    return out


def vybor(kub, sid, t, god, e, poisk, polnyj=False):
    """Выбор клетки по одному виду."""
    return vybory_kletki(kub, sid, t, god, e, (poisk,), polnyj)[poisk]
