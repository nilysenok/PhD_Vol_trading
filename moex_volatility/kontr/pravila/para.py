"""K19: парное определение «с дивидендами / без» для круга и ворот, моменты дневного ряда, половины разработки, сверка разрыва отсечки.

Основное определение — вариант с `dividendy := true` (K16), справочное — тот же вариант с `dividendy := false`; значение `dividendy` в JSON не важно.
Файлы пишутся детерминированно (порядок — как в расчёте, без времени). Определения — `DVIZHOK.md`, «Дополнение K19».
"""
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from .. import metriki
from . import dannye_tf, dividendy, dsr, pokazateli, pokazateli_schet as ps

OPREDELENIE = "s_dividendami"                       # значение ключа `opredelenie` в KARTOCHKA_N.json
IMYA = {True: "s_dividendami", False: "bez_dividendov"}
POLOVINA_1 = pd.Timestamp("2018-12-28")             # конец первой половины разработки (условие (г), `PRAVILA_2.md`, дополнение 17:35)
POLOVINA_2 = pd.Timestamp("2019-01-03")             # начало второй половины
KOLONKI_MOMENTOV = ["variant", "ispolnenie", "strategiya", "opredelenie", "dnej", "srednee", "std", "asimmetriya", "ekscess", "sharpe_dnevnoj"]
KOLONKI_MOMENTOV_K = KOLONKI_MOMENTOV + ["let"]                 # K20: круг в календарной шкале
KOLONKI_MOMENTOV_V = KOLONKI_MOMENTOV + ["let", "srez"]          # K20: ворота (всегда календарная шкала)
KOLONKI_POLOVIN = ["variant", "ispolnenie", "strategiya", "period", "dnej", "sharpe_izbytochnyj", "tip"]
KOLONKI_SVERKI = ["tiker", "vyplat", "mediana_doli", "dolya_v_0_5_1_5"]
DOLYA_OT, DOLYA_DO = 0.5, 1.5
KW = dict(index=False, lineterminator="\n")


def schitat_paru(ist, v, per, stavka_fn, es=(0, 1), shkala="252"):
    """((v с дивидендами, {e: Rezultat}), (v без дивидендов, {e: Rezultat})) — один и тот же вариант, два определения. shkala — как у `ps.schitat_variant`."""
    osn, bez = (dataclasses.replace(v, dividendy=d) for d in (True, False))
    return (osn, ps.schitat_variant(ist, osn, per, stavka_fn, es=es, shkala=shkala)), (bez, ps.schitat_variant(ist, bez, per, stavka_fn, es=es, shkala=shkala))


def sharpe_dnevnoj(rs, kalendarnaya):
    """SR формулы DSR. Шкала 252: годовой избыточный Шарп / √252. Календарная (K20): mean(excess) / std(total, ddof = 1) — без шкалы."""
    if kalendarnaya:
        return float(np.mean(rs.port["excess_ret"]) / np.std(rs.port["total_ret"], ddof=1))
    return dsr.dnevnoj(rs.shest["sharpe_izbytochnyj"])


def momenty(vid, rez, opredelenie, srez=None):
    """Строки `_momenty` одного определения: по исполнению × стратегии — моменты дневного ряда excess портфеля (того, по которому считается Шарп);
    `sharpe_dnevnoj` — дневной SR для DSR (`sharpe_dnevnoj`). При календарной шкале (K20) — ещё `let` (G периода); `srez` — имя среза ворот."""
    out = []
    for e in sorted(rez):
        kal = rez[e].shkala == "kalendarnaya" if hasattr(rez[e], "shkala") else False
        for sid in ("S1", "S2"):
            rs = getattr(rez[e], sid)
            t, m, sd, sk, ku = dsr.momenty_ryada(rs.port["excess_ret"].values)
            r = {"variant": vid, "ispolnenie": ps.ISPOLNENIYA[e], "strategiya": sid, "opredelenie": opredelenie, "dnej": t, "srednee": m,
                 "std": sd, "asimmetriya": sk, "ekscess": ku, "sharpe_dnevnoj": sharpe_dnevnoj(rs, kal)}
            if kal:
                r["let"] = rez[e].let
            if srez is not None:
                r["srez"] = srez
            out.append(r)
    return out


def _sharpe(port, let=None):
    return metriki.pokazateli_portfelya(port, let)["sharpe_izbytochnyj"] if len(port) > 1 else float("nan")


def poloviny(vid, rez):
    """Строки `_poloviny`: Шарп избыточный на половинах разработки (до 28.12.2018 и с 03.01.2019; 29.12.2018–02.01.2019 не входят) и на всём
    периоде показателей (контроль); у вариантов с отбором по прошлому первая половина начинается 01.01.2017. Формат — `KRUG_5_poloviny.csv`."""
    out = []
    for e in sorted(rez):
        nach = pd.to_datetime(rez[e].period.split("-")[0], format="%d.%m.%Y")
        konec = dannye_tf.RAZRABOTKA_KONEC
        met = (("p1_%s_%s" % (f"{nach:%Y-%m-%d}", f"{POLOVINA_1:%Y-%m-%d}"), lambda i: i <= POLOVINA_1, "polovina"),
               ("p2_%s_%s" % (f"{POLOVINA_2:%Y-%m-%d}", f"{konec:%Y-%m-%d}"), lambda i: i >= POLOVINA_2, "polovina"),
               ("polnyj", lambda i: np.ones(len(i), dtype=bool), "kontrol"))
        kal = getattr(rez[e], "kal", None)                  # K20: календарная шкала — G каждой половины по календарным дням
        gr = None if kal is None else ((kal[0], pd.Timestamp("2018-12-31")), (pd.Timestamp("2019-01-01"), kal[1]), kal)
        for sid in ("S1", "S2"):
            port = getattr(rez[e], sid).port
            for (imya, maska, tip), g in zip(met, gr or (None,) * 3):
                p = port[maska(port.index)]
                out.append({"variant": vid, "ispolnenie": ps.ISPOLNENIYA[e], "strategiya": sid, "period": imya, "dnej": len(p),
                            "sharpe_izbytochnyj": _sharpe(p, None if g is None else pokazateli.let_perioda(*g)), "tip": tip})
    return out


def zapisat_tablicu(katalog, imya, strok, kolonki, float_format="%.10g"):
    katalog = Path(katalog)
    katalog.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(strok, columns=kolonki).to_csv(katalog / f"{imya}.csv", float_format=float_format, **KW)


def div_sverka(ist, den, bumagi, nachalo, konec):
    """Сводка разрыва отсечки на данных ворот БЕЗ цен и дат отдельных выплат: по бумаге (и строка `ALL`) — число выплат с днём отсечки в
    [nachalo, konec], медиана доли «(закрытие₋₁ − открытие дня отсечки) / дивиденд» (цены без поправки), доля выплат с долей в 0,5–1,5.
    Выплаты одного дня отсечки складываются, как в `dividendy.korrektirovka`; выплаты вне ряда пропускаются."""
    stroki, vse = [], []
    for t in bumagi:
        ry = ist.ryad("1d", "osnovnaya", t, False, den)
        dni = ry.t.astype("datetime64[ns]").astype("datetime64[D]")
        po_baram = {}
        for lc, d in ist.sobytiya(t):
            g = dividendy.bar_otsechki(dni, lc)
            if 0 < g < ry.n and np.datetime64(nachalo, "D") <= dni[g] <= np.datetime64(konec, "D"):
                po_baram[g] = po_baram.get(g, 0.0) + float(d)
        doli = [float((ry.craw[g - 1] - ry.o[g]) / d) for g, d in sorted(po_baram.items()) if d > 0]
        stroki.append(_stroka_sverki(t, doli))
        vse += doli
    return stroki + [_stroka_sverki("ALL", vse)]


def _stroka_sverki(tiker, doli):
    if not doli:
        return {"tiker": tiker, "vyplat": 0, "mediana_doli": float("nan"), "dolya_v_0_5_1_5": float("nan")}
    x = np.asarray(doli)
    return {"tiker": tiker, "vyplat": len(x), "mediana_doli": float(np.median(x)),
            "dolya_v_0_5_1_5": float(np.mean((x >= DOLYA_OT) & (x <= DOLYA_DO)))}
