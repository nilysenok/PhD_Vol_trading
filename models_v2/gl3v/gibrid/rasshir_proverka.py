"""Z04: сверка М17 дополнительных рядов с числами источников, покрытие, проверка сдвига и подмены данных — по записанным панелям `panel_r`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metr, panel, puti, rasshir_do2017 as D, rasshir_kalendar as KL, rasshir_ryady as R, rasshir_sbor as B, rasshir_sdvig as SD, rasshir_sostoyanie as S

NOVYE = list(R.NAMES) + [f"f_h{g}_{c}" for g in (1, 5) for c in B.KOMP]
SOST = S.STOLBCY + ["s_razbros"]
KAL = KL.STOLBCY_CAL + [f"div_{r}_{c}" for r in "sm" for c in KL.STOLBCY_DIV] + KL.STOLBCY_CBR
CHTENIE = {"full": panel.OKNO["full"], "T2019": panel.OKNO["T2019"], "Y2026": panel.OKNO["Y2026"]}


def chitat_r(period: str, h: int) -> pd.DataFrame:
    return pd.read_parquet(D.fajl(h) if period == "PRED2017" else B.fajl(period, h))


def m17_ryada(p: pd.DataFrame, col, period: str) -> float:
    return metr.m17(p, col, god=(2015, 2016) if period == "PRED2017" else CHTENIE[period])


def sverka() -> pd.DataFrame:
    """Строки: ряд, h, период, число источника, М17 по панели, знаков, совпало. Дополнительные ряды full и T2019 + столбцы базовой панели (опора, зёрна)."""
    rows = []
    for h in puti.HORIZONTY:
        pf, pt = chitat_r("full", h), chitat_r("T2019", h)
        for name, byh in R.EXP.items():
            if h not in byh:
                continue
            ex_f, nf, ex_t, nt = byh[h]
            col = [f"f_lgbm_z{s}" for s in (42, 43, 44)] if name == "f_lgbm_zerna" else name
            for per, p, ex, nd in (("full", pf, ex_f, nf), ("T2019", pt, ex_t, nt)):
                if ex is None:
                    continue
                got = m17_ryada(p, col, per)
                rows.append(dict(ryad=name, h=h, period=per, istochnik=ex, po_paneli=got, znakov=nd, sovpalo=R.sovpalo(got, ex, nd)))
    return pd.DataFrame(rows)


def M17_bez_ozhidaniya() -> pd.DataFrame:
    """М17 рядов, у которых в источнике нет числа (в панелях full / T2019 / Y2026): справочно."""
    rows = []
    for h in puti.HORIZONTY:
        for per in ("full", "T2019", "Y2026"):
            p = chitat_r(per, h)
            for n in R.NAMES:
                have = R.EXP.get(n, {}).get(h)
                ex = None if have is None else (have[0] if per == "full" else have[2] if per == "T2019" else None)
                if p[n].notna().sum() and ex is None:
                    try:
                        rows.append(dict(ryad=n, h=h, period=per, m17=m17_ryada(p, n, per)))
                    except Exception as e:  # бумаг меньше 17 и т. п. — называем, не прячем
                        rows.append(dict(ryad=n, h=h, period=per, m17=np.nan, zametka=str(e)[:60]))
    return pd.DataFrame(rows)


def pokrytie() -> pd.DataFrame:
    """Доля ключей панели с конечным значением: full / T2019 / Y2026 / PRED2017 (до 2017 — только столбцы, что там есть)."""
    rows = []
    for h in puti.HORIZONTY:
        ps = {per: chitat_r(per, h) for per in ("full", "T2019", "Y2026", "PRED2017")}
        ps["T2019"] = ps["T2019"][ps["T2019"]["god"] == 2019]  # в панели T2019 есть и строки 2018 (валидация): покрытие считается по 2019 году
        cols = [c for c in NOVYE + SOST + KAL if c in ps["full"].columns]
        cols += [c for c in D.NECHISTO + ["f_harc_syroj", "f_harj"] if c in ps["PRED2017"].columns]
        for c in dict.fromkeys(cols):
            r = dict(stolbec=c, h=h)
            for per, p in ps.items():
                r[per] = float(p[c].notna().mean()) if c in p.columns else np.nan
            r["n_full"] = int(ps["full"][c].notna().sum()) if c in ps["full"].columns else 0
            rows.append(r)
    return pd.DataFrame(rows)


def sdvig() -> pd.DataFrame:
    hist = S.istoriya()
    out = []
    for h in puti.HORIZONTY:
        p = chitat_r("full", h)
        cols = [c for c in NOVYE + SOST + KAL if c in p.columns and p[c].notna().sum() > 30]
        out.append(SD.korrelyaciya(p, cols, hist).assign(h=h, panel="full"))
        q = chitat_r("PRED2017", h)  # до 2017 года: те же столбцы состояния и календарей плюс ряды прогнозов 2015–2016
        cq = ["f_harj", "f_xgb_opora_exp", "f_st_exp", "f_harc_syroj"] + D.NECHISTO + SOST + KAL
        out.append(SD.korrelyaciya(q, [c for c in cq if q[c].notna().sum() > 30], hist).assign(h=h, panel="PRED2017"))
    return pd.concat(out, ignore_index=True)


def podmena(D_=pd.Timestamp("2020-06-30")) -> dict:
    """Число различий в строках date ≤ D при подмене истории после D: состояние; дивиденды и ставка — удаление событий, известных позже D."""
    hist = S.istoriya()
    res = {"sostoyanie": SD.utechka_sostoyaniya(S.priznaki, hist, S.STOLBCY, D_)}
    p = chitat_r("full", 5)[["ticker", "date", "tp"]]
    p = p[p["date"] <= D_ + pd.Timedelta(days=60)].reset_index(drop=True)
    close = hist[["ticker", "date", "close"]]
    for pre, ev in zip(("s", "m"), B.sobytiya(hist)):
        a = KL.dividendy(p, ev, close)
        b = KL.dividendy(p, ev[ev["announce_pit"] <= D_], close)
        res[f"div_{pre}"] = SD.razlichiya(pd.concat([p, a], axis=1), pd.concat([p, b], axis=1), KL.STOLBCY_DIV, D_)
    cbr = KL.cbr_chitat()
    a, b = KL.zasedaniya(p, cbr), KL.zasedaniya(p, cbr[cbr["known_from"] <= D_])
    res["cbr"] = SD.razlichiya(pd.concat([p, a], axis=1), pd.concat([p, b], axis=1), KL.STOLBCY_CBR, D_)
    return res
