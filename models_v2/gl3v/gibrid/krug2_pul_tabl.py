"""Таблицы листа П круга 2 (К02): REZ, ZNACH, BEZ_ODNOJ, VESA, VKLAD_DATY, LUCHSHIE и реестры попыток и открытий (только таблицы, счёт — `krug2_pul`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metr, pravila_p as PP, znach as Z
from .krug1 import CELI, PERIODY, m17_per

POMETKA = "по карточке; список правил составлен после просмотра круга 1"
POMETKA_BEZ = "справочно по карточке: пул без одной компоненты"


def rez(h, Pf, Pt, komp) -> list:
    """Строки REZ: правило × период; к цели, к основе A2, к лучшей базовой компоненте периода (на общем ядре панели круга 1)."""
    best = {per: min((x for x in komp if x["period"] == per), key=lambda x: x["m17"]) for per in PERIODY}
    rows = []
    for per in PERIODY:
        P = Pt if per == "T2019" else Pf
        a2, b, cel = m17_per(P, "f_A2", per), best[per], CELI.get((per, h), np.nan)
        for imya in PP.IMENA + [PP.META]:
            m = m17_per(P, f"f_{imya}", per)
            rows.append(dict(h=h, period=per, pravilo=imya, m17=m, cel=cel, ot_celi=m - cel, ot_celi_pct=100 * (m / cel - 1),
                             osnova="A2", m17_osnovy=a2, ot_osnovy=m - a2, ot_osnovy_pct=100 * (m / a2 - 1),
                             luchshaya=b["komponenta"], m17_luchshej=b["m17"], ot_luchshej=m - b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1)))
    return rows


def znach(h, Pf, Pt) -> list:
    """Основное число (P_meta) и основа A2 против HAR-J на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in (PP.META, "A2"):
        c = f"f_{imya}"
        rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf, c, h)),
                 dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf, c, h, bez_2022=True)),
                 dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt, c, h, god=(2019, 2019)))]
    return rows


def sredn_ves(P, vesa: dict, per: str) -> np.ndarray:
    """Средние веса P2 (расширяющееся, уровни) по месяцам окна периода: full — после 126 известных дат; T2019 — месяцы 2019 года."""
    js = [j for j in vesa if (P.R.nk[j] >= PP.MIN_ISTORIYA if per == "full" else pd.Timestamp(P.R.D[j]).year == 2019)]
    return np.mean([vesa[j] for j in js], axis=0)


def bez_odnoj(h, run: str, P, it, Pn) -> list:
    """Справочно: P2 (расширяющееся, уровни) на пуле без одной компоненты; Δ = М17 без − М17 с (плюс — компонента помогает)."""
    pers = ("full", "full_bez2022") if run == "full" else ("T2019",)
    sr = sredn_ves(P, it.vesa["P2_Wexp_ur"], run)
    posl = it.vesa["P2_Wexp_ur"][max(it.vesa["P2_Wexp_ur"])]
    rows = []
    for c in P.cols:
        X = Pn[["ticker", "date", "tp", "rv"]].assign(f_bez=P.p2_bez(c))
        for per in pers:
            mb, mp = m17_per(X, "f_bez", per), m17_per(Pn, "f_P2_Wexp_ur", per)
            q = P.cols.index(c)
            rows.append(dict(h=h, period=per, komponenta=c, m17_bez=mb, m17_pul=mp, delta=mb - mp, delta_pct=100 * (mb / mp - 1), ves_sredn=sr[q], ves_posl=posl[q]))
    return rows


def vesa(h, run: str, P, it) -> pd.DataFrame:
    """Веса P2 (все) и P4 (ненулевые) по первым дням месяцев и выбор P-меты на месяц."""
    rows = []
    mes = it.mesyatsy.set_index("data")
    for p, ws in it.vesa.items():
        for j0, w in ws.items():
            m = mes.loc[str(P.R.D[j0])[:10]]
            if run == "T2019" and m["mesyac"] < "2019-01":
                continue
            for q, c in enumerate(P.cols):
                if p.startswith("P2") or w[q] > 0:
                    rows.append(dict(h=h, period=run, mesyac=m["mesyac"], data=m.name, izvestnyh_dat=m["izvestnyh_dat"], vybor_meta=m["pravilo"],
                                     m17_istorii_meta=m["m17_istorii"], variant=p, komponenta=c, ves=float(w[q])))
    return pd.DataFrame(rows)


def vklad_dat(Pf, col: str, n=30) -> pd.DataFrame:
    """Даты прогноза с наибольшим вкладом в М17 full: Σ потерь строк даты / (17·n бумаги); доля — к М17."""
    L = metr.poteri(Pf, col)
    m = metr.okno(Pf, (2017, 2025)) & L.notna()
    d = Pf.loc[m, ["ticker", "date"]].assign(L=L[m])
    d["v"] = d["L"] / (d["ticker"].nunique() * d.groupby("ticker")["L"].transform("size"))
    s = d.groupby("date")["v"].sum().sort_values(ascending=False, kind="stable")
    n = min(n, len(s))
    return pd.DataFrame(dict(rang=np.arange(1, n + 1), data=s.index[:n].strftime("%Y-%m-%d"), vklad=s.to_numpy()[:n], dolya=s.to_numpy()[:n] / s.sum()))


def luchshie(rez_df: pd.DataFrame) -> pd.DataFrame:
    """Просмотр: лучшее по М17 из правил P1–P4 (без меты и основы) по горизонту и периоду; не кандидат."""
    r = rez_df[~rez_df["pravilo"].isin(["A2", PP.META])]
    i = r.groupby(["h", "period"])["m17"].idxmin()
    return r.loc[i.to_numpy(), ["h", "period", "pravilo", "m17", "ot_osnovy_pct", "ot_luchshej_pct", "ot_celi_pct"]].reset_index(drop=True)


def popytki(rez_df: pd.DataFrame, bez_df: pd.DataFrame) -> pd.DataFrame:
    """Попытки листа: правила карточки (A2 — основа круга 1, уже в реестре) и справочные «без одной»; нумерация локальная."""
    r = rez_df[rez_df["pravilo"] != "A2"]
    a = pd.DataFrame(dict(pravilo=r["pravilo"], gorizont=r["h"], period=r["period"], m17=r["m17"], pometka=POMETKA))
    b = pd.DataFrame(dict(pravilo="P2_Wexp_ur_bez_" + bez_df["komponenta"].str[2:], gorizont=bez_df["h"], period=bez_df["period"], m17=bez_df["m17_bez"], pometka=POMETKA_BEZ))
    d = pd.concat([a, b], ignore_index=True)
    d.insert(0, "krug", 2)
    d.insert(1, "kartochka", "K02")
    d.insert(0, "nomer", np.arange(1, len(d) + 1))
    return d


def otkrytiya(pop: pd.DataFrame, k1pop: pd.DataFrame, k1otk: pd.DataFrame) -> pd.DataFrame:
    """Нарастающий счёт открытий с итогов круга 1 (пара «правило × период» — full и T2019; число — пара × горизонт; full_bez2022 — срез)."""
    k1 = k1pop[(k1pop["krug"] == 1) & k1pop["period"].isin(["full", "T2019"])]
    seen, last = set(zip(k1["pravilo"], k1["period"])), k1otk[k1otk["krug"] == 1].iloc[-1]
    n = {"full": int(last["nakop_pary_full"]), "T2019": int(last["nakop_pary_T2019"])}
    ch = {"full": int(last["nakop_chisla_full"]), "T2019": int(last["nakop_chisla_T2019"])}
    rows = []
    for r in pop[pop["period"].isin(["full", "T2019"])].sort_values(["period", "gorizont"], kind="stable").itertuples():
        if (r.pravilo, r.period) not in seen:
            seen.add((r.pravilo, r.period))
            n[r.period] += 1
        ch[r.period] += 1
        vid = "мета" if r.pravilo == PP.META else ("справочно" if "_bez_" in r.pravilo else "правило")
        rows.append(dict(nomer=len(rows) + 1, krug=2, pravilo=r.pravilo, vid=vid, period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"],
                         nakop_pary_T2019=n["T2019"], nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"]))
    return pd.DataFrame(rows)


def s_holm(rows: list) -> pd.DataFrame:
    return pd.DataFrame(Z.s_holm(rows))
