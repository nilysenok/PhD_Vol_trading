"""Таблицы круга 12 (К15): REZ, SLOI (лестница, слои отдельно, принятие), ZNACH, YACHEJKI, SKACHKI_OPRED, KONTROL, VKLAD_GOD_MES, VKLAD_BUMAGI, SPRAVKA_PO_GORIZONTAM, PERIOD_2026, SOSTAV_2026, реестры и ряды Г12 и Г12п."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug8_tabl as T8, krug10_tabl as T10, metr, potolki as POT, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import PLANKI_1, SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_12"
POMETKA = T8.POMETKA
SOSTAVY = {"G7p": (0, 0, 0), "G12_Ps": (1, 0, 0), "G12_Sb": (0, 1, 0), "G12_In": (0, 0, 1), "G12_PsSb": (1, 1, 0), "G12_PsIn": (1, 0, 1), "G12_SbIn": (0, 1, 1), "G12": (1, 1, 1)}  # (Пс, Сб, Ин) поверх Г7п
KONTROLI = {"G12_Ps_k": "контроль Пс: номера дат скачков сдвинуты на 250", "G12_Sb_k": "контроль Сб: флаг годовщины сдвинут на 125 строк", "G12_In_k": "контроль Ин: события сдвинуты на 30 торговых дат"}
VARIANTY = tuple(SOSTAVY) + tuple(KONTROLI)
SLOI = {"Ps": ("Пс", "G12_Ps"), "Sb": ("Сб", "G12_Sb"), "In": ("Ин", "G12_In")}
KONTROL_SLOYA = {"Ps": "G12_Ps_k", "Sb": "G12_Sb_k", "In": "G12_In_k"}
LESTNICA = (("G7p", "G7p"), ("+Ps", "G12_Ps"), ("+Sb", "G12_PsSb"), ("+In", "G12"))
EPS, _m = T10.EPS, T10._m
SPR_SLOJ = {1: "Лп (круг 9)", 5: "Лп (круг 9)", 22: "Рс (круг 11)"}
SPR_POMETKA = "отступление от правила принятия, не принято, ждёт владельца"
VKLAD_RYADY = ["f_G7p", "f_G12_Ps", "f_G12_Sb", "f_G12_In", "f_G12"]


def izmenil(Pf: dict) -> dict:
    """Слой отдельно поверх Г7п не пуст на full горизонта: ряд отличается от Г7п больше чем на 1e-12 (относительно); ключ (слой, h)."""
    return {(L, h): bool(np.abs(Pf[h][f"f_{v}"].to_numpy() / Pf[h]["f_G7p"].to_numpy() - 1).max() > EPS) for L, (_, v) in SLOI.items() for h in GOR}


def kontrol(rez_df: pd.DataFrame) -> dict:
    """Контроль слоёв на full по горизонтам: выигрыш слоя и контроля к Г7п (плюс — ниже Г7п); «исчез» — М17 контроля не ниже М17 Г7п."""
    out = {}
    for L, k in KONTROL_SLOYA.items():
        v, g = SLOI[L][1], lambda h: _m(rez_df, "G7p", h, "full")  # noqa: E731
        out[L] = {h: dict(vyigrysh=g(h) - _m(rez_df, v, h, "full"), vyigrysh_kontrol=g(h) - _m(rez_df, k, h, "full"), ischez=bool(_m(rez_df, k, h, "full") >= g(h))) for h in GOR}
    return out


def prinyatie(rez_df: pd.DataFrame, izm: dict, ctl: dict) -> dict:
    """Правило К15: слой отдельно поверх Г7п ниже на full на всех горизонтах, где не пуст, не выше на т2019 на всех таких горизонтах (допуск 1e-12), контроль выигрыша не даёт; причина словами."""
    out = {}
    for L, (_, v) in SLOI.items():
        hs = [h for h in GOR if izm[(L, h)]]
        full_ne = [h for h in hs if not _m(rez_df, v, h, "full") < _m(rez_df, "G7p", h, "full")]
        t19 = [(h, _m(rez_df, v, h, "T2019") - _m(rez_df, "G7p", h, "T2019")) for h in hs if _m(rez_df, v, h, "T2019") > _m(rez_df, "G7p", h, "T2019") + EPS]
        kon_ne = [h for h in hs if not ctl[L][h]["ischez"]]
        pr = ["слой пуст на всех горизонтах"] if not hs else []
        pr += ["на full не ниже Г7п: h" + ", h".join(map(str, full_ne))] if full_ne else []
        pr += ["на т2019 выше Г7п: " + ", ".join(f"h{h} ({d:+.5f})" for h, d in t19)] if t19 else []
        pr += ["контроль дал выигрыш: h" + ", h".join(map(str, kon_ne))] if kon_ne else []
        out[L] = dict(prinyat=not pr, full_nizhe=bool(hs) and not full_ne, t2019_ne_vyshe=not t19, kontrol_bez_vyigrysha=not kon_ne, ne_pust_na=hs,
                      prichina="; ".join(pr) if pr else "ниже на full на горизонтах слоя, т2019 не выше, контроль без выигрыша")
    return out


def imya_g12p(pr: dict) -> str:
    """Имя варианта Г12п — цепочка принятых слоёв (Пс, Сб, Ин); ни одного — Г7п."""
    s = tuple(int(pr[L]["prinyat"]) for L in ("Ps", "Sb", "In"))
    return next(k for k, v in SOSTAVY.items() if v == s)


def sloi(h, Pf, Pt, komp, pr, izm) -> list:
    """Лестница Г7п → +Пс → +Сб → +Ин (приращение к предыдущей ступени); слои отдельно поверх Г7п (приращение, принятие с причиной, пустота); контроль — приращение к Г7п."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g, m_ = m17_per(P, "f_G7p", per), lambda v: m17_per(P, f"f_{v}", per)  # noqa: E731
        spec = [("lestnitsa", s, v, None if i == 0 else m_(v) - m_(LESTNICA[i - 1][1]), "—", "—", "—") for i, (s, v) in enumerate(LESTNICA)]
        spec += [("otdelno", s, v, m_(v) - g, "принят" if pr[L]["prinyat"] else "не принят", pr[L]["prichina"], "нет" if izm[(L, h)] else "да") for L, (s, v) in SLOI.items()]
        spec += [("kontrol", f"{SLOI[L][0]} контроль", v, m_(v) - g, "—", "—", "—") for L, v in KONTROL_SLOYA.items()]
        for razdel, sloj, v, pri, prin, prich, pust in spec:
            m = m_(v)
            rows.append(dict(h=h, period=per, razdel=razdel, sloj=sloj, ryad=v, m17=m, prirashchenie=np.nan if pri is None else pri, ot_g7p_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1),
                             m17_luchshej=b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1), prinyat=prin, prichina=prich, pust_na_full=pust))
    return rows


def znach(h, Pf, Pt) -> list:
    """Г12, Г12п и Г7п против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in ("G12", "G12p", "G7p"):
        c = f"f_{imya}"
        rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf, c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf, c, h, bez_2022=True)),
                 dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt, c, h, god=(2019, 2019)))]
    return rows


def kontrol_tabl(h, Pf, Pt, izm) -> list:
    """KONTROL: М17 Г7п, слоя и контроля по срезам; выигрыши к Г7п; «выигрыш исчез» (М17 контроля не ниже Г7п)."""
    rows = []
    for per in PERIODY:
        P = _srez(Pf, Pt, per)
        for L, k in KONTROL_SLOYA.items():
            g, a, c = (m17_per(P, f"f_{v}", per) for v in ("G7p", SLOI[L][1], k))
            rows.append(dict(h=h, period=per, sloj=SLOI[L][0], pust_na_full="нет" if izm[(L, h)] else "да", m17_g7p=g, m17_sloj=a, m17_kontrol=c, vyigrysh=g - a, vyigrysh_kontrol=g - c, vyigrysh_ischez="да" if c >= g else "нет"))
    return rows


def yachejki(h, Pf) -> pd.DataFrame:
    """Множители ячеек и число строк по месяцам (full, 2017–2025) у каждого варианта со слоем: ячейка, строк в ячейке за месяц, множитель (на месяц постоянен), число известных строк ячейки на первую дату месяца (максимум по строкам)."""
    P = Pf[Pf["date"].dt.year.between(2017, 2025)]
    mes, rows = P["date"].dt.strftime("%Y-%m"), []
    for imya, (a, b, c) in SOSTAVY.items():
        for sl, on in zip(("ps", "sb", "in"), (a, b, c)):
            if not on:
                continue
            g = P.assign(mes=mes, y=P[f"c_{sl}"].to_numpy()).loc[lambda x: x["y"] > 0].groupby(["mes", "y"])
            m, n = g[f"m_{sl}_{imya}"], g[f"n_{sl}_{imya}"]
            if (m.nunique() > 1).any():
                raise ValueError(f"{imya}/{sl}: множитель ячейки меняется внутри месяца")
            rows += [dict(h=h, variant=imya, sloj=sl, yach=int(y), mesyac=k, n_strok_mes=int(s), mnozhitel=float(mm), n_izvestnyh=int(nn)) for (k, y), s, mm, nn in zip(m.size().index, m.size(), m.first(), n.max())]
    return pd.DataFrame(rows)


def skachki_opred(istochniki: dict) -> pd.DataFrame:
    """Число неожиданных скачков (rv ≥ 4·f Г7п h1) по годам даты цели и бумагам для каждого источника ряда h1; бумага «все» — сумма."""
    from . import pravila_ps as PPS
    rows = []
    for ist, H in istochniki.items():
        s = PPS.skachki(H).assign(god=lambda x: x["t"].dt.year)
        n = H.assign(god=H["tp"].dt.year).groupby(["god", "ticker"]).size().rename("n_strok_h1").reset_index()
        n = n.merge(s.groupby(["god", "ticker"]).size().rename("n_skachkov").reset_index(), how="left").fillna({"n_skachkov": 0})
        n = pd.concat([n, n.groupby("god")[["n_strok_h1", "n_skachkov"]].sum().reset_index().assign(ticker="все")], ignore_index=True)
        rows.append(n.assign(istochnik=ist, n_skachkov=lambda x: x["n_skachkov"].astype(int), dolya_pct=lambda x: 100 * x["n_skachkov"] / x["n_strok_h1"]))
    return pd.concat(rows, ignore_index=True)[["istochnik", "god", "ticker", "n_strok_h1", "n_skachkov", "dolya_pct"]]


def vklad(h, Pf) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год): Г7п, слои отдельно, Г12; разность к Г7п."""
    v = POT.vklad(Pf, VKLAD_RYADY)
    v["ryad"] = v["ryad"].str[2:]
    g = v[v["ryad"] == "G7p"].set_index(["god", "mes"])["vklad"]
    v["razn_k_G7p"] = v["vklad"] - g.reindex(pd.MultiIndex.from_frame(v[["god", "mes"]])).to_numpy()
    return v.assign(h=h)[["h", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok", "razn_k_G7p"]]


def vklad_bumagi(h, Pf, Pt) -> pd.DataFrame:
    """Вклад бумаги в М17 (потеря бумаги / 17), full (2017–2025) и т2019; разность к Г7п; число строк."""
    rows = []
    for per, P, god in (("full", Pf, (2017, 2025)), ("T2019", Pt, (2019, 2019))):
        for c in VKLAD_RYADY:
            L = metr.poteri(P, c)
            m = metr.okno(P, god) & L.notna()
            q = L[m].groupby(P.loc[m, "ticker"]).agg(["mean", "size"])
            rows += [dict(h=h, period=per, ryad=c[2:], ticker=t, vklad=r["mean"] / len(q), m_bumagi=r["mean"], n_strok=int(r["size"])) for t, r in q.iterrows()]
    d = pd.DataFrame(rows)
    g = d[d["ryad"] == "G7p"].set_index(["period", "ticker"])["vklad"]
    return d.assign(razn_k_G7p=d["vklad"] - g.reindex(pd.MultiIndex.from_frame(d[["period", "ticker"]])).to_numpy())


def spravka(Pf: dict, Pt: dict, komp: dict, k9, k11) -> pd.DataFrame:
    """Справочная таблица «по горизонтам» (не кандидат): Лп круга 9 на h1 и h5, Рс круга 11 на h22 (`f_SPR`) — шесть чисел и без 2022, p против HAR-J (двусторонний, односторонний, Холм на 3 по full),
    контроль из таблиц кругов 9 и 11 и «что дало бы правило принятия на этом горизонте» (full ниже Г7п, т2019 не выше, контроль без выигрыша)."""
    rows = []
    for h in GOR:
        best = luchshie(komp[h])
        for per in PERIODY:
            P, cel = _srez(Pf[h], Pt[h], per), CELI.get((per, h), np.nan)
            g, m = m17_per(P, "f_G7p", per), m17_per(P, "f_SPR", per)
            z = Z.protiv_harj(Pf[h], "f_SPR", h, bez_2022=per == "full_bez2022") if per != "T2019" else Z.protiv_harj(Pt[h], "f_SPR", h, god=(2019, 2019))
            rows.append(dict(h=h, sloj=SPR_SLOJ[h], period=per, m17_g7p=g, m17=m, prirashchenie=m - g, cel=cel, ot_celi_pct=100 * (m / cel - 1), m17_luchshej=best[per]["m17"], ot_luchshej_pct=100 * (m / best[per]["m17"] - 1), p2=z["p2"], p1=z["p1"]))
    d = pd.DataFrame(rows)
    for k in ("p2", "p1"):
        f = d[d["period"] == "full"]
        d[f"{k}_holm3"] = np.nan
        d.loc[f.index, f"{k}_holm3"] = Z.holm(f[k].to_numpy())
    kon = {h: bool((k9 if h < 22 else k11).query("h == @h and period == 'full'")["vyigrysh_ischez"].iloc[0] == "да") for h in GOR}
    pr = {h: bool(d.query("h == @h and period == 'full'")["prirashchenie"].iloc[0] < 0 and d.query("h == @h and period == 'T2019'")["prirashchenie"].iloc[0] <= EPS and kon[h]) for h in GOR}
    return d.assign(kontrol_ischez=d["h"].map(kon).map({True: "да", False: "нет"}), prinyalos_po_gorizontu=d["h"].map(pr).map({True: "да", False: "нет"}), pometka=SPR_POMETKA)


def ryady(R: dict, g12p: str) -> dict:
    """Ряды Г12 и Г12п: full (все строки) и T2019 (год 2019) × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya, col in (("G12", "f_G12"), ("G12p", f"f_{g12p}")):
        for per in ("full", "T2019"):
            for h in GOR:
                P = R[per][h]["P"]
                out[f"{imya}_{per}_h{h}"] = T8._ryad(P[P["date"].dt.year == 2019] if per == "T2019" else P, col)
    return out


def ryady_2026(y: dict, g12p: str) -> dict:
    """Ряды Г12 и Г12п на пуле 2026 года: `*_Y2026_h*` — строки 2026 года; `*_pul2026_2017_2025_h*` — строки 2017–2025 на том же пуле."""
    out = {}
    for imya, col in (("G12", "f_G12"), ("G12p", f"f_{g12p}")):
        for h in GOR:
            P = y[h]["P"]
            out[f"{imya}_Y2026_h{h}"] = T8._ryad(P[P["date"].dt.year == 2026], col)
            out[f"{imya}_pul2026_2017_2025_h{h}"] = T8._ryad(P[P["date"].dt.year <= 2025], col)
    return out


def period_2026(R: dict, y: dict, g12p: str) -> tuple:
    """PERIOD_2026: Г7п, Г12, Г12п и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; цена урезания; SOSTAV_2026 — ряды пула."""
    ryady_ = (("G7p", "f_G7p"), ("G12", "f_G12"), ("G12p", f"f_{g12p}"), ("harj", "f_harj"), ("lgbm", "f_lgbm"), ("xgb", "f_xgb"))
    rows = []
    for h in GOR:
        Pf, Pt, Y = R["full"][h]["P"], R["T2019"][h]["P"], y[h]["P"]
        for pul, P, sr in (("polnyj", Pf, SREZY_2026[:1]), ("urezannyj", Y, SREZY_2026)):
            for srez, god in sr:
                Q = P[(P["date"].dt.year >= god[0]) & (P["date"].dt.year <= god[1])]
                cel = CELI[("full", h)] if srez != "2026_yan_fev" else np.nan
                for ryad, col in ryady_:
                    m = metr.m17(Q, col, god)
                    rows.append(dict(h=h, pul=pul, srez=srez, ryad=ryad, m17=m, n_strok=int(len(Q)), cel=cel, ot_celi_pct=100 * (m / cel - 1)))
        for ryad, col in ryady_:
            cel, m = CELI[("T2019", h)], metr.m17(Pt, col, (2019, 2019))
            rows.append(dict(h=h, pul="polnyj", srez="t2019", ryad=ryad, m17=m, n_strok=int((Pt["date"].dt.year == 2019).sum()), cel=cel, ot_celi_pct=100 * (m / cel - 1)))
    d = pd.DataFrame(rows)
    pol = d[(d["pul"] == "polnyj") & (d["srez"] == "2017_2025")].set_index(["h", "ryad"])["m17"]
    d["ot_polnogo_pct"] = [100 * (r.m17 / pol[(r.h, r.ryad)] - 1) if (r.pul == "urezannyj" and r.srez == "2017_2025") else np.nan for r in d.itertuples()]
    sost = pd.DataFrame([dict(h=h, n_ryadov=len(y[h]["cols"]), ryady=" ".join(c[2:] for c in y[h]["cols"]), cepochka=g12p) for h in GOR])
    return d, sost


def otkrytiya(pop: pd.DataFrame, reg_dir) -> pd.DataFrame:
    """Нарастающий счёт открытий листа с итога круга 1: пара «правило × срез» — full и T2019, число — пара × горизонт; прочие срезы не считаются."""
    k1pop, k1otk = pd.read_csv(reg_dir / "POPYTKI.csv"), pd.read_csv(reg_dir / "OTKRYTIYA.csv")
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
        vid = "основное" if r.pravilo == "G12" else ("контроль" if r.pravilo.endswith("_k") else "просмотр")
        rows.append(dict(nomer=len(rows) + 1, krug=12, pravilo=r.pravilo, vid=vid, period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def popytki_otkrytiya(tab: dict, reg_dir, g12p: str) -> tuple:
    """Попытки и открытия листа: варианты REZ (кроме Г7п — число уже в круге 7 — и алиаса Г12п), Г12п на пуле 2026 года (если не Г7п); срезы вне full и T2019 в счёте не участвуют. Справочная таблица — повтор чисел кругов 9 и 11, в счёт не входит."""
    r = tab["REZ"][~tab["REZ"]["pravilo"].isin(["G7p", "G12p"])]
    pom = r["pravilo"].map(KONTROLI).fillna(POMETKA).to_numpy()
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=pom))
    q = tab["PERIOD_2026"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"] == "G12p")] if g12p != "G7p" else q.iloc[0:0]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 12)
    p.insert(2, "kartochka", "K15")
    return p, otkrytiya(p, reg_dir)


def tablicy_vse(R: dict, komp: dict, reg_dir) -> tuple:
    """Таблицы и ряды круга 12 по результатам задач `krug12_g12.zadacha`; Г12п — цепочка принятых слоёв (алиас `f_G12p` в панелях). PERIOD_2026, SKACHKI_OPRED, реестры — отдельно."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    rez_df = pd.DataFrame([x for h in GOR for x in T10.rez(h, Pf[h], Pt[h], komp[h], VARIANTY)])
    izm = izmenil(Pf)
    ctl = kontrol(rez_df)
    pr = prinyatie(rez_df, izm, ctl)
    g12p = imya_g12p(pr)
    for h in GOR:
        Pf[h]["f_G12p"], Pt[h]["f_G12p"] = Pf[h][f"f_{g12p}"], Pt[h][f"f_{g12p}"]
    rez_df = pd.DataFrame([x for h in GOR for x in T10.rez(h, Pf[h], Pt[h], komp[h], VARIANTY + ("G12p",))])
    k9, k11 = pd.read_csv(reg_dir / "krug_9/KONTROL.csv").query("variant == 'G9'"), pd.read_csv(reg_dir / "krug_11/KONTROL.csv").query("sloj == 'Рс'")
    tab = {"REZ": rez_df, "SLOI": pd.DataFrame([x for h in GOR for x in sloi(h, Pf[h], Pt[h], komp[h], pr, izm)]), "ZNACH": pd.DataFrame(Z.s_holm([x for h in GOR for x in znach(h, Pf[h], Pt[h])])),
           "YACHEJKI": pd.concat([yachejki(h, Pf[h]) for h in GOR], ignore_index=True), "KONTROL": pd.DataFrame([x for h in GOR for x in kontrol_tabl(h, Pf[h], Pt[h], izm)]),
           "VKLAD_GOD_MES": pd.concat([vklad(h, Pf[h]) for h in GOR], ignore_index=True), "VKLAD_BUMAGI": pd.concat([vklad_bumagi(h, Pf[h], Pt[h]) for h in GOR], ignore_index=True),
           "SPRAVKA_PO_GORIZONTAM": spravka(Pf, Pt, komp, k9, k11)}
    return tab, ryady(R, g12p), dict(pr=pr, g12p=g12p, ctl=ctl, izm=izm)


def shest_chisel(out_t) -> str:
    """Шесть чисел Г12, Г12п и Г7п (цель / факт / отклонение / к Г7п / к лучшей / статус), без 2022 и планки 0–3 — из записанных `REZ.csv` и `ZNACH.csv`."""
    r, z, s = pd.read_csv(out_t / "REZ.csv"), pd.read_csv(out_t / "ZNACH.csv"), []
    for imya in ("G12", "G12p", "G7p"):
        g = r[r["pravilo"] == imya]
        s += [f"{imya}: Число        Цель   Факт     Откл.   К Г7п    К лучш.  Статус"]
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                cel = f"{x['cel']:.3f}" if x["cel"] == x["cel"] else "  —  "
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {x['ot_celi_pct'] if x['cel'] == x['cel'] else float('nan'):+6.1f} % {x['ot_g7p_pct']:+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
        f, t = g[g["period"] == "full"].set_index("h"), g[g["period"] == "T2019"].set_index("h")
        p = z[(z["pravilo"] == imya) & (z["period"] == "full")].set_index("h")
        p0 = all(f.loc[h, "ot_luchshej"] <= 0 and t.loc[h, "ot_luchshej"] <= 0 for h in GOR)
        p1 = all(f.loc[h, "m17"] <= PLANKI_1[h] for h in GOR)
        p2, p2h = all(p.loc[h, "p2"] < 0.01 for h in GOR), all(p.loc[h, "p2_holm3"] < 0.01 for h in GOR)
        p3 = sum(x["m17"] <= x["cel"] for per in (f, t) for _, x in per.iterrows())
        s.append(f"{imya}: планка 0 {'да' if p0 else 'нет'}; 1 {'да' if p1 else 'нет'}; 2 {'да' if p2 else 'нет'} (Холм 3: {'да' if p2h else 'нет'}); 3: {p3} из 6")
    return "\n".join(s)
