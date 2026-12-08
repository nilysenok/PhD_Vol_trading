"""Таблицы круга 14 (К17): REZ, SLOI (лестница, слои отдельно, принятие), ZNACH, SRABOTAL, OBSHCHIE_SKACHKI, PARAMETRY, KONTROL, VKLAD_GOD_MES, PERIOD_2026, SOSTAV_2026, реестры и ряды Г14 и Г14п."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug8_tabl as T8, krug10_tabl as T10, metr, pravila_os as OS, pravila_ps as PPS, potolki as POT, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import PLANKI_1, SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_14"
POMETKA = T8.POMETKA
SOSTAVY = {"G7d": (0, 0, 0), "G14_Og": (1, 0, 0), "G14_Os": (0, 1, 0), "G14_Lh": (0, 0, 1), "G14_Og_Os": (1, 1, 0), "G14_Og_Lh": (1, 0, 1), "G14_Os_Lh": (0, 1, 1), "G14": (1, 1, 1)}  # (Ог, Ос, Лх) поверх Г7д
KONTROLI = {"G14_Og_k": "контроль Ог: ряд ln S сдвинут на 250 строк внутри бумаги", "G14_Os_k": "контроль Ос: даты общих скачков сдвинуты на 250", "G14_Lh_k": "контроль Лх: ряд v сдвинут на 250 дат"}
VARIANTY = tuple(SOSTAVY) + tuple(KONTROLI)
SLOI = {"Og": ("Ог", "G14_Og"), "Os": ("Ос", "G14_Os"), "Lh": ("Лх", "G14_Lh")}
KONTROL_SLOYA = {"Og": "G14_Og_k", "Os": "G14_Os_k", "Lh": "G14_Lh_k"}
LESTNICA = (("G7d", "G7d"), ("+Og", "G14_Og"), ("+Os", "G14_Og_Os"), ("+Lh", "G14"))
EPS, _m = T10.EPS, T10._m
VKLAD_RYADY = ["f_G7d", "f_G14_Og", "f_G14_Os", "f_G14_Lh", "f_G14"]


def rez(h, Pf, Pt, komp, varianty=VARIANTY) -> list:
    """Строки REZ: вариант × срез; к цели, к Г7д, к лучшей базовой компоненте среза."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G7d", per)
        for imya in varianty:
            m = m17_per(P, f"f_{imya}", per)
            rows.append(dict(h=h, period=per, pravilo=imya, m17=m, cel=cel, ot_celi=m - cel, ot_celi_pct=100 * (m / cel - 1), m17_g7d=g, ot_g7d=m - g, ot_g7d_pct=100 * (m / g - 1),
                             luchshaya=b["komponenta"], m17_luchshej=b["m17"], ot_luchshej=m - b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1)))
    return rows


def izmenil(Pf: dict) -> dict:
    """Слой отдельно поверх Г7д не пуст на full горизонта: ряд отличается от Г7д больше чем на 1e-12 (относительно); ключ (слой, h)."""
    return {(L, h): bool(np.abs(Pf[h][f"f_{v}"].to_numpy() / Pf[h]["f_G7d"].to_numpy() - 1).max() > EPS) for L, (_, v) in SLOI.items() for h in GOR}


def ischez(g: float, c: float) -> bool:
    """Критерий «выигрыша нет» (К17): М17 контроля не ниже М17 Г7д."""
    return bool(c >= g)


def kontrol(rez_df: pd.DataFrame) -> dict:
    """Контроль слоёв на full по горизонтам: выигрыш слоя и контроля к Г7д (плюс — ниже Г7д); «исчез» — М17 контроля не ниже М17 Г7д."""
    out = {}
    for L, k in KONTROL_SLOYA.items():
        out[L] = {}
        for h in GOR:
            g, a, c = _m(rez_df, "G7d", h, "full"), _m(rez_df, SLOI[L][1], h, "full"), _m(rez_df, k, h, "full")
            out[L][h] = dict(vyigrysh=g - a, vyigrysh_kontrol=g - c, ischez=ischez(g, c))
    return out


def prinyatie(rez_df: pd.DataFrame, izm: dict, ctl: dict) -> dict:
    """Правило К17: слой отдельно поверх Г7д ниже на full на всех горизонтах, где не пуст, не выше на т2019 на всех таких горизонтах (допуск 1e-12), контроль выигрыша не даёт; причина словами."""
    out = {}
    for L, (_, v) in SLOI.items():
        hs = [h for h in GOR if izm[(L, h)]]
        full_ne = [h for h in hs if not _m(rez_df, v, h, "full") < _m(rez_df, "G7d", h, "full")]
        t19 = [(h, _m(rez_df, v, h, "T2019") - _m(rez_df, "G7d", h, "T2019")) for h in hs if _m(rez_df, v, h, "T2019") > _m(rez_df, "G7d", h, "T2019") + EPS]
        kon_ne = [h for h in hs if not ctl[L][h]["ischez"]]
        pr = ["слой пуст на всех горизонтах"] if not hs else []
        pr += ["на full не ниже Г7д: h" + ", h".join(map(str, full_ne))] if full_ne else []
        pr += ["на т2019 выше Г7д: " + ", ".join(f"h{h} ({d:+.5f})" for h, d in t19)] if t19 else []
        pr += ["контроль дал выигрыш: h" + ", h".join(map(str, kon_ne))] if kon_ne else []
        out[L] = dict(prinyat=not pr, full_nizhe=bool(hs) and not full_ne, t2019_ne_vyshe=not t19, kontrol_bez_vyigrysha=not kon_ne, ne_pust_na=hs,
                      prichina="; ".join(pr) if pr else "ниже на full на горизонтах слоя, т2019 не выше, контроль без выигрыша")
    return out


def imya_g14p(pr: dict) -> str:
    """Имя варианта Г14п — Г7д с принятыми слоями (Ог, Ос, Лх); ни одного — Г7д."""
    s = tuple(int(pr[L]["prinyat"]) for L in ("Og", "Os", "Lh"))
    return next(k for k, v in SOSTAVY.items() if v == s)


def sloi(h, Pf, Pt, komp, pr, izm) -> list:
    """Лестница Г7д → +Ог → +Ос → +Лх (приращение к предыдущей ступени); слои отдельно поверх Г7д (приращение, принятие с причиной, пуст ли на горизонте); контроль — приращение к Г7д."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g, m_ = m17_per(P, "f_G7d", per), lambda v: m17_per(P, f"f_{v}", per)  # noqa: E731
        spec = [("lestnitsa", s, v, None if i == 0 else m_(v) - m_(LESTNICA[i - 1][1]), "—", "—", np.nan) for i, (s, v) in enumerate(LESTNICA)]
        spec += [("otdelno", s, v, m_(v) - g, "принят" if pr[L]["prinyat"] else "не принят", pr[L]["prichina"], "да" if not izm[(L, h)] else "нет") for L, (s, v) in SLOI.items()]
        spec += [("kontrol", f"{SLOI[L][0]} контроль", v, m_(v) - g, "—", "—", np.nan) for L, v in KONTROL_SLOYA.items()]
        for razdel, sloj, v, pri, prin, prich, pust in spec:
            m = m_(v)
            rows.append(dict(h=h, period=per, razdel=razdel, sloj=sloj, ryad=v, m17=m, prirashchenie=np.nan if pri is None else pri, ot_g7d_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1),
                             m17_luchshej=b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1), prinyat=prin, prichina=prich, pust_na_gorizonte=pust))
    return rows


def znach(h, Pf, Pt) -> list:
    """Г14, Г14п и Г7д против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in ("G14", "G14p", "G7d"):
        c = f"f_{imya}"
        rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf, c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf, c, h, bez_2022=True)),
                 dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt, c, h, god=(2019, 2019)))]
    return rows


def kontrol_tabl(h, Pf, Pt) -> list:
    """KONTROL: М17 Г7д, слоя и контроля по срезам; выигрыши к Г7д; «выигрыша нет» по критерию К17."""
    rows = []
    for per in PERIODY:
        P = _srez(Pf, Pt, per)
        for L, k in KONTROL_SLOYA.items():
            g, a, c = (m17_per(P, f"f_{v}", per) for v in ("G7d", SLOI[L][1], k))
            rows.append(dict(h=h, period=per, sloj=SLOI[L][0], m17_g7d=g, m17_sloj=a, m17_kontrol=c, vyigrysh=g - a, vyigrysh_kontrol=g - c, vyigrysh_net="да" if ischez(g, c) else "нет"))
    return rows


def srabotal(h, Pf, Pt) -> list:
    """SRABOTAL: доля строк, где ряд отличается от Г7д больше чем на 1e-12, и средний множитель f/f_Г7д (по сработавшим и по всем строкам) — слои отдельно и Г14; по годам даты прогноза (год 0 — весь срез)."""
    rows = []
    for per, P in (("full", Pf), ("T2019", Pt[Pt["date"].dt.year == 2019])):
        for imya in ("G14_Og", "G14_Os", "G14_Lh", "G14"):
            r = P[f"f_{imya}"].to_numpy() / P["f_G7d"].to_numpy()
            d = pd.DataFrame(dict(god=P["date"].dt.year.to_numpy(), r=r, srab=np.abs(r - 1) > EPS))
            for god, x in [(0, d), *d.groupby("god")]:
                s = x[x["srab"]]
                rows.append(dict(h=h, period=per, ryad=imya, god=int(god), n_strok=len(x), n_srabotalo=len(s), dolya=len(s) / len(x), mnozhitel_srab=float(s["r"].mean()) if len(s) else np.nan, mnozhitel_vse=float(x["r"].mean())))
    return rows


def obshchie_skachki(istochniki: dict) -> pd.DataFrame:
    """OBSHCHIE_SKACHKI: по рядам h1 Г7д (`istochnik` → ряд): razdel «data» — даты общих скачков и число бумаг; «god» — число общих дат, число пар (бумага, день) и число бумагодней по годам."""
    rows = []
    for ist, H in istochniki.items():
        n = OS.chislo_bumag(PPS.skachki(H))
        o = n[n >= OS.POROG_BUMAG]
        rows += [dict(razdel="data", istochnik=ist, god=int(t.year), data=str(t.date()), chislo_bumag=int(k), chislo_obshchih=np.nan, chislo_skachkov_bumag=np.nan) for t, k in o.items()]
        for god, x in n.groupby(n.index.year):
            rows.append(dict(razdel="god", istochnik=ist, god=int(god), data=np.nan, chislo_bumag=np.nan, chislo_obshchih=int((x >= OS.POROG_BUMAG).sum()), chislo_skachkov_bumag=int(x.sum())))
    return pd.DataFrame(rows)


def parametry(h, Pf) -> list:
    """PARAMETRY (full 2017–2025): τ Ог и τ, v Лх на первую дату каждого месяца; множитель Ос и число известных строк по месяцам и ячейкам (слой отдельно; постоянен в месяце, проверено)."""
    P, rows = Pf[Pf["date"].dt.year.between(2017, 2025)], []
    P = P.assign(mes=P["date"].dt.strftime("%Y-%m"))
    first = P[P["date"] == P.groupby("mes")["date"].transform("min")].drop_duplicates("mes")
    for r in first.itertuples():
        for razdel, imya, val in (("tau_og", "tau_x", r.og_tau), ("tau_lh", "tau_v", r.lh_tau), ("lh_v", "v", r.lh_v)):
            if np.isfinite(val):
                rows.append(dict(razdel=razdel, h=h, mesyac=r.mes, imya=imya, znach=float(val), n=np.nan, n_strok_mes=np.nan))
    g = P[P["os_yach"] > 0].groupby(["mes", "os_yach"])
    if (g["os_m"].nunique() > 1).any():
        raise ValueError("множитель Ос меняется внутри месяца")
    rows += [dict(razdel="mnozhitel_Os", h=h, mesyac=k[0], imya=f"yach{int(k[1])}", znach=float(x["os_m"].iloc[0]), n=int(x["os_n"].max()), n_strok_mes=int(len(x))) for k, x in g]
    return rows


def vklad(h, Pf) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год): Г7д, слои отдельно, Г14; разность к Г7д."""
    v = POT.vklad(Pf, VKLAD_RYADY)
    v["ryad"] = v["ryad"].str[2:]
    g = v[v["ryad"] == "G7d"].set_index(["god", "mes"])["vklad"]
    v["razn_k_G7d"] = v["vklad"] - g.reindex(pd.MultiIndex.from_frame(v[["god", "mes"]])).to_numpy()
    return v.assign(h=h)[["h", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok", "razn_k_G7d"]]


def ryady(R: dict, g14p: str) -> dict:
    """Ряды Г14 и Г14п: full (все строки) и T2019 (год 2019) × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya, col in (("G14", "f_G14"), ("G14p", f"f_{g14p}")):
        for per in ("full", "T2019"):
            for h in GOR:
                P = R[per][h]["P"]
                out[f"{imya}_{per}_h{h}"] = T8._ryad(P[P["date"].dt.year == 2019] if per == "T2019" else P, col)
    return out


def ryady_2026(y: dict, g14p: str) -> dict:
    """Ряды Г14 и Г14п на пуле 2026 года: `*_Y2026_h*` — строки 2026 года; `*_pul2026_2017_2025_h*` — строки 2017–2025 на том же пуле."""
    out = {}
    for imya, col in (("G14", "f_G14"), ("G14p", f"f_{g14p}")):
        for h in GOR:
            P = y[h]["P"]
            out[f"{imya}_Y2026_h{h}"] = T8._ryad(P[P["date"].dt.year == 2026], col)
            out[f"{imya}_pul2026_2017_2025_h{h}"] = T8._ryad(P[P["date"].dt.year <= 2025], col)
    return out


def period_2026(R: dict, y: dict, g14p: str) -> tuple:
    """PERIOD_2026: Г7д, Г14, Г14п и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; цена урезания; SOSTAV_2026 — ряды пула."""
    ryady_ = (("G7d", "f_G7d"), ("G14", "f_G14"), ("G14p", f"f_{g14p}"), ("harj", "f_harj"), ("lgbm", "f_lgbm"), ("xgb", "f_xgb"))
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
    sost = pd.DataFrame([dict(h=h, n_ryadov=len(y[h]["cols"]), ryady=" ".join(c[2:] for c in y[h]["cols"]), cepochka=g14p) for h in GOR])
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
        vid = "основное" if r.pravilo == "G14" else ("контроль" if r.pravilo.endswith("_k") else "просмотр")
        rows.append(dict(nomer=len(rows) + 1, krug=14, pravilo=r.pravilo, vid=vid, period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def popytki_otkrytiya(tab: dict, reg_dir, g14p: str) -> tuple:
    """Попытки и открытия листа: варианты REZ (кроме Г7д — число уже в круге 13 — и алиаса Г14п), Г14п на пуле 2026 года (если не Г7д); срезы вне full и T2019 в счёте не участвуют."""
    r = tab["REZ"][~tab["REZ"]["pravilo"].isin(["G7d", "G14p"])]
    pom = r["pravilo"].map(KONTROLI).fillna(POMETKA).to_numpy()
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=pom))
    q = tab["PERIOD_2026"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"] == "G14p")] if g14p != "G7d" else q.iloc[0:0]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 14)
    p.insert(2, "kartochka", "K17")
    return p, otkrytiya(p, reg_dir)


def tablicy_vse(R: dict, komp: dict, reg_dir, istochniki: dict) -> tuple:
    """Таблицы и ряды круга 14 по результатам задач `krug14_g14.zadacha`; Г14п — Г7д с принятыми слоями (алиас `f_G14p` в панелях). PERIOD_2026, реестры — отдельно."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    rez_df = pd.DataFrame([x for h in GOR for x in rez(h, Pf[h], Pt[h], komp[h])])
    izm, ctl = izmenil(Pf), kontrol(rez_df)
    pr = prinyatie(rez_df, izm, ctl)
    g14p = imya_g14p(pr)
    for h in GOR:
        Pf[h]["f_G14p"], Pt[h]["f_G14p"] = Pf[h][f"f_{g14p}"], Pt[h][f"f_{g14p}"]
    rez_df = pd.DataFrame([x for h in GOR for x in rez(h, Pf[h], Pt[h], komp[h], VARIANTY + ("G14p",))])
    tab = {"REZ": rez_df, "SLOI": pd.DataFrame([x for h in GOR for x in sloi(h, Pf[h], Pt[h], komp[h], pr, izm)]), "ZNACH": pd.DataFrame(Z.s_holm([x for h in GOR for x in znach(h, Pf[h], Pt[h])])),
           "SRABOTAL": pd.DataFrame([x for h in GOR for x in srabotal(h, Pf[h], Pt[h])]), "OBSHCHIE_SKACHKI": obshchie_skachki(istochniki), "PARAMETRY": pd.DataFrame([x for h in GOR for x in parametry(h, Pf[h])]),
           "KONTROL": pd.DataFrame([x for h in GOR for x in kontrol_tabl(h, Pf[h], Pt[h])]), "VKLAD_GOD_MES": pd.concat([vklad(h, Pf[h]) for h in GOR], ignore_index=True)}
    return tab, ryady(R, g14p), dict(pr=pr, g14p=g14p, ctl=ctl, izm=izm)


def shest_chisel(out_t) -> str:
    """Шесть чисел Г14, Г14п и Г7д (цель / факт / отклонение / к Г7д / к лучшей / статус), без 2022 и планки 0–3 — из записанных `REZ.csv` и `ZNACH.csv`."""
    r, z, s = pd.read_csv(out_t / "REZ.csv"), pd.read_csv(out_t / "ZNACH.csv"), []
    for imya in ("G14", "G14p", "G7d"):
        g = r[r["pravilo"] == imya]
        s += [f"{imya}: Число        Цель   Факт     Откл.   К Г7д    К лучш.  Статус"]
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                cel = f"{x['cel']:.3f}" if x["cel"] == x["cel"] else "  —  "
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {x['ot_celi_pct'] if x['cel'] == x['cel'] else float('nan'):+6.1f} % {x['ot_g7d_pct']:+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
        f, t = g[g["period"] == "full"].set_index("h"), g[g["period"] == "T2019"].set_index("h")
        p = z[(z["pravilo"] == imya) & (z["period"] == "full")].set_index("h")
        p0 = all(f.loc[h, "ot_luchshej"] <= 0 and t.loc[h, "ot_luchshej"] <= 0 for h in GOR)
        p1 = all(f.loc[h, "m17"] <= PLANKI_1[h] for h in GOR)
        p2, p2h = all(p.loc[h, "p2"] < 0.01 for h in GOR), all(p.loc[h, "p2_holm3"] < 0.01 for h in GOR)
        p3 = sum(x["m17"] <= x["cel"] for per in (f, t) for _, x in per.iterrows())
        s.append(f"{imya}: планка 0 {'да' if p0 else 'нет'}; 1 {'да' if p1 else 'нет'}; 2 {'да' if p2 else 'нет'} (Холм 3: {'да' if p2h else 'нет'}); 3: {p3} из 6")
    return "\n".join(s)
