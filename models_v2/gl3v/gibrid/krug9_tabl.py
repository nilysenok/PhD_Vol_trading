"""Таблицы круга 9 (К12): REZ, SLOI (каждый вариант поверх Г7п, принятие с причиной), ZNACH, MNOZHITELI, KONTROL, VKLAD_GOD_MES, PERIOD_2026, SOSTAV_2026, реестры и ряды Г9 и Г9п."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug8_tabl as T8, metr, potolki as POT, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import PLANKI_1, SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_9"
POMETKA = T8.POMETKA
IMENA = {"Lp": "G9", "Lb": "G9_Lb", "Lplus": "G9_Lplus"}
OSN = tuple(IMENA.values())  # порядок предпочтения при принятии: Лп, Лб, Л+ (чтение Ч5)
NAZV = {"G9": "Лп", "G9_Lb": "Лб", "G9_Lplus": "Л+"}
VARIANTY = ("G7p",) + OSN + tuple(f"{v}_k" for v in OSN)
OKNA = (("2022_yan_fev", "2022-01-01", "2022-02-28"), ("2020_fev_mar", "2020-02-01", "2020-03-31"), ("2025_god", "2025-01-01", "2025-12-31"))
EPS = 1e-12


def _m(rez_df, v, h, per) -> float:
    return float(rez_df[(rez_df["pravilo"] == v) & (rez_df["h"] == h) & (rez_df["period"] == per)]["m17"].iloc[0])


def kontrol(rez_df: pd.DataFrame) -> dict:
    """Контроль (к2) на full по вариантам и горизонтам: выигрыш варианта и контроля к Г7п (плюс — ниже Г7п); «исчез» — М17 контроля не ниже М17 Г7п."""
    return {v: {h: dict(vyigrysh=_m(rez_df, "G7p", h, "full") - _m(rez_df, v, h, "full"), vyigrysh_kontrol=_m(rez_df, "G7p", h, "full") - _m(rez_df, f"{v}_k", h, "full"),
                        ischez=bool(_m(rez_df, f"{v}_k", h, "full") >= _m(rez_df, "G7p", h, "full"))) for h in GOR} for v in OSN}


def prinyatie(rez_df: pd.DataFrame, ctl: dict) -> dict:
    """Правило К12: вариант (поверх Г7п) строго ниже на full на трёх горизонтах, не выше на т2019 на трёх (допуск 1e-12) и контроль выигрыша не даёт (на трёх горизонтах `ischez`); причина — словами."""
    out = {}
    for v in OSN:
        g = {(h, p): _m(rez_df, "G7p", h, p) for h in GOR for p in ("full", "T2019")}
        full_ne = [h for h in GOR if not _m(rez_df, v, h, "full") < g[(h, "full")]]
        t19_vyshe = [(h, _m(rez_df, v, h, "T2019") - g[(h, "T2019")]) for h in GOR if _m(rez_df, v, h, "T2019") > g[(h, "T2019")] + EPS]
        kon_ne = [h for h in GOR if not ctl[v][h]["ischez"]]
        pr = []
        if full_ne:
            pr.append("на full не ниже Г7п: h" + ", h".join(map(str, full_ne)))
        if t19_vyshe:
            pr.append("на т2019 выше Г7п: " + ", ".join(f"h{h} ({d:+.5f})" for h, d in t19_vyshe))
        if kon_ne:
            pr.append("контроль дал выигрыш: h" + ", h".join(map(str, kon_ne)))
        out[v] = dict(prinyat=not pr, full_nizhe=not full_ne, t2019_ne_vyshe=not t19_vyshe, kontrol_bez_vyigrysha=not kon_ne, prichina="; ".join(pr) if pr else "ниже на full на трёх горизонтах, т2019 не выше, контроль без выигрыша")
    return out


def imya_g9p(pr: dict) -> str:
    """Имя варианта Г9п: первый принятый в порядке Лп, Лб, Л+ (при нескольких принятых — Лп); ни одного — Г7п."""
    return next((v for v in OSN if pr[v]["prinyat"]), "G7p")


def sloi(h, Pf, Pt, komp, pr) -> list:
    """Варианты отдельно поверх Г7п (приращение М17; минус — вариант помогает), принятие с причиной; контроль каждого — справочно."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G7p", per)
        for v, razdel in [("G7p", "osnova")] + [(v, "otdelno") for v in OSN] + [(f"{v}_k", "kontrol") for v in OSN]:
            m = m17_per(P, f"f_{v}", per)
            prin = pr[v]["prinyat"] if razdel == "otdelno" else None
            rows.append(dict(h=h, period=per, razdel=razdel, ryad=v, m17=m, prirashchenie=m - g, ot_g7p_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1), m17_luchshej=b["m17"],
                             ot_luchshej_pct=100 * (m / b["m17"] - 1), prinyat="—" if prin is None else ("принят" if prin else "не принят"), prichina=pr[v]["prichina"] if razdel == "otdelno" else "—"))
    return rows


def znach(h, Pf, Pt) -> list:
    """Г9, Г9п и Г7п против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in ("G9", "G9p", "G7p"):
        c = f"f_{imya}"
        rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf, c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf, c, h, bez_2022=True)),
                 dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt, c, h, god=(2019, 2019)))]
    return rows


def kontrol_tabl(h, Pf, Pt) -> list:
    """KONTROL: М17 Г7п, варианта и контроля (сдвиг 250 дат) по срезам; выигрыши к Г7п; «выигрыш исчез»."""
    rows = []
    for per in PERIODY:
        P = _srez(Pf, Pt, per)
        g = m17_per(P, "f_G7p", per)
        for v in OSN:
            a, k = m17_per(P, f"f_{v}", per), m17_per(P, f"f_{v}_k", per)
            rows.append(dict(h=h, period=per, variant=v, m17_g7p=g, m17_variant=a, m17_kontrol=k, vyigrysh=g - a, vyigrysh_kontrol=g - k, vyigrysh_ischez="да" if k >= g else "нет"))
    return rows


def mnozhiteli(h, Pf) -> pd.DataFrame:
    """Множитель по месяцам (full) и окнам (январь–февраль 2022, февраль–март 2020, 2025 год): среднее по датам (по бумагам внутри даты — среднее), минимум и максимум по строкам; σ², σ̄² Лп (общие для Лп и Л+); выигрыш в потере (Г7п − вариант, среднее по бумагам)."""
    P = Pf[Pf["date"].dt.year.between(2017, 2025)]
    grupp = [("mesyac", str(k), g) for k, g in P.groupby(P["date"].dt.strftime("%Y-%m"))] + [("okno", k, P[(P["date"] >= a) & (P["date"] <= b)]) for k, a, b in OKNA]
    rows = []
    for v in OSN:
        for razdel, metka, g in grupp:
            d = g.groupby("date")[f"m_{v}"].mean()
            rows.append(dict(h=h, variant=v, razdel=razdel, metka=metka, n_dat=len(d), m_sred=d.mean(), m_min=g[f"m_{v}"].min(), m_max=g[f"m_{v}"].max(),
                             s2_sred=g.groupby("date")["l_s2"].first().mean() if v != "G9_Lb" else np.nan, sb2_sred=g.groupby("date")["l_sb2"].first().mean() if v != "G9_Lb" else np.nan, dQ=T8._dq(g, v)))
    return pd.DataFrame(rows)


def vklad(h, Pf) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год): Г7п и три варианта; разность к Г7п."""
    v = POT.vklad(Pf, ["f_G7p", *[f"f_{x}" for x in OSN]])
    v["ryad"] = v["ryad"].str[2:]
    g = v[v["ryad"] == "G7p"].set_index(["god", "mes"])["vklad"]
    v["razn_k_G7p"] = v["vklad"] - g.reindex(pd.MultiIndex.from_frame(v[["god", "mes"]])).to_numpy()
    return v.assign(h=h)[["h", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok", "razn_k_G7p"]]


def ryady(R: dict, g9p: str) -> dict:
    """Ряды Г9 и Г9п: full (все строки) и T2019 (год 2019) × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya, col in (("G9", "f_G9"), ("G9p", f"f_{g9p}")):
        for per in ("full", "T2019"):
            for h in GOR:
                P = R[per][h]["P"]
                out[f"{imya}_{per}_h{h}"] = T8._ryad(P[P["date"].dt.year == 2019] if per == "T2019" else P, col)
    return out


def ryady_2026(y: dict, g9p: str) -> dict:
    """Ряды Г9, Г9п и Г7п на урезанном пуле 2026 года: `*_Y2026_h*` — строки 2026 года; `*_pul2026_2017_2025_h*` — строки 2017–2025 на том же пуле (для проверки цены урезания)."""
    out = {}
    for imya, col in (("G9", "f_G9"), ("G9p", f"f_{g9p}"), ("G7p", "f_G7p")):
        for h in GOR:
            P = y[h]["P"]
            if imya != "G7p":
                out[f"{imya}_Y2026_h{h}"] = T8._ryad(P[P["date"].dt.year == 2026], col)
            out[f"{imya}_pul2026_2017_2025_h{h}"] = T8._ryad(P[P["date"].dt.year <= 2025], col)
    return out


def period_2026(R: dict, y: dict, g9p: str) -> tuple:
    """PERIOD_2026: Г7п, Г9, Г9п и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; цена урезания; SOSTAV_2026 — ряды пула."""
    ryady_ = (("G7p", "f_G7p"), ("G9", "f_G9"), ("G9p", f"f_{g9p}"), ("harj", "f_harj"), ("lgbm", "f_lgbm"), ("xgb", "f_xgb"))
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
    sost = pd.DataFrame([dict(h=h, n_ryadov=len(y[h]["cols"]), ryady=" ".join(c[2:] for c in y[h]["cols"]), cepochka=g9p) for h in GOR])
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
        vid = "основное" if r.pravilo == "G9" else ("контроль" if r.pravilo.endswith("_k") else "просмотр")
        rows.append(dict(nomer=len(rows) + 1, krug=9, pravilo=r.pravilo, vid=vid, period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def popytki_otkrytiya(tab: dict, reg_dir, g9p: str) -> tuple:
    """Попытки и открытия листа: варианты REZ (кроме Г7п — число уже в круге 7 — и алиаса Г9п), Г9п на урезанном пуле 2026 года (если не Г7п); срезы вне full и T2019 в счёте не участвуют."""
    r = tab["REZ"][~tab["REZ"]["pravilo"].isin(["G7p", "G9p"])]
    pom = np.where(r["pravilo"].str.endswith("_k"), "контроль (к2): множитель сдвинут на 250 дат", POMETKA)
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=pom))
    q = tab["PERIOD_2026"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"] == "G9p")] if g9p != "G7p" else q.iloc[0:0]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; урезанный пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 9)
    p.insert(2, "kartochka", "K12")
    return p, otkrytiya(p, reg_dir)


def tablicy_vse(R: dict, komp: dict, reg_dir) -> tuple:
    """Таблицы и ряды круга 9 по результатам задач `krug9_g9.zadacha`; Г9п — принятый вариант (алиас `f_G9p` в панелях). PERIOD_2026, реестры — отдельно (нужны ряды 2026 года)."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    rez_df = pd.DataFrame([x for h in GOR for x in T8.rez(h, Pf[h], Pt[h], komp[h], VARIANTY)])
    ctl = kontrol(rez_df)
    pr = prinyatie(rez_df, ctl)
    g9p = imya_g9p(pr)
    for h in GOR:
        Pf[h]["f_G9p"], Pt[h]["f_G9p"] = Pf[h][f"f_{g9p}"], Pt[h][f"f_{g9p}"]
    rez_df = pd.DataFrame([x for h in GOR for x in T8.rez(h, Pf[h], Pt[h], komp[h], VARIANTY + ("G9p",))])
    tab = {"REZ": rez_df, "SLOI": pd.DataFrame([x for h in GOR for x in sloi(h, Pf[h], Pt[h], komp[h], pr)]), "ZNACH": pd.DataFrame(Z.s_holm([x for h in GOR for x in znach(h, Pf[h], Pt[h])])),
           "MNOZHITELI": pd.concat([mnozhiteli(h, Pf[h]) for h in GOR], ignore_index=True), "KONTROL": pd.DataFrame([x for h in GOR for x in kontrol_tabl(h, Pf[h], Pt[h])]),
           "VKLAD_GOD_MES": pd.concat([vklad(h, Pf[h]) for h in GOR], ignore_index=True)}
    return tab, ryady(R, g9p), dict(pr=pr, g9p=g9p, ctl=ctl)


def shest_chisel(out_t) -> str:
    """Шесть чисел Г9, Г9п и Г7п (цель / факт / отклонение / к Г7п / к лучшей / статус), без 2022 и планки 0–3 — из записанных `REZ.csv` и `ZNACH.csv`."""
    r, z, s = pd.read_csv(out_t / "REZ.csv"), pd.read_csv(out_t / "ZNACH.csv"), []
    for imya in ("G9", "G9p", "G7p"):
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
