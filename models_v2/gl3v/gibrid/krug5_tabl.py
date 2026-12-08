"""Таблицы круга 5 (К08): REZ, SLOI (лестница, слои отдельно, принятие), ZNACH, MNOZHITELI_K, KONTROL_K2, VESA_P3, D1_ZADERZHKA, VKLAD_GOD_MES, реестры и ряды Г5 и Г5п."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metr, potolki as POT, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie

OUT_T = puti.REPO / "docs/plany/gibrid/krug_5"
POMETKA, POMETKA_P = "отбор по full и тесту 2019 на уровне семейств", "состав по правилу принятия (full и тест 2019)"
SPRAV = "справочно, не кандидат; " + POMETKA
SOSTAVY = {"G3_V2": (0, 0, 0), "G5_E": (1, 0, 0), "G5_U": (0, 1, 0), "G5_K": (0, 0, 1), "G5_EU": (1, 1, 0), "G5_EK": (1, 0, 1), "G5_UK": (0, 1, 1), "G5": (1, 1, 1)}  # (Э+, У, К)
KONTROLI = ("G3_V2_k2", "G5_k2")
VARIANTY = tuple(SOSTAVY) + KONTROLI + ("G5_V2k",)
SLOI = {"E": ("Э+", "G5_E"), "U": ("У", "G5_U"), "K": ("К", "G5_K")}
LESTNICA = (("G3_V2", "G3_V2"), ("+E", "G5_E"), ("+U", "G5_EU"), ("+K", "G5"))
KONTROL_PARY = (("K_na_G3V2", "G3_V2", "G5_K", "G3_V2_k2"), ("K_v_G5", "G5_EU", "G5", "G5_k2"))  # (имя, база, со слоем К, контроль)
PLANKI_1 = {1: 0.300, 5: 0.600, 22: 0.700}


def _srez(Pf, Pt, per):
    return Pt if per == "T2019" else Pf


def rez(h, Pf, Pt, komp, varianty=VARIANTY) -> list:
    """Строки REZ: вариант × срез; к цели, к Г3В2, к лучшей базовой компоненте среза."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G3_V2", per)
        for imya in varianty:
            m = m17_per(P, f"f_{imya}", per)
            rows.append(dict(h=h, period=per, pravilo=imya, m17=m, cel=cel, ot_celi=m - cel, ot_celi_pct=100 * (m / cel - 1), m17_g3v2=g, ot_g3v2=m - g, ot_g3v2_pct=100 * (m / g - 1),
                             luchshaya=b["komponenta"], m17_luchshej=b["m17"], ot_luchshej=m - b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1)))
    return rows


def prinyatie(rez_df: pd.DataFrame) -> dict:
    """Правило принятия К08: слой (отдельно поверх Г3В2) ниже на full на трёх горизонтах и не выше на тесте 2019 на трёх; для К — контроль к2 без выигрыша на full на трёх."""
    def m(v, h, per):
        return float(rez_df[(rez_df["pravilo"] == v) & (rez_df["h"] == h) & (rez_df["period"] == per)]["m17"].iloc[0])
    out = {}
    for L, (_, v) in SLOI.items():
        a = all(m(v, h, "full") < m("G3_V2", h, "full") for h in GOR)
        b = all(m(v, h, "T2019") <= m("G3_V2", h, "T2019") + 1e-12 for h in GOR)
        c = True if L != "K" else all(m("G3_V2_k2", h, "full") >= m("G3_V2", h, "full") for h in GOR)
        out[L] = dict(prinyat=bool(a and b and c), full_nizhe=bool(a), t2019_ne_vyshe=bool(b), kontrol_bez_vyigrysha=bool(c))
    return out


def imya_g5p(pr: dict) -> str:
    """Имя варианта Г5п — цепочка из принятых слоёв (Э+, У, К); ни одного — Г3В2."""
    s = tuple(int(pr[L]["prinyat"]) for L in ("E", "U", "K"))
    return next(k for k, v in SOSTAVY.items() if v == s)


def sloi(h, Pf, Pt, komp, pr) -> list:
    """Лестница Г3В2 → Э+ → У → К (приращение к предыдущей ступени), слои отдельно поверх Г3В2 (приращение к Г3В2, отметка принятия), вариант порядка (к Г5)."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g, m_ = m17_per(P, "f_G3_V2", per), lambda v: m17_per(P, f"f_{v}", per)  # noqa: E731
        spec = [("lestnitsa", s, v, None if i == 0 else m_(v) - m_(LESTNICA[i - 1][1]), "—") for i, (s, v) in enumerate(LESTNICA)]
        spec += [("otdelno", s, v, m_(v) - g, ("принят" if pr[L]["prinyat"] else "не принят")) for L, (s, v) in SLOI.items()]
        spec += [("poryadok", "V2_na_komponentah", "G5_V2k", m_("G5_V2k") - m_("G5"), "—")]
        for razdel, sloj, v, pri, prin in spec:
            m = m_(v)
            rows.append(dict(h=h, period=per, razdel=razdel, sloj=sloj, ryad=v, m17=m, prirashchenie=np.nan if pri is None else pri, ot_g3v2_pct=100 * (m / g - 1), cel=cel,
                             ot_celi_pct=100 * (m / cel - 1), m17_luchshej=b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1), prinyat=prin))
    return rows


def znach(h, Pf, Pt) -> list:
    """Г5, Г5п и Г3В2 против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in ("G5", "G5p", "G3_V2"):
        c = f"f_{imya}"
        rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf, c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf, c, h, bez_2022=True)),
                 dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt, c, h, god=(2019, 2019)))]
    return rows


def mnozhiteli_k(h, Pf) -> pd.DataFrame:
    """Множители К цепочки Г5 по месяцам (full): день недели (первый) и событие (второй; без события не считается); число строк события по годам даты цели."""
    d = Pf.assign(mesyac=Pf["date"].dt.strftime("%Y-%m"), god=Pf["tp"].dt.year)
    rows = []
    for vid, g, m, n in (("dow", "k_g_dow", "k_m1", "k_n1"), ("sobytie", "k_g_sob", "k_m2", "k_n2")):
        x = d[d[g] > 0]
        for (gr, mes), y in x.groupby([g, "mesyac"]):
            rows.append(dict(h=h, razdel="mnozhitel", vid=vid, gruppa=int(gr), srez=mes, n_strok=len(y), n_izvestnyh=int(y[n].max()), mnozhitel_sred=float(y[m].mean()), mnozhitel_posl=float(y.sort_values("date")[m].iloc[-1])))
        for (gr, god), y in x.groupby([g, "god"]):
            rows.append(dict(h=h, razdel="stroki_po_godam", vid=vid, gruppa=int(gr), srez=str(god), n_strok=len(y), n_izvestnyh=np.nan, mnozhitel_sred=np.nan, mnozhitel_posl=np.nan))
    return pd.DataFrame(rows)


def kontrol_k2(h, Pf, Pt) -> list:
    """Контроль к2: К с календарными признаками, сдвинутыми на 3 торговых дня, против базы без К; выигрыш настоящего К и контроля; p по DM (К и контроль против базы)."""
    rows = []
    for per in PERIODY:
        P, god = _srez(Pf, Pt, per), ((2019, 2019) if per == "T2019" else (2017, 2025))
        Q = P[P["date"].dt.year != 2022] if per == "full_bez2022" else P
        for nm, baza, k, ctl in KONTROL_PARY:
            m = {x: m17_per(P, f"f_{v}", per) for x, v in (("baza", baza), ("k", k), ("k2", ctl))}
            p = {x: Z.dm(metr.d_t(Q, f"f_{v}", f"f_{baza}", god).to_numpy(), h)["p2"] for x, v in (("k", k), ("k2", ctl))}
            rows.append(dict(h=h, period=per, sloj=nm, baza=baza, m17_baza=m["baza"], m17_k=m["k"], m17_k2=m["k2"], vyigrysh_k=m["baza"] - m["k"], vyigrysh_k2=m["baza"] - m["k2"],
                             vyigrysh_ischez=bool(m["baza"] - m["k2"] <= 0.0), p2_k_k_baze=p["k"], p2_k2_k_baze=p["k2"], sdvig_torg_dnej=3))
    return rows


def vesa_p3(R) -> pd.DataFrame:
    """Сумма весов P3 во времени (по первым дням месяцев): full и история теста 2019, три горизонта."""
    return pd.concat([R[per][h]["vesa"].assign(h=h, period=per) for per in ("full", "T2019") for h in GOR], ignore_index=True)[["h", "period", "mesyac", "izvestnyh_dat", "summa", "w_max", "n_nenulevyh"]]


def vklad(h, Pf) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год): Г3В2, слои отдельно и Г5; разность к Г3В2."""
    v = POT.vklad(Pf, ["f_G3_V2", "f_G5_E", "f_G5_U", "f_G5_K", "f_G5"])
    v["ryad"] = v["ryad"].str[2:]
    g = v[v["ryad"] == "G3_V2"].set_index(["god", "mes"])["vklad"]
    v["razn_k_G3V2"] = v["vklad"] - g.reindex(pd.MultiIndex.from_frame(v[["god", "mes"]])).to_numpy()
    return v.assign(h=h)[["h", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok", "razn_k_G3V2"]]


def d1_tablica(d1: pd.DataFrame, rez_df: pd.DataFrame) -> pd.DataFrame:
    """D1_ZADERZHKA (справочно): М17 Г3В2 при задержке известности дивидендного решения на 0…3 торговых дня (full; h1, h5); разность к задержке 0 и к Г3В2 таблицы REZ."""
    d = d1.sort_values(["h", "zaderzhka"]).reset_index(drop=True)
    s0 = d[d["zaderzhka"] == 0].set_index("h")["m17"]
    g = rez_df[(rez_df["pravilo"] == "G3_V2") & (rez_df["period"] == "full")].set_index("h")["m17"]
    return d.assign(razn_k_s0=d["m17"] - d["h"].map(s0), razn_k_s0_pct=100 * (d["m17"] / d["h"].map(s0) - 1), m17_g3v2_rez=d["h"].map(g), pometka=SPRAV + "; чувствительность к задержке")


def popytki(rez_df: pd.DataFrame, d1: pd.DataFrame) -> pd.DataFrame:
    """Попытки листа: варианты REZ (кроме повтора Г3В2 и алиаса Г5п — их числа уже учтены), D1 с задержкой 1…3 дня (full, справочно); контроль — со своей меткой."""
    r = rez_df[~rez_df["pravilo"].isin(["G3_V2", "G5p"])]
    pom = np.where(r["pravilo"].isin(KONTROLI), POMETKA + "; контроль к2", POMETKA)
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=pom))
    x = d1[d1["zaderzhka"] > 0]
    b = pd.DataFrame(dict(pravilo="D1_zaderzhka_" + x["zaderzhka"].astype(str).to_numpy() + "d", gorizont=x["h"].to_numpy(), period="full", m17=x["m17"].to_numpy(), pometka=SPRAV + "; чувствительность к задержке"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 5)
    p.insert(2, "kartochka", "K08")
    return p


def otkrytiya(pop: pd.DataFrame, reg_dir) -> pd.DataFrame:
    """Нарастающий счёт открытий листа с итога круга 1 (как лист круга 4): пара «правило × срез» — full и T2019, число — пара × горизонт; прочие срезы не считаются."""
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
        vid = "основное" if r.pravilo == "G5" else ("справочно" if r.pometka.startswith("справочно") else ("контроль" if "контроль" in r.pometka else "просмотр"))
        rows.append(dict(nomer=len(rows) + 1, krug=5, pravilo=r.pravilo, vid=vid, period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def ryady(R: dict, g5p: str) -> dict:
    """Ряды Г5 и Г5п: full (все строки) и T2019 (год 2019) × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya, col in (("G5", "f_G5"), ("G5p", f"f_{g5p}")):
        for per in ("full", "T2019"):
            for h in GOR:
                P = R[per][h]["P"]
                P = P[P["date"].dt.year == 2019] if per == "T2019" else P
                d = P[["ticker", "date", "tp"]].assign(f=P[col].to_numpy(), rv=P["rv"].to_numpy())
                d["loss"] = metr.qlike(d["f"], d["rv"])
                out[f"{imya}_{per}_h{h}"] = d.reset_index(drop=True)
    return out


def tablicy_vse(R: dict, komp: dict, reg_dir) -> tuple:
    """Все таблицы и ряды круга 5 по результатам задач `krug5_g5.zadacha`; Г5п — цепочка принятых слоёв (алиас `f_G5p` в панелях)."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    rez_df = pd.DataFrame([x for h in GOR for x in rez(h, Pf[h], Pt[h], komp[h])])
    pr = prinyatie(rez_df)
    g5p = imya_g5p(pr)
    for h in GOR:
        Pf[h]["f_G5p"], Pt[h]["f_G5p"] = Pf[h][f"f_{g5p}"], Pt[h][f"f_{g5p}"]
    rez_df = pd.DataFrame([x for h in GOR for x in rez(h, Pf[h], Pt[h], komp[h], VARIANTY + ("G5p",))])
    d1 = d1_tablica(R["d1"], rez_df)
    pop = popytki(rez_df, R["d1"])
    tab = {"REZ": rez_df, "SLOI": pd.DataFrame([x for h in GOR for x in sloi(h, Pf[h], Pt[h], komp[h], pr)]),
           "ZNACH": pd.DataFrame(Z.s_holm([x for h in GOR for x in znach(h, Pf[h], Pt[h])])), "MNOZHITELI_K": pd.concat([mnozhiteli_k(h, Pf[h]) for h in GOR], ignore_index=True),
           "KONTROL_K2": pd.DataFrame([x for h in GOR for x in kontrol_k2(h, Pf[h], Pt[h])]), "VESA_P3": vesa_p3(R), "D1_ZADERZHKA": d1,
           "VKLAD_GOD_MES": pd.concat([vklad(h, Pf[h]) for h in GOR]), "POPYTKI_k5": pop, "OTKRYTIYA_k5": otkrytiya(pop, reg_dir)}
    return {k: v.reset_index(drop=True) for k, v in tab.items()}, ryady(R, g5p)


def _status(x) -> str:
    return ("взята" if x["m17"] <= x["cel"] else "не взята") if x["cel"] == x["cel"] else "цели нет"


def shest_chisel(out_t) -> str:
    """Шесть чисел Г5 и Г5п (цель / факт / отклонение / Г3В2 / лучшая компонента / статус) и без 2022; планки 0–3 — из записанных `REZ.csv` и `ZNACH.csv`."""
    r, z, s = pd.read_csv(out_t / "REZ.csv"), pd.read_csv(out_t / "ZNACH.csv"), []
    for imya in ("G5", "G5p"):
        g = r[r["pravilo"] == imya]
        s += [f"{imya}: Число        Цель   Факт     Откл.   К Г3В2   К лучш.  Статус"]
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                cel = f"{x['cel']:.3f}" if x["cel"] == x["cel"] else "  —  "
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {x['ot_celi_pct'] if x['cel'] == x['cel'] else float('nan'):+6.1f} % {x['ot_g3v2_pct']:+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
        f, t = g[g["period"] == "full"].set_index("h"), g[g["period"] == "T2019"].set_index("h")
        p = z[(z["pravilo"] == imya) & (z["period"] == "full")].set_index("h")
        p0 = all(f.loc[h, "ot_luchshej"] <= 0 and t.loc[h, "ot_luchshej"] <= 0 for h in GOR)
        p1 = all(f.loc[h, "m17"] <= PLANKI_1[h] for h in GOR)
        p2, p2h = all(p.loc[h, "p2"] < 0.01 for h in GOR), all(p.loc[h, "p2_holm3"] < 0.01 for h in GOR)
        p3 = sum(x["m17"] <= x["cel"] for per in (f, t) for _, x in per.iterrows())
        s.append(f"{imya}: планка 0 {'да' if p0 else 'нет'}; 1 {'да' if p1 else 'нет'}; 2 {'да' if p2 else 'нет'} (Холм 3: {'да' if p2h else 'нет'}); 3: {p3} из 6")
    return "\n".join(s)
