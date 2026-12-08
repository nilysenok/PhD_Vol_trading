"""Таблицы круга 6 (К09): REZ, SLOI (лестница, слои отдельно, принятие), ZNACH, GEP_VYHODNOJ, MNOZHITELI, KONTROL_KU, VKLAD_GOD_MES, реестры и ряды Г6 и Г6п."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metr, potolki as POT, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie

OUT_T = puti.REPO / "docs/plany/gibrid/krug_6"
POMETKA, POMETKA_P = "отбор по full и тесту 2019 на уровне семейств", "состав по правилу принятия (full и тест 2019)"
SOSTAVY = {"G5p": (0, 0, 0), "G6_DV": (1, 0, 0), "G6_V3": (0, 1, 0), "G6_KU": (0, 0, 1), "G6_DV_V3": (1, 1, 0), "G6_DV_KU": (1, 0, 1), "G6_V3_KU": (0, 1, 1), "G6": (1, 1, 1)}  # (ДВ, В3, Ку)
KONTROLI = ("G5p_KU_k", "G6_k")
VARIANTY = tuple(SOSTAVY) + KONTROLI
SLOI = {"DV": ("ДВ", "G6_DV"), "V3": ("В3", "G6_V3"), "KU": ("Ку", "G6_KU")}
LESTNICA = (("G5p", "G5p"), ("+DV", "G6_DV"), ("+V3", "G6_DV_V3"), ("+KU", "G6"))
KONTROL_PARY = (("KU_na_G5p", "G5p", "G6_KU", "G5p_KU_k"), ("KU_v_G6", "G6_DV_V3", "G6", "G6_k"))  # (имя, база, со слоем Ку, контроль)
PLANKI_1 = {1: 0.300, 5: 0.600, 22: 0.700}
EPS_PUSTOJ = 1e-12


def _srez(Pf, Pt, per):
    return Pt if per == "T2019" else Pf


def rez(h, Pf, Pt, komp, varianty=VARIANTY) -> list:
    """Строки REZ: вариант × срез; к цели, к Г5п, к лучшей базовой компоненте среза."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G5p", per)
        for imya in varianty:
            m = m17_per(P, f"f_{imya}", per)
            rows.append(dict(h=h, period=per, pravilo=imya, m17=m, cel=cel, ot_celi=m - cel, ot_celi_pct=100 * (m / cel - 1), m17_g5p=g, ot_g5p=m - g, ot_g5p_pct=100 * (m / g - 1),
                             luchshaya=b["komponenta"], m17_luchshej=b["m17"], ot_luchshej=m - b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1)))
    return rows


def izmenil(Pf) -> dict:
    """Слой отдельно поверх Г5п не пуст на full этого горизонта: ряд отличается от Г5п больше чем на 1e-12 (относительно)."""
    return {L: bool(np.abs(Pf[f"f_{v}"].to_numpy() / Pf["f_G5p"].to_numpy() - 1).max() > EPS_PUSTOJ) for L, (_, v) in SLOI.items()}


def prinyatie(rez_df: pd.DataFrame, izm: dict) -> dict:
    """Правило К09: слой (отдельно поверх Г5п) ниже на full на всех горизонтах, где он не пуст (`izm[(L, h)]`), и не выше на тесте 2019 (допуск 1e-12); для Ку — контроль без выигрыша на full на трёх."""
    def m(v, h, per):
        return float(rez_df[(rez_df["pravilo"] == v) & (rez_df["h"] == h) & (rez_df["period"] == per)]["m17"].iloc[0])
    out = {}
    for L, (_, v) in SLOI.items():
        hs = [h for h in GOR if izm[(L, h)]]
        a = bool(hs) and all(m(v, h, "full") < m("G5p", h, "full") for h in hs)
        b = all(m(v, h, "T2019") <= m("G5p", h, "T2019") + 1e-12 for h in GOR)
        c = True if L != "KU" else all(m("G5p_KU_k", h, "full") >= m("G5p", h, "full") for h in GOR)
        out[L] = dict(prinyat=bool(a and b and c), full_nizhe=bool(a), t2019_ne_vyshe=bool(b), kontrol_bez_vyigrysha=bool(c), ne_pust_na=hs)
    return out


def imya_g6p(pr: dict) -> str:
    """Имя варианта Г6п — цепочка из принятых слоёв (ДВ, В3, Ку); ни одного — Г5п."""
    s = tuple(int(pr[L]["prinyat"]) for L in ("DV", "V3", "KU"))
    return next(k for k, v in SOSTAVY.items() if v == s)


def sloi(h, Pf, Pt, komp, pr, izm) -> list:
    """Лестница Г5п → ДВ → В3 → Ку (приращение к предыдущей ступени); слои отдельно поверх Г5п (приращение к Г5п, пустота, принятие)."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g, m_ = m17_per(P, "f_G5p", per), lambda v: m17_per(P, f"f_{v}", per)  # noqa: E731
        spec = [("lestnitsa", s, v, None if i == 0 else m_(v) - m_(LESTNICA[i - 1][1]), "—", "—") for i, (s, v) in enumerate(LESTNICA)]
        spec += [("otdelno", s, v, m_(v) - g, ("принят" if pr[L]["prinyat"] else "не принят"), ("нет" if izm[(L, h)] else "да")) for L, (s, v) in SLOI.items()]
        for razdel, sloj, v, pri, prin, pust in spec:
            m = m_(v)
            rows.append(dict(h=h, period=per, razdel=razdel, sloj=sloj, ryad=v, m17=m, prirashchenie=np.nan if pri is None else pri, ot_g5p_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1),
                             m17_luchshej=b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1), prinyat=prin, pust_na_full=pust))
    return rows


def znach(h, Pf, Pt) -> list:
    """Г6, Г6п и Г5п против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in ("G6", "G6p", "G5p"):
        c = f"f_{imya}"
        rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf, c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf, c, h, bez_2022=True)),
                 dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt, c, h, god=(2019, 2019)))]
    return rows


def gep(h, Pf, Pt) -> pd.DataFrame:
    """Справочно: строки «гэп в выходную сессию» — счёт по ячейкам и строки ДВ с потерей до (Г5п) и после (ДВ поверх Г5п); М17 до и после по срезу."""
    rows = []
    for per in ("full", "T2019"):
        P = _srez(Pf, Pt, per)
        Q = P[P["date"].dt.year == 2019] if per == "T2019" else P
        gap, vd, vt = Q["div_s_gap_tp"] == 1, Q["vyh_d"] == 1, Q["vyh_tp"] == 1
        dv = gap & (vd | vt)
        L0, L1 = metr.qlike(Q["f_G5p"], Q["rv"]), metr.qlike(Q["f_G6_DV"], Q["rv"])
        a, b = m17_per(P, "f_G5p", per), m17_per(P, "f_G6_DV", per)
        rows.append(dict(razdel="schet", h=h, period=per, n_strok=len(Q), n_vyhodnyh=int((vd | vt).sum()), n_gap=int(gap.sum()), n_gap_cel_vyhodnaya=int((gap & vt).sum()),
                         n_gap_data_vyhodnaya_cel_budni=int((gap & vd & ~vt).sum()), n_gap_dv=int(dv.sum()), m17_g5p=a, m17_dv=b, razn_m17=b - a,
                         poterya_dv_do=float(L0[dv].mean()) if dv.any() else np.nan, poterya_dv_posle=float(L1[dv].mean()) if dv.any() else np.nan))
        for r in Q[dv].itertuples():
            rows.append(dict(razdel="stroka", h=h, period=per, ticker=r.ticker, date=r.date.strftime("%Y-%m-%d"), tp=r.tp.strftime("%Y-%m-%d"), vyh_d=int(r.vyh_d), vyh_tp=int(r.vyh_tp), g2=r.div_s_g2,
                             rv=r.rv, f_do=r.f_G5p, f_posle=r.f_G6_DV, poterya_do=float(metr.qlike(r.f_G5p, r.rv)), poterya_posle=float(metr.qlike(r.f_G6_DV, r.rv))))
    return pd.DataFrame(rows)


def mnozhiteli(h, Pf) -> pd.DataFrame:
    """Множители цепочки Г6 по месяцам (full): ячейки В3 (код ячейки; множитель бумаги и общий) и группы дня недели Ку (множитель, число строк группы в окне)."""
    d, rows = Pf.assign(mesyac=Pf["date"].dt.strftime("%Y-%m")), []
    for razdel, g, m, n, mo in (("v3", "v_kod", "v_m", None, "v_m_ob"), ("ku", "ku_g", "ku_m", "ku_n", None)):
        for (gr, mes), y in d[d[g] > 0].groupby([g, "mesyac"]):
            rows.append(dict(h=h, razdel=razdel, gruppa=int(gr), srez=mes, n_strok=len(y), n_izvestnyh=int(y[n].max()) if n else np.nan, mnozhitel_sred=float(y[m].mean()),
                             mnozhitel_posl=float(y.sort_values("date")[m].iloc[-1]), m_obshch_sred=float(y[mo].mean()) if mo else np.nan))
    return pd.DataFrame(rows)


def kontrol_ku(h, Pf, Pt) -> list:
    """Контроль Ку (метки дня недели переставлены): выигрыш настоящего Ку и контроля к базе, p по DM (Ку и контроль против базы)."""
    rows = []
    for per in PERIODY:
        P, god = _srez(Pf, Pt, per), ((2019, 2019) if per == "T2019" else (2017, 2025))
        Q = P[P["date"].dt.year != 2022] if per == "full_bez2022" else P
        for nm, baza, k, ctl in KONTROL_PARY:
            m = {x: m17_per(P, f"f_{v}", per) for x, v in (("baza", baza), ("k", k), ("k2", ctl))}
            p = {x: Z.dm(metr.d_t(Q, f"f_{v}", f"f_{baza}", god).to_numpy(), h)["p2"] for x, v in (("k", k), ("k2", ctl))}
            rows.append(dict(h=h, period=per, sloj=nm, baza=baza, m17_baza=m["baza"], m17_ku=m["k"], m17_kontrol=m["k2"], vyigrysh_ku=m["baza"] - m["k"], vyigrysh_kontrol=m["baza"] - m["k2"],
                             vyigrysh_ischez=bool(m["baza"] - m["k2"] <= 0.0), p2_ku_k_baze=p["k"], p2_kontrol_k_baze=p["k2"], zerno=20261208))
    return rows


def vklad(h, Pf) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год): Г5п, слои отдельно, Г6; разность к Г5п."""
    v = POT.vklad(Pf, ["f_G5p", "f_G6_DV", "f_G6_V3", "f_G6_KU", "f_G6"])
    v["ryad"] = v["ryad"].str[2:]
    g = v[v["ryad"] == "G5p"].set_index(["god", "mes"])["vklad"]
    v["razn_k_G5p"] = v["vklad"] - g.reindex(pd.MultiIndex.from_frame(v[["god", "mes"]])).to_numpy()
    return v.assign(h=h)[["h", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok", "razn_k_G5p"]]


def popytki(rez_df: pd.DataFrame) -> pd.DataFrame:
    """Попытки листа: варианты REZ (кроме повтора Г5п и алиаса Г6п — их числа уже учтены); контроль — со своей меткой."""
    r = rez_df[~rez_df["pravilo"].isin(["G5p", "G6p"])]
    pom = np.where(r["pravilo"].isin(KONTROLI), POMETKA + "; контроль Ку", POMETKA)
    p = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=pom))
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 6)
    p.insert(2, "kartochka", "K09")
    return p


def otkrytiya(pop: pd.DataFrame, reg_dir) -> pd.DataFrame:
    """Нарастающий счёт открытий листа с итога круга 1 (как лист круга 5): пара «правило × срез» — full и T2019, число — пара × горизонт; прочие срезы не считаются."""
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
        vid = "основное" if r.pravilo == "G6" else ("контроль" if "контроль" in r.pometka else "просмотр")
        rows.append(dict(nomer=len(rows) + 1, krug=6, pravilo=r.pravilo, vid=vid, period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def ryady(R: dict, g6p: str) -> dict:
    """Ряды Г6 и Г6п: full (все строки) и T2019 (год 2019) × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya, col in (("G6", "f_G6"), ("G6p", f"f_{g6p}")):
        for per in ("full", "T2019"):
            for h in GOR:
                P = R[per][h]["P"]
                P = P[P["date"].dt.year == 2019] if per == "T2019" else P
                d = P[["ticker", "date", "tp"]].assign(f=P[col].to_numpy(), rv=P["rv"].to_numpy())
                d["loss"] = metr.qlike(d["f"], d["rv"])
                out[f"{imya}_{per}_h{h}"] = d.reset_index(drop=True)
    return out


def tablicy_vse(R: dict, komp: dict, reg_dir) -> tuple:
    """Все таблицы и ряды круга 6 по результатам задач `krug6_g6.zadacha`; Г6п — цепочка принятых слоёв (алиас `f_G6p` в панелях)."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    izm = {(L, h): v for h in GOR for L, v in izmenil(Pf[h]).items()}
    rez_df = pd.DataFrame([x for h in GOR for x in rez(h, Pf[h], Pt[h], komp[h])])
    pr = prinyatie(rez_df, izm)
    g6p = imya_g6p(pr)
    for h in GOR:
        Pf[h]["f_G6p"], Pt[h]["f_G6p"] = Pf[h][f"f_{g6p}"], Pt[h][f"f_{g6p}"]
    rez_df = pd.DataFrame([x for h in GOR for x in rez(h, Pf[h], Pt[h], komp[h], VARIANTY + ("G6p",))])
    pop = popytki(rez_df)
    tab = {"REZ": rez_df, "SLOI": pd.DataFrame([x for h in GOR for x in sloi(h, Pf[h], Pt[h], komp[h], pr, izm)]), "ZNACH": pd.DataFrame(Z.s_holm([x for h in GOR for x in znach(h, Pf[h], Pt[h])])),
           "GEP_VYHODNOJ": pd.concat([gep(h, Pf[h], Pt[h]).assign(h=h) for h in GOR], ignore_index=True), "MNOZHITELI": pd.concat([mnozhiteli(h, Pf[h]) for h in GOR], ignore_index=True),
           "KONTROL_KU": pd.DataFrame([x for h in GOR for x in kontrol_ku(h, Pf[h], Pt[h])]), "VKLAD_GOD_MES": pd.concat([vklad(h, Pf[h]) for h in GOR]),
           "POPYTKI_k6": pop, "OTKRYTIYA_k6": otkrytiya(pop, reg_dir)}
    return {k: v.reset_index(drop=True) for k, v in tab.items()}, ryady(R, g6p), dict(pr=pr, g6p=g6p)


def _status(x) -> str:
    return ("взята" if x["m17"] <= x["cel"] else "не взята") if x["cel"] == x["cel"] else "цели нет"


def shest_chisel(out_t) -> str:
    """Шесть чисел Г6 и Г6п (цель / факт / отклонение / к Г5п / к лучшей / статус), без 2022 и планки 0–3 — из записанных `REZ.csv` и `ZNACH.csv`."""
    r, z, s = pd.read_csv(out_t / "REZ.csv"), pd.read_csv(out_t / "ZNACH.csv"), []
    for imya in ("G6", "G6p"):
        g = r[r["pravilo"] == imya]
        s += [f"{imya}: Число        Цель   Факт     Откл.   К Г5п    К лучш.  Статус"]
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                cel = f"{x['cel']:.3f}" if x["cel"] == x["cel"] else "  —  "
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {x['ot_celi_pct'] if x['cel'] == x['cel'] else float('nan'):+6.1f} % {x['ot_g5p_pct']:+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
        f, t = g[g["period"] == "full"].set_index("h"), g[g["period"] == "T2019"].set_index("h")
        p = z[(z["pravilo"] == imya) & (z["period"] == "full")].set_index("h")
        p0 = all(f.loc[h, "ot_luchshej"] <= 0 and t.loc[h, "ot_luchshej"] <= 0 for h in GOR)
        p1 = all(f.loc[h, "m17"] <= PLANKI_1[h] for h in GOR)
        p2, p2h = all(p.loc[h, "p2"] < 0.01 for h in GOR), all(p.loc[h, "p2_holm3"] < 0.01 for h in GOR)
        p3 = sum(x["m17"] <= x["cel"] for per in (f, t) for _, x in per.iterrows())
        s.append(f"{imya}: планка 0 {'да' if p0 else 'нет'}; 1 {'да' if p1 else 'нет'}; 2 {'да' if p2 else 'нет'} (Холм 3: {'да' if p2h else 'нет'}); 3: {p3} из 6")
    return "\n".join(s)
