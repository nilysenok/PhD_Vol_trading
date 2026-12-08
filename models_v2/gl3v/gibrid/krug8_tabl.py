"""Таблицы круга 8 (К11): REZ, SLOI (лестница, слои отдельно, принятие), ZNACH, MNOZHITEL_L, KONTROL_L, VKLAD_GOD_MES, PERIOD_2026, SOSTAV_2026, реестры и ряды Г8 и Г8п."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metr, potolki as POT, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import PLANKI_1, SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_8"
POMETKA = "отбор по full и тесту 2019 на уровне семейств"
POMETKA_P = "состав по правилу принятия (full и тест 2019)"
SOSTAVY = {"G7p": (0, 0, 0), "G8_Ea": (1, 0, 0), "G8_Ar": (0, 1, 0), "G8_L": (0, 0, 1), "G8_Ea_Ar": (1, 1, 0), "G8_Ea_L": (1, 0, 1), "G8_Ar_L": (0, 1, 1), "G8": (1, 1, 1)}  # (Эа, +Ар, Л) поверх Г7п
POMETKI_SPRAV = {"G8_L2": "просмотр Л2: корзина состояния вместо экспоненциального среднего", "G8_L_k": "контроль Л (к2): множитель сдвинут на 250 дат"}
VARIANTY = tuple(SOSTAVY) + tuple(POMETKI_SPRAV)
SLOI = {"Ea": ("Эа", "G8_Ea"), "Ar": ("+Ар", "G8_Ar"), "L": ("Л", "G8_L")}
LESTNICA = (("G7p", "G7p"), ("+Ea", "G8_Ea"), ("+Ar", "G8_Ea_Ar"), ("+L", "G8"))
OKNA_L = (("2022_yan_fev", "2022-01-01", "2022-02-28"), ("2020_fev_mar", "2020-02-01", "2020-03-31"))
EPS = 1e-12


def rez(h, Pf, Pt, komp, varianty=VARIANTY) -> list:
    """Строки REZ: вариант × срез; к цели, к Г7п, к лучшей базовой компоненте среза."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G7p", per)
        for imya in varianty:
            m = m17_per(P, f"f_{imya}", per)
            rows.append(dict(h=h, period=per, pravilo=imya, m17=m, cel=cel, ot_celi=m - cel, ot_celi_pct=100 * (m / cel - 1), m17_g7p=g, ot_g7p=m - g, ot_g7p_pct=100 * (m / g - 1),
                             luchshaya=b["komponenta"], m17_luchshej=b["m17"], ot_luchshej=m - b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1)))
    return rows


def _m(rez_df, v, h, per) -> float:
    return float(rez_df[(rez_df["pravilo"] == v) & (rez_df["h"] == h) & (rez_df["period"] == per)]["m17"].iloc[0])


def kontrol(rez_df: pd.DataFrame) -> dict:
    """Контроль Л (к2) на full по горизонтам: выигрыш Л и контроля к Г7п (плюс — ниже Г7п), «выигрыш исчез» — М17 контроля не ниже М17 Г7п."""
    out = {}
    for h in GOR:
        g = _m(rez_df, "G7p", h, "full")
        out[h] = dict(vyigrysh_L=g - _m(rez_df, "G8_L", h, "full"), vyigrysh_kontrol=g - _m(rez_df, "G8_L_k", h, "full"), ischez=bool(_m(rez_df, "G8_L_k", h, "full") >= g))
    return out


def prinyatie(rez_df: pd.DataFrame, ctl: dict) -> dict:
    """Правило К11: слой (отдельно поверх Г7п) строго ниже на full на всех трёх горизонтах и не выше на тесте 2019 на всех трёх (допуск 1e-12); для Л — ещё контроль без выигрыша на трёх горизонтах (`ctl[h]['ischez']`)."""
    out = {}
    for L, (_, v) in SLOI.items():
        a = all(_m(rez_df, v, h, "full") < _m(rez_df, "G7p", h, "full") for h in GOR)
        b = all(_m(rez_df, v, h, "T2019") <= _m(rez_df, "G7p", h, "T2019") + EPS for h in GOR)
        c = True if L != "L" else all(ctl[h]["ischez"] for h in GOR)
        out[L] = dict(prinyat=bool(a and b and c), full_nizhe=bool(a), t2019_ne_vyshe=bool(b), kontrol_bez_vyigrysha=bool(c))
    return out


def imya_g8p(pr: dict) -> str:
    """Имя варианта Г8п — цепочка принятых слоёв (Эа, +Ар, Л); ни одного — Г7п."""
    s = tuple(int(pr[L]["prinyat"]) for L in ("Ea", "Ar", "L"))
    return next(k for k, v in SOSTAVY.items() if v == s)


def sloi(h, Pf, Pt, komp, pr) -> list:
    """Лестница Г7п → Эа → +Ар → Л (приращение к предыдущей ступени); слои отдельно поверх Г7п (приращение, принятие); Л2 и контроль Л — просмотр."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g, m_ = m17_per(P, "f_G7p", per), lambda v: m17_per(P, f"f_{v}", per)  # noqa: E731
        spec = [("lestnitsa", s, v, None if i == 0 else m_(v) - m_(LESTNICA[i - 1][1]), "—") for i, (s, v) in enumerate(LESTNICA)]
        spec += [("otdelno", s, v, m_(v) - g, "принят" if pr[L]["prinyat"] else "не принят") for L, (s, v) in SLOI.items()]
        spec += [("prosmotr", "Л2", "G8_L2", m_("G8_L2") - g, "—"), ("kontrol", "Л сдвиг 250", "G8_L_k", m_("G8_L_k") - g, "—")]
        for razdel, sloj, v, pri, prin in spec:
            m = m_(v)
            rows.append(dict(h=h, period=per, razdel=razdel, sloj=sloj, ryad=v, m17=m, prirashchenie=np.nan if pri is None else pri, ot_g7p_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1),
                             m17_luchshej=b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1), prinyat=prin))
    return rows


def znach(h, Pf, Pt) -> list:
    """Г8, Г8п и Г7п против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in ("G8", "G8p", "G7p"):
        c = f"f_{imya}"
        rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf, c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf, c, h, bez_2022=True)),
                 dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt, c, h, god=(2019, 2019)))]
    return rows


def kontrol_tabl(h, Pf, Pt) -> list:
    """KONTROL_L: М17 Г7п, Г7п + Л и Г7п + Л со сдвигом 250 дат; выигрыши к Г7п; «выигрыш исчез»."""
    rows = []
    for per in PERIODY:
        P = _srez(Pf, Pt, per)
        g, a, k = (m17_per(P, f"f_{v}", per) for v in ("G7p", "G8_L", "G8_L_k"))
        rows.append(dict(h=h, period=per, m17_g7p=g, m17_L=a, m17_L_kontrol=k, vyigrysh_L=g - a, vyigrysh_kontrol=g - k, vyigrysh_ischez="да" if k >= g else "нет"))
    return rows


def _dq(P: pd.DataFrame, v: str) -> float:
    """Среднее по бумагам разности потерь QLIKE Г7п − вариант на строках P (плюс — вариант лучше)."""
    d = metr.qlike(P["f_G7p"], P["rv"]) - metr.qlike(P[f"f_{v}"], P["rv"])
    return float(pd.Series(np.asarray(d)).groupby(P["ticker"].to_numpy()).mean().mean())


def _gruppa(P: pd.DataFrame, razdel: str, metka: str, h: int) -> dict:
    d = P.groupby("date").agg(m=("m_G8_L", "first"), mg=("m_G8", "first"), s2=("l_s2", "first"), sb2=("l_sb2", "first"))
    return dict(h=h, razdel=razdel, metka=metka, n_dat=len(d), m_sred=d["m"].mean(), m_min=d["m"].min(), m_max=d["m"].max(), m_G8_sred=d["mg"].mean(), s2_sred=d["s2"].mean(), sb2_sred=d["sb2"].mean(),
                dQ_L=_dq(P, "G8_L"), dQ_G8=_dq(P, "G8"))


def mnozhitel_l(h, Pf) -> pd.DataFrame:
    """Множитель Л по месяцам (full) и по окнам январь–февраль 2022, февраль–март 2020: число дат, среднее, минимум, максимум; σ², σ̄²; выигрыш в потере (Г7п − вариант, среднее по бумагам)."""
    P = Pf[Pf["date"].dt.year.between(2017, 2025)]
    rows = [_gruppa(g, "mesyac", str(k), h) for k, g in P.groupby(P["date"].dt.strftime("%Y-%m"))]
    rows += [_gruppa(P[(P["date"] >= a) & (P["date"] <= b)], "okno", k, h) for k, a, b in OKNA_L]
    return pd.DataFrame(rows)


def vklad(h, Pf) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год): Г7п, слои отдельно, Г8; разность к Г7п."""
    v = POT.vklad(Pf, ["f_G7p", "f_G8_Ea", "f_G8_Ar", "f_G8_L", "f_G8"])
    v["ryad"] = v["ryad"].str[2:]
    g = v[v["ryad"] == "G7p"].set_index(["god", "mes"])["vklad"]
    v["razn_k_G7p"] = v["vklad"] - g.reindex(pd.MultiIndex.from_frame(v[["god", "mes"]])).to_numpy()
    return v.assign(h=h)[["h", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok", "razn_k_G7p"]]


def _ryad(P, col) -> pd.DataFrame:
    d = P[["ticker", "date", "tp"]].assign(f=P[col].to_numpy(), rv=P["rv"].to_numpy())
    d["loss"] = metr.qlike(d["f"], d["rv"])
    return d.reset_index(drop=True)


def ryady(R: dict, g8p: str) -> dict:
    """Ряды Г8 и Г8п: full (все строки) и T2019 (год 2019) × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya, col in (("G8", "f_G8"), ("G8p", f"f_{g8p}")):
        for per in ("full", "T2019"):
            for h in GOR:
                P = R[per][h]["P"]
                out[f"{imya}_{per}_h{h}"] = _ryad(P[P["date"].dt.year == 2019] if per == "T2019" else P, col)
    return out


def ryady_2026(y: dict, g8p: str) -> dict:
    """Ряды Г8 и Г8п на строках 2026 года (пул 2026 года): ticker, date, tp, f, rv, loss."""
    return {f"{imya}_Y2026_h{h}": _ryad(y[h]["P"][y[h]["P"]["date"].dt.year == 2026], col) for imya, col in (("G8", "f_G8"), ("G8p", f"f_{g8p}")) for h in GOR}


def period_2026(R: dict, y: dict, g8p: str, full: dict) -> tuple:
    """PERIOD_2026: Г7п, Г8, Г8п и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; цена урезания; SOSTAV_2026 — ряды пула."""
    ryady_ = (("G7p", "f_G7p"), ("G8", "f_G8"), ("G8p", f"f_{g8p}"), ("harj", "f_harj"), ("lgbm", "f_lgbm"), ("xgb", "f_xgb"))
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
    sost = pd.DataFrame([dict(h=h, n_ryadov=len(y[h]["cols"]), ryady=" ".join(c[2:] for c in y[h]["cols"]), cepochka=g8p) for h in GOR])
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
        vid = "основное" if r.pravilo == "G8" else ("контроль" if r.pravilo == "G8_L_k" else "просмотр")
        rows.append(dict(nomer=len(rows) + 1, krug=8, pravilo=r.pravilo, vid=vid, period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def popytki_otkrytiya(tab: dict, reg_dir, g8p: str) -> tuple:
    """Попытки и открытия листа: варианты REZ (кроме Г7п — число уже в круге 7 — и алиаса Г8п), Г8п на урезанном пуле 2026 года (если отличается от Г7п); срезы вне full и T2019 в счёте не участвуют."""
    r = tab["REZ"][~tab["REZ"]["pravilo"].isin(["G7p", "G8p"])]
    pom = r["pravilo"].map(POMETKI_SPRAV).fillna(POMETKA).to_numpy()
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=pom))
    q = tab["PERIOD_2026"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"] == "G8p")] if g8p != "G7p" else q.iloc[0:0]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(),
                          pometka="справочно; урезанный пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 8)
    p.insert(2, "kartochka", "K11")
    return p, otkrytiya(p, reg_dir)


def tablicy_vse(R: dict, komp: dict, reg_dir) -> tuple:
    """Таблицы и ряды круга 8 по результатам задач `krug8_g8.zadacha`; Г8п — цепочка принятых слоёв (алиас `f_G8p` в панелях). PERIOD_2026, реестры — отдельно (нужны ряды 2026 года)."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    rez_df = pd.DataFrame([x for h in GOR for x in rez(h, Pf[h], Pt[h], komp[h])])
    ctl = kontrol(rez_df)
    pr = prinyatie(rez_df, ctl)
    g8p = imya_g8p(pr)
    for h in GOR:
        Pf[h]["f_G8p"], Pt[h]["f_G8p"] = Pf[h][f"f_{g8p}"], Pt[h][f"f_{g8p}"]
    rez_df = pd.DataFrame([x for h in GOR for x in rez(h, Pf[h], Pt[h], komp[h], VARIANTY + ("G8p",))])
    tab = {"REZ": rez_df, "SLOI": pd.DataFrame([x for h in GOR for x in sloi(h, Pf[h], Pt[h], komp[h], pr)]), "ZNACH": pd.DataFrame(Z.s_holm([x for h in GOR for x in znach(h, Pf[h], Pt[h])])),
           "MNOZHITEL_L": pd.concat([mnozhitel_l(h, Pf[h]) for h in GOR], ignore_index=True), "KONTROL_L": pd.DataFrame([x for h in GOR for x in kontrol_tabl(h, Pf[h], Pt[h])]),
           "VKLAD_GOD_MES": pd.concat([vklad(h, Pf[h]) for h in GOR], ignore_index=True)}
    return tab, ryady(R, g8p), dict(pr=pr, g8p=g8p, ctl=ctl)


def shest_chisel(out_t) -> str:
    """Шесть чисел Г8, Г8п и Г7п (цель / факт / отклонение / к Г7п / к лучшей / статус), без 2022 и планки 0–3 — из записанных `REZ.csv` и `ZNACH.csv`."""
    r, z, s = pd.read_csv(out_t / "REZ.csv"), pd.read_csv(out_t / "ZNACH.csv"), []
    for imya in ("G8", "G8p", "G7p"):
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
