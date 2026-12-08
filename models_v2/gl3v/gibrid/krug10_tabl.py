"""Таблицы круга 10 (К13): REZ, SLOI (лестница, слои отдельно, принятие), ZNACH, PARAMETRY (λ и μ по месяцам), KONTROL, VKLAD_GOD_MES, PERIOD_2026, SOSTAV_2026, реестры и ряды Г10 и Г10п."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug8_tabl as T8, metr, potolki as POT, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import PLANKI_1, SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_10"
POMETKA = T8.POMETKA
SOSTAVY = {"G7p": (0, 0, 0), "G10_R": (1, 0, 0), "G10_M": (0, 1, 0), "G10_T": (0, 0, 1), "G10_RM": (1, 1, 0), "G10_RT": (1, 0, 1), "G10_MT": (0, 1, 1), "G10": (1, 1, 1)}  # (Р, М, Т) поверх Г7п
KONTROLI = {"G10_M_k": "контроль М: рыночный ряд сдвинут на 250 дат", "G10_T_k": "контроль Т: сглаживание с рядом другой бумаги (круг)"}
VARIANTY = tuple(SOSTAVY) + tuple(KONTROLI)
SLOI = {"R": ("Р", "G10_R"), "M": ("М", "G10_M"), "T": ("Т", "G10_T")}
KONTROL_SLOYA = {"M": "G10_M_k", "T": "G10_T_k"}
LESTNICA = (("G7p", "G7p"), ("+R", "G10_R"), ("+M", "G10_RM"), ("+T", "G10"))
EPS = 1e-12


def _m(rez_df, v, h, per) -> float:
    return float(rez_df[(rez_df["pravilo"] == v) & (rez_df["h"] == h) & (rez_df["period"] == per)]["m17"].iloc[0])


def izmenil(Pf: dict) -> dict:
    """Слой отдельно поверх Г7п не пуст на full горизонта: ряд отличается от Г7п больше чем на 1e-12 (относительно); ключ (слой, h)."""
    return {(L, h): bool(np.abs(Pf[h][f"f_{v}"].to_numpy() / Pf[h]["f_G7p"].to_numpy() - 1).max() > EPS) for L, (_, v) in SLOI.items() for h in GOR}


def kontrol(rez_df: pd.DataFrame) -> dict:
    """Контроль М и Т на full по горизонтам: выигрыш слоя и контроля к Г7п (плюс — ниже Г7п); «исчез» — М17 контроля не ниже М17 Г7п."""
    out = {}
    for L, k in KONTROL_SLOYA.items():
        v = SLOI[L][1]
        out[L] = {h: dict(vyigrysh=_m(rez_df, "G7p", h, "full") - _m(rez_df, v, h, "full"), vyigrysh_kontrol=_m(rez_df, "G7p", h, "full") - _m(rez_df, k, h, "full"),
                          ischez=bool(_m(rez_df, k, h, "full") >= _m(rez_df, "G7p", h, "full"))) for h in GOR}
    return out


def prinyatie(rez_df: pd.DataFrame, izm: dict, ctl: dict) -> dict:
    """Правило К13: слой отдельно поверх Г7п ниже на full на всех горизонтах, где не пуст, не выше на т2019 на всех таких горизонтах (допуск 1e-12) и контроль выигрыша не даёт (для Р контроля нет — условие выполнено); причина словами."""
    out = {}
    for L, (_, v) in SLOI.items():
        hs = [h for h in GOR if izm[(L, h)]]
        full_ne = [h for h in hs if not _m(rez_df, v, h, "full") < _m(rez_df, "G7p", h, "full")]
        t19 = [(h, _m(rez_df, v, h, "T2019") - _m(rez_df, "G7p", h, "T2019")) for h in hs if _m(rez_df, v, h, "T2019") > _m(rez_df, "G7p", h, "T2019") + EPS]
        kon_ne = [h for h in hs if L != "R" and not ctl[L][h]["ischez"]]
        pr = ["слой пуст на всех горизонтах"] if not hs else []
        pr += ["на full не ниже Г7п: h" + ", h".join(map(str, full_ne))] if full_ne else []
        pr += ["на т2019 выше Г7п: " + ", ".join(f"h{h} ({d:+.5f})" for h, d in t19)] if t19 else []
        pr += ["контроль дал выигрыш: h" + ", h".join(map(str, kon_ne))] if kon_ne else []
        out[L] = dict(prinyat=not pr, full_nizhe=bool(hs) and not full_ne, t2019_ne_vyshe=not t19, kontrol_bez_vyigrysha=not kon_ne, ne_pust_na=hs,
                      prichina="; ".join(pr) if pr else "ниже на full на горизонтах слоя, т2019 не выше, контроль без выигрыша" + (" (контроля Р карточка не задаёт)" if L == "R" else ""))
    return out


def imya_g10p(pr: dict) -> str:
    """Имя варианта Г10п — цепочка принятых слоёв (Р, М, Т); ни одного — Г7п."""
    s = tuple(int(pr[L]["prinyat"]) for L in ("R", "M", "T"))
    return next(k for k, v in SOSTAVY.items() if v == s)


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


def sloi(h, Pf, Pt, komp, pr, izm) -> list:
    """Лестница Г7п → +Р → +М → +Т (приращение к предыдущей ступени); слои отдельно поверх Г7п (приращение, принятие с причиной, пустота); контроль М и Т — приращение к Г7п."""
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
    """Г10, Г10п и Г7п против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in ("G10", "G10p", "G7p"):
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


def parametry(h, Pf) -> pd.DataFrame:
    """λ и μ по месяцам (full, 2017–2025): значение месяца у каждого варианта со слоем М или Т; число дат месяца; параметр на месяц постоянен."""
    P = Pf[Pf["date"].dt.year.between(2017, 2025)].assign(mesyac=lambda x: x["date"].dt.strftime("%Y-%m"))
    rows = []
    for c in [c for c in Pf if c.startswith(("lam_", "mu_"))]:
        g = P.groupby("mesyac")[c]
        if (g.nunique() > 1).any():
            raise ValueError(f"{c}: параметр меняется внутри месяца")
        d = pd.DataFrame(dict(param=g.first(), n_dat=P.groupby("mesyac")["date"].nunique()))
        rows += [dict(h=h, variant=c.split("_", 1)[1], parametr=c.split("_")[0], mesyac=k, param=r.param, n_dat=int(r.n_dat)) for k, r in d.iterrows()]
    return pd.DataFrame(rows)


def vklad(h, Pf) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год): Г7п, слои отдельно, Г10; разность к Г7п."""
    v = POT.vklad(Pf, ["f_G7p", "f_G10_R", "f_G10_M", "f_G10_T", "f_G10"])
    v["ryad"] = v["ryad"].str[2:]
    g = v[v["ryad"] == "G7p"].set_index(["god", "mes"])["vklad"]
    v["razn_k_G7p"] = v["vklad"] - g.reindex(pd.MultiIndex.from_frame(v[["god", "mes"]])).to_numpy()
    return v.assign(h=h)[["h", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok", "razn_k_G7p"]]


def ryady(R: dict, g10p: str) -> dict:
    """Ряды Г10 и Г10п: full (все строки) и T2019 (год 2019) × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya, col in (("G10", "f_G10"), ("G10p", f"f_{g10p}")):
        for per in ("full", "T2019"):
            for h in GOR:
                P = R[per][h]["P"]
                out[f"{imya}_{per}_h{h}"] = T8._ryad(P[P["date"].dt.year == 2019] if per == "T2019" else P, col)
    return out


def ryady_2026(y: dict, g10p: str) -> dict:
    """Ряды Г10, Г10п и Г7п на пуле 2026 года: `*_Y2026_h*` — строки 2026 года; `*_pul2026_2017_2025_h*` — строки 2017–2025 на том же пуле."""
    out = {}
    for imya, col in (("G10", "f_G10"), ("G10p", f"f_{g10p}"), ("G7p", "f_G7p")):
        for h in GOR:
            P = y[h]["P"]
            if imya != "G7p":
                out[f"{imya}_Y2026_h{h}"] = T8._ryad(P[P["date"].dt.year == 2026], col)
            out[f"{imya}_pul2026_2017_2025_h{h}"] = T8._ryad(P[P["date"].dt.year <= 2025], col)
    return out


def period_2026(R: dict, y: dict, g10p: str) -> tuple:
    """PERIOD_2026: Г7п, Г10, Г10п и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; цена урезания; SOSTAV_2026 — ряды пула."""
    ryady_ = (("G7p", "f_G7p"), ("G10", "f_G10"), ("G10p", f"f_{g10p}"), ("harj", "f_harj"), ("lgbm", "f_lgbm"), ("xgb", "f_xgb"))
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
    sost = pd.DataFrame([dict(h=h, n_ryadov=len(y[h]["cols"]), ryady=" ".join(c[2:] for c in y[h]["cols"]), cepochka=g10p) for h in GOR])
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
        vid = "основное" if r.pravilo == "G10" else ("контроль" if r.pravilo.endswith("_k") else "просмотр")
        rows.append(dict(nomer=len(rows) + 1, krug=10, pravilo=r.pravilo, vid=vid, period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def popytki_otkrytiya(tab: dict, reg_dir, g10p: str) -> tuple:
    """Попытки и открытия листа: варианты REZ (кроме Г7п — число уже в круге 7 — и алиаса Г10п), Г10п на пуле 2026 года (если не Г7п); срезы вне full и T2019 в счёте не участвуют."""
    r = tab["REZ"][~tab["REZ"]["pravilo"].isin(["G7p", "G10p"])]
    pom = r["pravilo"].map(KONTROLI).fillna(POMETKA).to_numpy()
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=pom))
    q = tab["PERIOD_2026"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"] == "G10p")] if g10p != "G7p" else q.iloc[0:0]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 10)
    p.insert(2, "kartochka", "K13")
    return p, otkrytiya(p, reg_dir)


def tablicy_vse(R: dict, komp: dict, reg_dir) -> tuple:
    """Таблицы и ряды круга 10 по результатам задач `krug10_g10.zadacha`; Г10п — цепочка принятых слоёв (алиас `f_G10p` в панелях). PERIOD_2026, реестры — отдельно (нужны ряды 2026 года)."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    rez_df = pd.DataFrame([x for h in GOR for x in rez(h, Pf[h], Pt[h], komp[h])])
    izm = izmenil(Pf)
    ctl = kontrol(rez_df)
    pr = prinyatie(rez_df, izm, ctl)
    g10p = imya_g10p(pr)
    for h in GOR:
        Pf[h]["f_G10p"], Pt[h]["f_G10p"] = Pf[h][f"f_{g10p}"], Pt[h][f"f_{g10p}"]
    rez_df = pd.DataFrame([x for h in GOR for x in rez(h, Pf[h], Pt[h], komp[h], VARIANTY + ("G10p",))])
    tab = {"REZ": rez_df, "SLOI": pd.DataFrame([x for h in GOR for x in sloi(h, Pf[h], Pt[h], komp[h], pr, izm)]), "ZNACH": pd.DataFrame(Z.s_holm([x for h in GOR for x in znach(h, Pf[h], Pt[h])])),
           "PARAMETRY": pd.concat([parametry(h, Pf[h]) for h in GOR], ignore_index=True), "KONTROL": pd.DataFrame([x for h in GOR for x in kontrol_tabl(h, Pf[h], Pt[h], izm)]),
           "VKLAD_GOD_MES": pd.concat([vklad(h, Pf[h]) for h in GOR], ignore_index=True)}
    return tab, ryady(R, g10p), dict(pr=pr, g10p=g10p, ctl=ctl, izm=izm)


def shest_chisel(out_t) -> str:
    """Шесть чисел Г10, Г10п и Г7п (цель / факт / отклонение / к Г7п / к лучшей / статус), без 2022 и планки 0–3 — из записанных `REZ.csv` и `ZNACH.csv`."""
    r, z, s = pd.read_csv(out_t / "REZ.csv"), pd.read_csv(out_t / "ZNACH.csv"), []
    for imya in ("G10", "G10p", "G7p"):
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
