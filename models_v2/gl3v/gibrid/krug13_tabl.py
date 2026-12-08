"""Таблицы круга 13 (К16): REZ, BYLO_STALO, SLOI (лестница, слои отдельно, принятие), ZNACH, PARAMETRY, KONTROL, VKLAD_GOD_MES, PERIOD_2026, SOSTAV_2026, реестры и ряды Г7д, Г13 и Г13п."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import div_dop as DD, krug8_tabl as T8, krug10_tabl as T10, metr, pravila_ps as PPS, potolki as POT, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import PLANKI_1, SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_13"
POMETKA = T8.POMETKA
SOSTAVY = {"G7d": (0, 0), "G13_Ust": (1, 0), "G13_Sr": (0, 1), "G13": (1, 1)}  # (Уст, Ср) поверх Г7д
KONTROLI = {"G13_Ust_k": "контроль Уст: исключено то же число случайных строк (зерно 20261209)", "G13_Sr_k": "контроль Ср: флаг строки на 60 торговых дат раньше"}
VARIANTY = ("G7p",) + tuple(SOSTAVY) + tuple(KONTROLI)
SLOI = {"Ust": ("Уст", "G13_Ust"), "Sr": ("Ср", "G13_Sr")}
KONTROL_SLOYA = {"Ust": "G13_Ust_k", "Sr": "G13_Sr_k"}
LESTNICA = (("G7p", "G7p"), ("+Dd", "G7d"), ("+Ust", "G13_Ust"), ("+Sr", "G13"))
EPS, _m = T10.EPS, T10._m
VKLAD_RYADY = ["f_G7p", "f_G7d", "f_G13_Ust", "f_G13_Sr", "f_G13"]
DOLYA_UST = 0.5


def rez(h, Pf, Pt, komp, varianty=VARIANTY) -> list:
    """Строки REZ: вариант × срез; к цели, к Г7п, к Г7д, к лучшей базовой компоненте среза."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g7p, g7d = m17_per(P, "f_G7p", per), m17_per(P, "f_G7d", per)
        for imya in varianty:
            m = m17_per(P, f"f_{imya}", per)
            rows.append(dict(h=h, period=per, pravilo=imya, m17=m, cel=cel, ot_celi=m - cel, ot_celi_pct=100 * (m / cel - 1), m17_g7p=g7p, ot_g7p=m - g7p, ot_g7p_pct=100 * (m / g7p - 1), m17_g7d=g7d, ot_g7d=m - g7d,
                             ot_g7d_pct=100 * (m / g7d - 1), luchshaya=b["komponenta"], m17_luchshej=b["m17"], ot_luchshej=m - b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1)))
    return rows


def kontrol(rez_df: pd.DataFrame) -> dict:
    """Контроль слоёв на full: выигрыш слоя и контроля к Г7д (плюс — ниже Г7д); «выигрыша нет»: Ср — М17 контроля не ниже Г7д; Уст — выигрыш контроля меньше половины выигрыша слоя (при выигрыше слоя ≤ 0 объяснять нечего — «нет»)."""
    out = {}
    for L, k in KONTROL_SLOYA.items():
        out[L] = {}
        for h in GOR:
            g, a, c = _m(rez_df, "G7d", h, "full"), _m(rez_df, SLOI[L][1], h, "full"), _m(rez_df, k, h, "full")
            out[L][h] = dict(vyigrysh=g - a, vyigrysh_kontrol=g - c, ischez=ischez(L, g, a, c))
    return out


def ischez(L: str, g: float, a: float, c: float) -> bool:
    """Критерий «выигрыша нет» (К16): Ср — c ≥ g; Уст — выигрыш контроля (g − c) меньше половины выигрыша слоя (g − a), если он есть."""
    return bool(c >= g) if L == "Sr" else bool(g - a <= 0 or (g - c) < DOLYA_UST * (g - a))


def prinyatie(rez_df: pd.DataFrame, ctl: dict) -> dict:
    """Правило К16: слой отдельно поверх Г7д ниже на full на всех трёх горизонтах, не выше на т2019 на всех трёх (допуск 1e-12), контроль выигрыша не даёт; причина словами."""
    out = {}
    for L, (_, v) in SLOI.items():
        full_ne = [h for h in GOR if not _m(rez_df, v, h, "full") < _m(rez_df, "G7d", h, "full")]
        t19 = [(h, _m(rez_df, v, h, "T2019") - _m(rez_df, "G7d", h, "T2019")) for h in GOR if _m(rez_df, v, h, "T2019") > _m(rez_df, "G7d", h, "T2019") + EPS]
        kon_ne = [h for h in GOR if not ctl[L][h]["ischez"]]
        pr = ["на full не ниже Г7д: h" + ", h".join(map(str, full_ne))] if full_ne else []
        pr += ["на т2019 выше Г7д: " + ", ".join(f"h{h} ({d:+.5f})" for h, d in t19)] if t19 else []
        pr += ["контроль дал выигрыш: h" + ", h".join(map(str, kon_ne))] if kon_ne else []
        out[L] = dict(prinyat=not pr, full_nizhe=not full_ne, t2019_ne_vyshe=not t19, kontrol_bez_vyigrysha=not kon_ne,
                      prichina="; ".join(pr) if pr else "ниже на full на трёх горизонтах, т2019 не выше, контроль без выигрыша")
    return out


def imya_g13p(pr: dict) -> str:
    """Имя варианта Г13п — Г7д с принятыми слоями (Уст, Ср); ни одного — Г7д."""
    s = tuple(int(pr[L]["prinyat"]) for L in ("Ust", "Sr"))
    return next(k for k, v in SOSTAVY.items() if v == s)


def sloi(h, Pf, Pt, komp, pr) -> list:
    """Лестница Г7п → Дд → +Уст → +Ср (приращение к предыдущей ступени); слои отдельно поверх Г7д (приращение, принятие с причиной); контроль — приращение к Г7д."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g, m_ = m17_per(P, "f_G7d", per), lambda v: m17_per(P, f"f_{v}", per)  # noqa: E731
        spec = [("lestnitsa", s, v, None if i == 0 else m_(v) - m_(LESTNICA[i - 1][1]), "—", "—") for i, (s, v) in enumerate(LESTNICA)]
        spec += [("otdelno", s, v, m_(v) - g, "принят" if pr[L]["prinyat"] else "не принят", pr[L]["prichina"]) for L, (s, v) in SLOI.items()]
        spec += [("kontrol", f"{SLOI[L][0]} контроль", v, m_(v) - g, "—", "—") for L, v in KONTROL_SLOYA.items()]
        for razdel, sloj, v, pri, prin, prich in spec:
            m = m_(v)
            rows.append(dict(h=h, period=per, razdel=razdel, sloj=sloj, ryad=v, m17=m, prirashchenie=np.nan if pri is None else pri, ot_g7d_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1),
                             m17_luchshej=b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1), prinyat=prin, prichina=prich))
    return rows


def znach(h, Pf, Pt) -> list:
    """Г13, Г13п, Г7д и Г7п против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in ("G13", "G13p", "G7d", "G7p"):
        c = f"f_{imya}"
        rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf, c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf, c, h, bez_2022=True)),
                 dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt, c, h, god=(2019, 2019)))]
    return rows


def kontrol_tabl(h, Pf, Pt) -> list:
    """KONTROL: М17 Г7д, слоя и контроля по срезам; выигрыши к Г7д; «выигрыша нет» по критерию слоя."""
    rows = []
    for per in PERIODY:
        P = _srez(Pf, Pt, per)
        for L, k in KONTROL_SLOYA.items():
            g, a, c = (m17_per(P, f"f_{v}", per) for v in ("G7d", SLOI[L][1], k))
            rows.append(dict(h=h, period=per, sloj=SLOI[L][0], m17_g7d=g, m17_sloj=a, m17_kontrol=c, vyigrysh=g - a, vyigrysh_kontrol=g - c, vyigrysh_net="да" if ischez(L, g, a, c) else "нет"))
    return rows


def novye_stroki(P: pd.DataFrame) -> pd.Series:
    """Строки нового флага гэпа: бумага и дата цели — события дополнения, флаг гэпа в дополненных столбцах."""
    return pd.Series([DD.NOVYE_GAP.get(t) == p for t, p in zip(P["ticker"], P["tp"])], index=P.index) & (P["div_s_gap_tp"] == 1)


def razlozhenie(P: pd.DataFrame) -> tuple:
    """ΔМ17 Г7д − Г7п на full: всего и доля от новых строк гэпа (вес строки 1/(17·n бумаги), как в М17)."""
    La, Lb = metr.poteri(P, "f_G7p"), metr.poteri(P, "f_G7d")
    m = metr.okno(P) & La.notna() & Lb.notna()
    w = 1.0 / (P.loc[m, "ticker"].nunique() * P.loc[m].groupby("ticker")["ticker"].transform("size"))
    dl = (Lb[m] - La[m]) * w
    return float(dl.sum()), float(dl[novye_stroki(P)[m]].sum())


def bylo_stalo(h, Pf, Pt) -> list:
    """Г7п → Г7д: шесть чисел (full, т2019, без 2022); построчно — строки нового флага гэпа (rv, прогноз, потеря до и после); разложение ΔМ17 full на вклад новых строк и остальное (через ДК и накопленные оценки)."""
    rows = []
    for per in PERIODY:
        a, b = (m17_per(_srez(Pf, Pt, per), f"f_{v}", per) for v in ("G7p", "G7d"))
        rows.append(dict(razdel="chisla", h=h, period=per, ticker=np.nan, tp=np.nan, rv=np.nan, f_do=np.nan, f_posle=np.nan, loss_do=np.nan, loss_posle=np.nan, m17_do=a, m17_posle=b, razn=b - a, razn_pct=100 * (b / a - 1)))
    for r in Pf[novye_stroki(Pf)].itertuples():
        ld, lp = (float(metr.qlike(f, r.rv)) for f in (r.f_G7p, r.f_G7d))
        rows.append(dict(razdel="stroka", h=h, period="full", ticker=r.ticker, tp=str(r.tp.date()), rv=r.rv, f_do=r.f_G7p, f_posle=r.f_G7d, loss_do=ld, loss_posle=lp, m17_do=np.nan, m17_posle=np.nan, razn=lp - ld, razn_pct=100 * (lp / ld - 1)))
    tot, novye = razlozhenie(Pf)
    rows += [dict(razdel="razlozhenie", h=h, period="full", ticker=t, tp=np.nan, rv=np.nan, f_do=np.nan, f_posle=np.nan, loss_do=np.nan, loss_posle=np.nan, m17_do=np.nan, m17_posle=np.nan, razn=x, razn_pct=np.nan)
             for t, x in (("всего", tot), ("новые_строки_гэпа", novye), ("остальные_строки", tot - novye))]
    return rows


def parametry(h, Pf, vesa: pd.DataFrame) -> list:
    """PARAMETRY: множитель Ср и число строк по месяцам (full); веса правил до и после Уст (декабрь каждого года) и средний сдвиг весов; коэффициент c слоя ДК до и после дополнения (по месяцам)."""
    P, rows = Pf[Pf["date"].dt.year.between(2017, 2025)], []
    mes = P["date"].dt.strftime("%Y-%m")
    mk = PPS.maska_primeneniya(P["div_s_gap_tp"], (P["vyh_d"] == 1) | (P["vyh_tp"] == 1))
    g = P.assign(mes=mes)[(P["c_sr"] == 1) & mk].groupby("mes")
    if (g["m_sr"].nunique() > 1).any():
        raise ValueError("множитель Ср меняется внутри месяца")
    rows += [dict(razdel="sr", h=h, mesyac=k, imya="mnozhitel_Sr", znach_do=1.0, znach_posle=float(x["m_sr"].iloc[0]), n_do=np.nan, n_posle=int(x["n_sr"].max()), n_strok_mes=int(len(x))) for k, x in g]
    nov = novye_stroki(P)
    first = P.assign(mes=mes).groupby("mes").first()
    for k, x in first.iterrows():
        n_posle = int(((P["div_s_gap_tp"] == 1) & (P["tp"] <= x["date"])).sum())
        rows.append(dict(razdel="dk", h=h, mesyac=k, imya="c_DK", znach_do=float(x["dk_c_G7p"]), znach_posle=float(x["dk_c_G7d"]), n_do=n_posle - int((nov & (P["tp"] <= x["date"])).sum()), n_posle=n_posle, n_strok_mes=np.nan))
    v = vesa.assign(razn=lambda x: (x["w_posle"] - x["w_do"]).abs())
    d = v[v["mesyac"].str.endswith("-12")]
    rows += [dict(razdel="vesa", h=h, mesyac=r.mesyac, imya=f"{r.pravilo}:{r.ryad}", znach_do=r.w_do, znach_posle=r.w_posle, n_do=np.nan, n_posle=np.nan, n_strok_mes=np.nan) for r in d.itertuples()]
    s = v.groupby(["pravilo", "mesyac"])["razn"].sum().groupby("pravilo").agg(["mean", "size"])
    rows += [dict(razdel="vesa_sdvig", h=h, mesyac="2017–2025", imya=k, znach_do=0.0, znach_posle=float(r["mean"]) / 2, n_do=np.nan, n_posle=np.nan, n_strok_mes=int(r["size"])) for k, r in s.iterrows()]
    return rows


def vklad(h, Pf) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год): Г7п, Г7д, слои отдельно, Г13; разность к Г7д."""
    v = POT.vklad(Pf, VKLAD_RYADY)
    v["ryad"] = v["ryad"].str[2:]
    g = v[v["ryad"] == "G7d"].set_index(["god", "mes"])["vklad"]
    v["razn_k_G7d"] = v["vklad"] - g.reindex(pd.MultiIndex.from_frame(v[["god", "mes"]])).to_numpy()
    return v.assign(h=h)[["h", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok", "razn_k_G7d"]]


def ryady(R: dict, g13p: str) -> dict:
    """Ряды Г7д, Г13 и Г13п: full (все строки) и T2019 (год 2019) × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya, col in (("G7d", "f_G7d"), ("G13", "f_G13"), ("G13p", f"f_{g13p}")):
        for per in ("full", "T2019"):
            for h in GOR:
                P = R[per][h]["P"]
                out[f"{imya}_{per}_h{h}"] = T8._ryad(P[P["date"].dt.year == 2019] if per == "T2019" else P, col)
    return out


def ryady_2026(y: dict, g13p: str) -> dict:
    """Ряды Г7д, Г13 и Г13п на пуле 2026 года: `*_Y2026_h*` — строки 2026 года; `*_pul2026_2017_2025_h*` — строки 2017–2025 на том же пуле."""
    out = {}
    for imya, col in (("G7d", "f_G7d"), ("G13", "f_G13"), ("G13p", f"f_{g13p}")):
        for h in GOR:
            P = y[h]["P"]
            out[f"{imya}_Y2026_h{h}"] = T8._ryad(P[P["date"].dt.year == 2026], col)
            out[f"{imya}_pul2026_2017_2025_h{h}"] = T8._ryad(P[P["date"].dt.year <= 2025], col)
    return out


def period_2026(R: dict, y: dict, g13p: str) -> tuple:
    """PERIOD_2026: Г7п, Г7д, Г13, Г13п и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; цена урезания; SOSTAV_2026 — ряды пула."""
    ryady_ = (("G7p", "f_G7p"), ("G7d", "f_G7d"), ("G13", "f_G13"), ("G13p", f"f_{g13p}"), ("harj", "f_harj"), ("lgbm", "f_lgbm"), ("xgb", "f_xgb"))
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
    sost = pd.DataFrame([dict(h=h, n_ryadov=len(y[h]["cols"]), ryady=" ".join(c[2:] for c in y[h]["cols"]), cepochka=g13p) for h in GOR])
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
        vid = "основное" if r.pravilo == "G13" else ("контроль" if r.pravilo.endswith("_k") else "просмотр")
        rows.append(dict(nomer=len(rows) + 1, krug=13, pravilo=r.pravilo, vid=vid, period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def popytki_otkrytiya(tab: dict, reg_dir, g13p: str) -> tuple:
    """Попытки и открытия листа: варианты REZ (кроме Г7п — число уже в круге 7 — и алиаса Г13п), Г13п на пуле 2026 года (если не Г7д); срезы вне full и T2019 в счёте не участвуют."""
    r = tab["REZ"][~tab["REZ"]["pravilo"].isin(["G7p", "G13p"])]
    pom = r["pravilo"].map(KONTROLI).fillna(POMETKA).to_numpy()
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=pom))
    q = tab["PERIOD_2026"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"] == "G13p")] if g13p != "G7d" else q.iloc[0:0]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 13)
    p.insert(2, "kartochka", "K16")
    return p, otkrytiya(p, reg_dir)


def tablicy_vse(R: dict, komp: dict, reg_dir) -> tuple:
    """Таблицы и ряды круга 13 по результатам задач `krug13_g13.zadacha`; Г13п — Г7д с принятыми слоями (алиас `f_G13p` в панелях). PERIOD_2026, реестры — отдельно."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    rez_df = pd.DataFrame([x for h in GOR for x in rez(h, Pf[h], Pt[h], komp[h])])
    ctl = kontrol(rez_df)
    pr = prinyatie(rez_df, ctl)
    g13p = imya_g13p(pr)
    for h in GOR:
        Pf[h]["f_G13p"], Pt[h]["f_G13p"] = Pf[h][f"f_{g13p}"], Pt[h][f"f_{g13p}"]
    rez_df = pd.DataFrame([x for h in GOR for x in rez(h, Pf[h], Pt[h], komp[h], VARIANTY + ("G13p",))])
    tab = {"REZ": rez_df, "BYLO_STALO": pd.DataFrame([x for h in GOR for x in bylo_stalo(h, Pf[h], Pt[h])]), "SLOI": pd.DataFrame([x for h in GOR for x in sloi(h, Pf[h], Pt[h], komp[h], pr)]),
           "ZNACH": pd.DataFrame(Z.s_holm([x for h in GOR for x in znach(h, Pf[h], Pt[h])])), "PARAMETRY": pd.DataFrame([x for h in GOR for x in parametry(h, Pf[h], R["full"][h]["vesa"])]),
           "KONTROL": pd.DataFrame([x for h in GOR for x in kontrol_tabl(h, Pf[h], Pt[h])]), "VKLAD_GOD_MES": pd.concat([vklad(h, Pf[h]) for h in GOR], ignore_index=True)}
    return tab, ryady(R, g13p), dict(pr=pr, g13p=g13p, ctl=ctl)


def shest_chisel(out_t) -> str:
    """Шесть чисел Г13, Г13п, Г7д и Г7п (цель / факт / отклонение / к Г7д / к лучшей / статус), без 2022 и планки 0–3 — из записанных `REZ.csv` и `ZNACH.csv`."""
    r, z, s = pd.read_csv(out_t / "REZ.csv"), pd.read_csv(out_t / "ZNACH.csv"), []
    for imya in ("G13", "G13p", "G7d", "G7p"):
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
