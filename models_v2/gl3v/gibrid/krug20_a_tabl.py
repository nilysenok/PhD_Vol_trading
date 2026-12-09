"""Таблицы круга 20, часть А (К23, Z45): REZ_A (шесть чисел Г19д, Сг, контроля, Г20а), SLOI_A (приращения слоя и контроля к Г19д, принятие), METKI_A, PO_GODAM_A, STROKI_A, ZNACH_A, PERIOD_2026_A, SOSTAV_2026_A, POPYTKI_k20a, OTKRYTIYA_k20a и ряды.

Имена рядов в панелях: `G7d`; `G19d` — основа (круг 19, ступень `vtoroj`); `G20a_sg` — Сг поверх Г19д; `G20a_sg_k` — контроль (годовщина на 60 сессий вперёд); `G20a` — Г19д с принятым слоем (не принят — Г19д).
Правило принятия (К23, У-15, не смягчено): слой ниже Г19д на full на всех непустых горизонтах, не выше на т2019 (допуск 1e-12), контроль выигрыша не даёт (М17 контроля не ниже Г19д на full).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug10_tabl as T10, krug14_tabl as T14, krug16_a_tabl as T16, krug17_ab_tabl as T17, krug18_a_tabl as T18, krug8_tabl as T8, metr, pravila_sg as SG, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_20"
REG_DIR = puti.REPO / "docs/plany/gibrid"
POMETKA, EPS, _m = T8.POMETKA, T10.EPS, T10._m
CEPI = ("G19d", "G20a_sg", "G20a")
VARIANTY = ("G7d", "G19d", "G20a_sg", "G20a", "G20a_sg_k")
KOMP = ("harj", "lgbm", "xgb")
STATUS = "слой К23 А: сезонное слагаемое дивидендного гэпа q·c·g² прошлогоднего гэпа (окно ±10 сессий, приор 1/21); отбор по full и тесту 2019 на уровне семейств"
KARTOCHKA = "K23A"


def rez_vse(Pf: dict, Pt: dict, komp: dict, varianty=VARIANTY) -> pd.DataFrame:
    return pd.DataFrame([x for h in GOR for x in T14.rez(h, Pf[h], Pt[h], komp[h], varianty)])


def izmenil(Pf: dict) -> dict:
    """Слой не пуст на full горизонта: ряд отличается от Г19д больше чем на 1e-12 (относительно); ключ — h."""
    return {h: bool(np.abs(Pf[h]["f_G20a_sg"].to_numpy() / Pf[h]["f_G19d"].to_numpy() - 1).max() > EPS) for h in GOR}


def prinyatie(rez_df: pd.DataFrame, izm: dict) -> dict:
    """Правило К23 (У-15, не смягчено); причина словами."""
    hs = [h for h in GOR if izm[h]]
    full_ne = [h for h in hs if not _m(rez_df, "G20a_sg", h, "full") < _m(rez_df, "G19d", h, "full")]
    t19 = [(h, _m(rez_df, "G20a_sg", h, "T2019") - _m(rez_df, "G19d", h, "T2019")) for h in hs if _m(rez_df, "G20a_sg", h, "T2019") > _m(rez_df, "G19d", h, "T2019") + EPS]
    kon = [h for h in hs if not T14.ischez(_m(rez_df, "G19d", h, "full"), _m(rez_df, "G20a_sg_k", h, "full"))]
    pr = ["слой пуст на всех горизонтах"] if not hs else []
    pr += ["на full не ниже Г19д: h" + ", h".join(map(str, full_ne))] if full_ne else []
    pr += ["на т2019 выше Г19д: " + ", ".join(f"h{h} ({d:+.5f})" for h, d in t19)] if t19 else []
    pr += ["контроль дал выигрыш: h" + ", h".join(map(str, kon))] if kon else []
    return dict(prinyat=not pr, ne_pust_na=hs, prichina="; ".join(pr) if pr else "ниже Г19д на full на горизонтах слоя, т2019 не выше, контроль без выигрыша")


def reshenie(Pf: dict, Pt: dict, komp: dict) -> dict:
    """Решение о принятии по REZ без Г20а: {pr — принятие, izm, g20a — словами}."""
    izm = izmenil(Pf)
    pr = prinyatie(rez_vse(Pf, Pt, komp, ("G7d", "G19d", "G20a_sg", "G20a_sg_k")), izm)
    return dict(pr=pr, izm=izm, g20a="Г19д + Сг" if pr["prinyat"] else "Г20а = Г19д (слой Сг не принят)")


def sloi_a(h, Pf, Pt, komp, dec) -> list:
    """SLOI_A: слой, контроль и Г20а против Г19д (приращение М17 на full, без 2022, т2019; к цели и лучшей компоненте); принят ли, причина, пуст ли на горизонте."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b_, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G19d", per)
        for ryad, sl, prin in (("G20a_sg", "Сг", "принят" if dec["pr"]["prinyat"] else "не принят"), ("G20a_sg_k", "Сг контроль", "—"), ("G20a", "Г20а", "—")):
            m = m17_per(P, f"f_{ryad}", per)
            rows.append(dict(h=h, period=per, sloj=sl, ryad=ryad, osnova="G19d", m17=m, m17_osnovy=g, prirashchenie=m - g, ot_osnovy_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1), m17_luchshej=b_["m17"],
                             ot_luchshej_pct=100 * (m / b_["m17"] - 1), prinyat=prin, prichina=dec["pr"]["prichina"] if ryad == "G20a_sg" else (dec["g20a"] if ryad == "G20a" else "—"), pust_na_gorizonte="нет" if dec["izm"][h] else "да", status=STATUS))
    return rows


def g2_polnoe_strok(P: pd.DataFrame, ev: pd.DataFrame, close: pd.DataFrame) -> np.ndarray:
    """g² при полной информации (закрытие даты d строки; `krug16_a_tabl.g2_polnoe`) на строках, где tp — день гэпа события; иначе 0."""
    g = T16.g2_polnoe(P, ev, close).rename(columns={"gap": "tp"})
    m = P[["ticker", "tp"]].reset_index(drop=True).merge(g, on=["ticker", "tp"], how="left")
    return np.nan_to_num(m["g2"].to_numpy(float))


def metki_a(Pf: dict, ev: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """METKI_A: по горизонту и году даты прогноза (0 — 2017–2025): строк, помеченных, попаданий в день гэпа, помеченных строк контроля, q на конец года (на последней строке года; слой и контроль), сумма g² гэпов, попавших под метку (полное g² при закрытии даты d строки),
    сумма g² всех гэпов, не объявленных на дату прогноза (дата известности по правилу основы > d), и доля первой от второй."""
    rows = []
    for h in GOR:
        P = Pf[h].assign(g2p=g2_polnoe_strok(Pf[h], ev, close))
        for god in (0, *range(2017, 2026)):
            Q = P if god == 0 else P[P["date"].dt.year == god]
            L = Q.sort_values(["date", "ticker"], kind="stable").iloc[-1]
            m, pop = Q["sg_metka"] == 1, (Q["sg_metka"] == 1) & (Q["sg_popal"] == 1)
            s_pop, s_neob = float(Q.loc[pop, "g2p"].sum()), float(Q.loc[Q["sg_gap_neob"] == 1, "g2p"].sum())
            rows.append(dict(h=h, god=god, n_strok=len(Q), n_metka=int(m.sum()), n_popadanij=int(pop.sum()), n_metka_term_pos=int((Q["sg_term"] > 0).sum()), n_metka_kontrol=int((Q["sg_k_metka"] == 1).sum()), q_konec=float(L["sg_q"]),
                             q_konec_kontrol=float(L["sg_k_q"]), n_q=int(L["sg_n"]), a_q=int(L["sg_a"]), summa_g2_popavshih=s_pop, summa_g2_neob=s_neob, dolya_g2_neob=s_pop / s_neob if s_neob > 0 else np.nan))
    return pd.DataFrame(rows)


def znach(Pf: dict, Pt: dict) -> list:
    """Г19д и Г20а-слой против HAR-J (У-08) на full, full без 2022 и т2019 и пара Сг против Г19д (DM на d_t, плюс — слой лучше) до поправки Холма; `baza` — HAR-J или Г19д."""
    rows = [dict(r, baza="HAR-J", m17_baza=r["m17_harj"]) for r in T17.znach(Pf, Pt, ("G19d", "G20a_sg"))]
    for h in GOR:
        for per, P, god in (("full", Pf[h], (2017, 2025)), ("full_bez2022", Pf[h][Pf[h]["date"].dt.year != 2022], (2017, 2025)), ("T2019", Pt[h], (2019, 2019))):
            d = metr.d_t(P, "f_G20a_sg", "f_G19d", god)
            rows.append(dict(pravilo="G20a_sg_vs_G19d", period=per, h=h, **Z.dm(d.to_numpy(), h), m17_pravilo=metr.m17(P, "f_G20a_sg", god), m17_baza=metr.m17(P, "f_G19d", god), baza="G19d"))
    return rows


def po_godam(Pf: dict) -> pd.DataFrame:
    """PO_GODAM_A: М17 Г19д, слоя, контроля и Г20а по годам даты прогноза (2017–2025), три горизонта; приращения слоя и контроля к Г19д и вклад слоя в М17 full по году (сумма по годам = приращение full)."""
    rows = []
    for h in GOR:
        mk, v = T18.vklad_strok(Pf[h], "G19d", "G20a_sg", (2017, 2025))
        for god in range(2017, 2026):
            m = {r: metr.m17(Pf[h], f"f_{r}", (god, god)) for r in ("G19d", "G20a_sg", "G20a_sg_k", "G20a")}
            rows.append(dict(h=h, god=god, n_strok=int((Pf[h]["date"].dt.year == god).sum()), **{f"m17_{r}": m[r] for r in m}, prir_sg=m["G20a_sg"] - m["G19d"], prir_kontrol=m["G20a_sg_k"] - m["G19d"],
                             prir_g20a=m["G20a"] - m["G19d"], vklad_full_sg=float(v[(Pf[h]["date"].dt.year == god).to_numpy()[mk.to_numpy()]].sum())))
    return pd.DataFrame(rows)


def stroki_a(Pf: dict, n: int = 15) -> pd.DataFrame:
    """STROKI_A: на full по горизонту — до `n` помеченных строк со слагаемым > 0 с наибольшим выигрышем (потеря стала ниже; строк с выигрышем меньше `n` — все) и до `n` с наибольшим проигрышем (потеря выросла): прогноз и потеря QLIKE было (Г19д) / стало (Сг), g², q, c, попадание."""
    out = []
    for h in GOR:
        P = Pf[h]
        Q = P[P["sg_term"] > 0].assign(poteri_bylo=lambda x: metr.qlike(x["f_G19d"], x["rv"]), poteri_stalo=lambda x: metr.qlike(x["f_G20a_sg"], x["rv"]))
        Q = Q.assign(delta_poteri=Q["poteri_stalo"] - Q["poteri_bylo"]).sort_values("delta_poteri", kind="stable")
        for vid, S in (("vyigrysh", Q[Q["delta_poteri"] < 0].head(n)), ("proigrysh", Q[Q["delta_poteri"] > 0].tail(n).iloc[::-1])):
            out.append(pd.DataFrame(dict(h=h, vid=vid, ticker=S["ticker"], date=S["date"], tp=S["tp"], gap_proshlyj=S["sg_G"], g2=S["sg_g2"], q=S["sg_q"], c=S["dk_c"], term=S["sg_term"], popal=S["sg_popal"].astype(int), rv=S["rv"],
                                         f_bylo=S["f_G19d"], f_stalo=S["f_G20a_sg"], poteri_bylo=S["poteri_bylo"], poteri_stalo=S["poteri_stalo"], delta_poteri=S["delta_poteri"])))
    return pd.concat(out, ignore_index=True)


def period_2026(R: dict, y: dict) -> tuple:
    """PERIOD_2026_A: Г19д, слой, Г20а и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; SOSTAV_2026_A — ряды пула."""
    ryady_ = tuple((r, f"f_{r}") for r in CEPI) + tuple((k, f"f_{k}") for k in KOMP)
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
    return d, pd.DataFrame([dict(h=h, n_ryadov=len(y[h]["cols"]), ryady=" ".join(c[2:] for c in y[h]["cols"])) for h in GOR])


def ryady(R: dict, y: dict) -> dict:
    """Ряды Г19д, слоя, контроля и Г20а: full, T2019 (год 2019), Y2026 (строки 2026 года), `*_pul2026_2017_2025` × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya in ("G19d", "G20a_sg", "G20a_sg_k", "G20a"):
        col = f"f_{imya}"
        for h in GOR:
            P, Pt, Y = R["full"][h]["P"], R["T2019"][h]["P"], y[h]["P"]
            out[f"{imya}_full_h{h}"] = T8._ryad(P, col)
            out[f"{imya}_T2019_h{h}"] = T8._ryad(Pt[Pt["date"].dt.year == 2019], col)
            out[f"{imya}_Y2026_h{h}"] = T8._ryad(Y[Y["date"].dt.year == 2026], col)
            out[f"{imya}_pul2026_2017_2025_h{h}"] = T8._ryad(Y[Y["date"].dt.year <= 2025], col)
    return out


def popytki_otkrytiya(tab: dict) -> tuple:
    """Попытки и открытия листа (карточка K23A): слой и контроль на full и т2019 (REZ_A), слой на пуле 2026 года справочно."""
    r = tab["REZ_A"]
    r = r[r["pravilo"].isin(["G20a_sg", "G20a_sg_k"]) & r["period"].isin(["full", "T2019"])]
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(),
                          pometka=[POMETKA + "; контроль: годовщина сдвинута на 60 сессий вперёд" if p.endswith("_k") else STATUS for p in r["pravilo"]]))
    q = tab["PERIOD_2026_A"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"] == "G20a_sg")]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 20)
    p.insert(2, "kartochka", KARTOCHKA)
    return p, T16.otkrytiya(p, REG_DIR).assign(krug=20)


def tablicy_vse(R: dict, y: dict, komp: dict, dec: dict, ktx: dict) -> tuple:
    """Таблицы круга 20а по панелям R (full, T2019) и y (Y2026) с решением `dec` (`reshenie`); `ktx` — события и закрытия для METKI_A. Столбец `f_G20a` уже во всех панелях."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    ev = SG.sobytiya_sg(ktx["raw"], ktx["cal"], ktx["S"])
    tab = {"REZ_A": rez_vse(Pf, Pt, komp), "SLOI_A": pd.DataFrame([x for h in GOR for x in sloi_a(h, Pf[h], Pt[h], komp[h], dec)]), "METKI_A": metki_a(Pf, ev, ktx["close"]),
           "PO_GODAM_A": po_godam(Pf), "STROKI_A": stroki_a(Pf), "ZNACH_A": pd.DataFrame(Z.s_holm(znach(Pf, Pt)))}
    tab["PERIOD_2026_A"], tab["SOSTAV_2026_A"] = period_2026(R, y)
    tab["POPYTKI_k20a"], tab["OTKRYTIYA_k20a"] = popytki_otkrytiya(tab)
    return tab, ryady(R, y)


def shest_chisel(out_t) -> str:
    """Шесть чисел Г19д, слоя, контроля и Г20а (цель / факт / отклонение / к Г19д / к лучшей / статус) и без 2022 — из записанного `REZ_A.csv`."""
    r, s = pd.read_csv(out_t / "REZ_A.csv"), []
    for imya in ("G19d", "G20a_sg", "G20a_sg_k", "G20a"):
        g = r[r["pravilo"] == imya]
        s.append(f"{imya}: Число        Цель   Факт     Откл.   К Г19д   К лучш.  Статус")
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                o = r[(r["pravilo"] == "G19d") & (r["h"] == h) & (r["period"] == per)].iloc[0]["m17"]
                cel = f"{x['cel']:.3f}" if x["cel"] == x["cel"] else "  —  "
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {x['ot_celi_pct'] if x['cel'] == x['cel'] else float('nan'):+6.1f} % {100 * (x['m17'] / o - 1):+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
    return "\n".join(s)


# ---- блок чисел отчёта ----------------------------------------------------------------------------------------------------------------------------
OTCHET, METKA_OT, METKA_DO, SHIRINA = "OTCHET_A.md", "<!-- CHISLA:a -->", "<!-- /CHISLA:a -->", 60
PER_IMYA = {"full": "full", "T2019": "т2019", "full_bez2022": "б.2022"}


def _f(x, fmt: str) -> str:
    return "—" if x != x else format(x, fmt)


def blok(out_t) -> str:
    """Блок чисел отчёта из записанных таблиц `*_A.csv`: принятие, приращения к Г19д, шесть чисел четырёх рядов, метки и q по годам, доля g², значимость против HAR-J, 2026 год. Строки не шире 60 знаков."""
    import textwrap
    r, s, m, z, p = (pd.read_csv(out_t / f"{k}_A.csv") for k in ("REZ", "SLOI", "METKI", "ZNACH", "PERIOD_2026"))
    sl = s[s["ryad"] == "G20a_sg"].iloc[0]
    L = ["Принятие слоя Сг (правило К23, У-15): " + sl["prinyat"], *textwrap.wrap("Причина: " + sl["prichina"], SHIRINA), "Г20а: " + s[s["ryad"] == "G20a"].iloc[0]["prichina"], ""]
    L += ["Приращение М17 к Г19д (минус — ниже основы)", "h   ряд      full       б.2022     т2019"]
    for h in GOR:
        for ryad, nm in (("G20a_sg", "слой"), ("G20a_sg_k", "контроль"), ("G20a", "Г20а")):
            v = [s[(s["h"] == h) & (s["ryad"] == ryad) & (s["period"] == per)].iloc[0]["prirashchenie"] for per in ("full", "full_bez2022", "T2019")]
            L.append(f"h{h:<2} {nm:<8} " + " ".join(f"{x:+.6f}" for x in v))
    for imya in ("G19d", "G20a_sg", "G20a_sg_k", "G20a"):
        L += ["", f"{imya}: h период цель  факт     откл.  к Г19д"]
        for per in PER_IMYA:
            for h in GOR:
                x = r[(r["pravilo"] == imya) & (r["h"] == h) & (r["period"] == per)].iloc[0]
                o = r[(r["pravilo"] == "G19d") & (r["h"] == h) & (r["period"] == per)].iloc[0]["m17"]
                L.append(f"h{h:<2} {PER_IMYA[per]:<6} {_f(x['cel'], '.3f'):>5} {x['m17']:.6f} {_f(x['ot_celi_pct'], '+5.1f'):>6}% {100 * (x['m17'] / o - 1):+6.2f}%")
    for h in GOR:
        g = m[(m["h"] == h) & (m["god"] == 0)].iloc[0]
        L += ["", f"Метки, h{h}: год метки поп. слаг>0 q конца года", *[f"  {int(x.god)} {int(x.n_metka):>6} {int(x.n_popadanij):>4} {int(x.n_metka_term_pos):>6} {x.q_konec:.5f}" for x in m[(m["h"] == h) & (m["god"] > 0)].itertuples()],
              f"  всего {int(g.n_metka)} помеченных, {int(g.n_popadanij)} попаданий, слагаемое > 0 на {int(g.n_metka_term_pos)}", f"  контроль: {int(g.n_metka_kontrol)} помеченных, q {g.q_konec_kontrol:.5f}",
              f"  g² гэпов под меткой {g.summa_g2_popavshih:.4f}", f"  g² не объявленных гэпов {g.summa_g2_neob:.4f}; доля {_f(g.dolya_g2_neob, '.3f')}"]
    L += ["", "Против HAR-J (У-08, full): p двусторонний / HLN / Холм 3"]
    for h in GOR:
        for imya in ("G19d", "G20a_sg", "G20a_sg_vs_G19d"):
            x = z[(z["pravilo"] == imya) & (z["period"] == "full") & (z["h"] == h)].iloc[0]
            L.append(f"h{h:<2} {imya:<15} {x['p2']:.4f} {x['p2_hln']:.4f} {x['p2_holm3']:.4f}")
    L += ["", "05.01–03.02.2026 (пул 2026), М17: Г19д / слой"]
    for h in GOR:
        x = [p[(p["h"] == h) & (p["pul"] == "urezannyj") & (p["srez"] == "2026_yan_fev") & (p["ryad"] == k)].iloc[0]["m17"] for k in ("G19d", "G20a_sg")]
        L.append(f"h{h:<2} {x[0]:.6f} {x[1]:.6f}")
    return "\n".join(L)


def obnovit_otchet(out_t) -> None:
    """Пересобирает блок между метками в `OTCHET_A.md` из записанных таблиц; нет файла или меток — `FileNotFoundError`."""
    f = out_t / OTCHET
    if not f.exists() or METKA_OT not in f.read_text() or METKA_DO not in f.read_text():
        raise FileNotFoundError(f"{f}: нет файла или меток блока чисел")
    t = f.read_text()
    f.write_text(t[: t.index(METKA_OT) + len(METKA_OT)] + "\n```\n" + blok(out_t) + "\n```\n" + t[t.index(METKA_DO):])
