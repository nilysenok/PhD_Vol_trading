"""Таблицы круга 22 (К25, Z49): REZ, SLOI, USLOVIYA, PO_GODAM, STROKI, ZNACH, PERIOD_2026, SOSTAV_2026, POPYTKI_k22, OTKRYTIYA_k22 и ряды.

Имена рядов в панелях: `G7d`; `G19d` (круг 19, ступень `vtoroj`); `G21` — основа круга 22 (Г19д + Ог-ш, круг 21); `G22_ohsh`, `G22_ohn`, `G22_rssh` — слои Ох-ш, Ох-н, Рс-ш поверх Г21, `*_k` — их контроли; `G22_oh`, `G22_rs` — огибающая по HAR-J и исходный Рс поверх Г21 без условия (справочно, в принятии не участвуют);
`G22` — Г21 с принятыми слоями (ничего не принято — Г21); при принятом слое — `G22r` (Г22 + Др), `S22r` (цепочка С с Др); `K_*`, `Kr_*`, `Sr_*` — сборки (после выбора столбцы убираются).
Правило принятия (К25, У-15, не смягчено): слой ниже Г21 на full на всех непустых горизонтах, не выше на т2019 (допуск 1e-12), контроль выигрыша не даёт (М17 контроля на full не ниже М17 Г21). Сборка — `GATES_Z49.md`, чтения 4 и 9.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug10_tabl as T10, krug14_tabl as T14, krug16_a_tabl as T16, krug17_ab_tabl as T17, krug8_tabl as T8, metr, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import SREZY_2026, _srez

OUT_T, OUT_D = puti.REPO / "docs/plany/gibrid/krug_22", puti.REPO / "data/regen/gl3v_gibrid/krug_22"
REG_DIR = puti.REPO / "docs/plany/gibrid"
POMETKA, EPS, _m = T8.POMETKA, T10.EPS, T10._m
SLOI = ("ohsh", "ohn", "rssh")
NAZV = {"ohsh": "Ох-ш", "ohn": "Ох-н", "rssh": "Рс-ш", "oh": "Ох", "rs": "Рс"}
IMYA = {l: f"G22_{l}" for l in SLOI}
KONTROL = {l: f"G22_{l}_k" for l in SLOI}
SPRAV = {"oh": "G22_oh", "rs": "G22_rs"}
BEZ = {"ohsh": "oh", "ohn": "oh", "rssh": "rs", "oh": "oh", "rs": "rs"}
KOMP = ("harj", "lgbm", "xgb")
KARTOCHKA = "K25"
STATUS = {"ohsh": "слой К25 А: огибающая по HAR-J при общерыночном хвосте (широта хвоста x на дату ≥ 0,5); отбор по full и тесту 2019 на уровне семейств",
          "ohn": "слой К25 Б: огибающая по HAR-J при насыщении деревьев (оба на 99-м процентиле собственных прошлых прогнозов бумаги); отбор по full и тесту 2019 на уровне семейств",
          "rssh": "слой К25 В: расхождение компонент при общерыночном хвосте самой величины (широта хвоста s² на дату ≥ 0,5); отбор по full и тесту 2019 на уровне семейств"}
POMETKI_K = {"ohsh": "контроль Ох-ш: ряд H сдвинут на 250 строк, широта по сдвинутому ряду", "ohn": "контроль Ох-н: ряд H сдвинут на 250 строк, деревья настоящие",
             "rssh": "контроль Рс-ш: ряд s² сдвинут на 250 строк, широта по сдвинутому ряду, γ настоящая"}
POMETKA_SPR = {"oh": "справочно: огибающая по HAR-J поверх Г21 без условия", "rs": "справочно: исходный Рс поверх Г21 без условия"}


def varianty(dec=None) -> tuple:
    """Варианты REZ: Г7д, Г19д, Г21, слои и контроли, справочные без условия; при решении `dec` — Г22 (и Г22р, С22р при принятом слое)."""
    v = ("G7d", "G19d", "G21", *[x for l in SLOI for x in (IMYA[l], KONTROL[l])], *SPRAV.values())
    return v if dec is None else v + ("G22",) + (("G22r", "S22r") if dec["sb"]["sostav"] else ())


def rez_vse(Pf: dict, Pt: dict, komp: dict, var=None) -> pd.DataFrame:
    return pd.DataFrame([x for h in GOR for x in T14.rez(h, Pf[h], Pt[h], komp[h], var or varianty())])


def izmenil(Pf: dict) -> dict:
    """Слой не пуст на full горизонта: ряд отличается от Г21 больше чем на 1e-12 (относительно); ключ (слой, h)."""
    return {(l, h): bool(np.abs(Pf[h][f"f_{IMYA[l]}"].to_numpy() / Pf[h]["f_G21"].to_numpy() - 1).max() > EPS) for l in SLOI for h in GOR}


def prinyatie_sloya(rez_df: pd.DataFrame, izm: dict, l: str) -> dict:
    """Правило К25 (У-15, не смягчено) для слоя `l` поверх Г21; причина словами."""
    v, k = IMYA[l], KONTROL[l]
    hs = [h for h in GOR if izm[(l, h)]]
    full_ne = [h for h in hs if not _m(rez_df, v, h, "full") < _m(rez_df, "G21", h, "full")]
    t19 = [(h, _m(rez_df, v, h, "T2019") - _m(rez_df, "G21", h, "T2019")) for h in hs if _m(rez_df, v, h, "T2019") > _m(rez_df, "G21", h, "T2019") + EPS]
    kon = [h for h in hs if not T14.ischez(_m(rez_df, "G21", h, "full"), _m(rez_df, k, h, "full"))]
    pr = ["слой пуст на всех горизонтах"] if not hs else []
    pr += ["на full не ниже Г21: h" + ", h".join(map(str, full_ne))] if full_ne else []
    pr += ["на т2019 выше Г21: " + ", ".join(f"h{h} ({d:+.5f})" for h, d in t19)] if t19 else []
    pr += ["контроль дал выигрыш: h" + ", h".join(map(str, kon))] if kon else []
    return dict(prinyat=not pr, ne_pust_na=hs, prichina="; ".join(pr) if pr else "ниже Г21 на full на горизонтах слоя, т2019 не выше, контроль без выигрыша")


def vyigrysh(Pf: dict, prin: tuple) -> dict:
    """Суммарный выигрыш принятых слоёв на full по трём горизонтам: сумма М17 Г21 − М17 слоя (плюс — лучше)."""
    return {l: sum(m17_per(Pf[h], "f_G21", "full") - m17_per(Pf[h], f"f_{IMYA[l]}", "full") for h in GOR) for l in prin}


def kandidaty(Pf: dict, prin: tuple) -> list:
    """Составы второй части: нет принятых — []; один — он; несколько — сборка всех и слой с наибольшим суммарным выигрышем на full."""
    if len(prin) < 2:
        return [prin] if prin else []
    vy = vyigrysh(Pf, prin)
    return [prin, (max(prin, key=lambda l: vy[l]),)]


def reshenie(Pf: dict, Pt: dict, komp: dict) -> dict:
    """Решение по панелям слоёв (без Г22): {pr — принятие по слоям, izm, prin — принятые, kand — составы второй части}."""
    izm = izmenil(Pf)
    rez = rez_vse(Pf, Pt, komp, varianty())
    pr = {l: prinyatie_sloya(rez, izm, l) for l in SLOI}
    prin = tuple(l for l in SLOI if pr[l]["prinyat"])
    return dict(pr=pr, izm=izm, prin=prin, kand=kandidaty(Pf, prin))


def sborka(Pf: dict, dec: dict) -> dict:
    """Г22 из принятых слоёв: ничего — Г21; один — он; несколько — сборка, если её М17 на full не выше (1e-12) М17 каждого принятого слоя отдельно на всех горизонтах, иначе слой с наибольшим суммарным выигрышем на full."""
    prin = dec["prin"]
    if not prin:
        return dict(sostav=(), slovami="Г22 = Г21 (ни один слой не принят)", ne_huzhe=None, vyigrysh={})
    if len(prin) == 1:
        return dict(sostav=prin, slovami=f"Г22 = Г21 + {NAZV[prin[0]]}", ne_huzhe=None, vyigrysh={})
    vy, k = vyigrysh(Pf, prin), "_".join(prin)
    ok = all(m17_per(Pf[h], f"f_K_{k}", "full") <= m17_per(Pf[h], f"f_{IMYA[l]}", "full") + EPS for l in prin for h in GOR)
    if ok:
        return dict(sostav=prin, slovami="Г22 = Г21 + " + " + ".join(NAZV[l] for l in prin) + " (сборка не хуже каждого слоя отдельно на full на всех горизонтах)", ne_huzhe=True, vyigrysh=vy)
    b = max(prin, key=lambda l: vy[l])
    return dict(sostav=(b,), slovami=f"Г22 = Г21 + {NAZV[b]} (сборка хуже слоя отдельно на full; входит слой с наибольшим суммарным выигрышем)", ne_huzhe=False, vyigrysh=vy)


def ustanovit_g22(P: pd.DataFrame, sb: dict) -> None:
    """Столбцы `f_G22` (и `f_G22r`, `f_S22r` при принятом слое) панели по выбранному составу; столбцы сборок убираются."""
    if sb["sostav"]:
        n = "_".join(sb["sostav"])
        P["f_G22"], P["f_G22r"], P["f_S22r"] = (P[f"f_{p}_{n}"].to_numpy() for p in ("K", "Kr", "Sr"))
    else:
        P["f_G22"] = P["f_G21"].to_numpy()
    P.drop(columns=[c for c in P if c.startswith(("f_K_", "f_Kr_", "f_Sr_"))], inplace=True)


def sloi_tabl(h, Pf, Pt, komp, dec) -> list:
    """SLOI: слои, контроли, справочные слои и Г22 (Г22р, С22р) против Г21 (приращение М17 на full, без 2022, т2019; к цели и лучшей компоненте); принят ли, причина, пуст ли на горизонте."""
    best, rows = luchshie(komp), []
    lst = [(l, NAZV[l], IMYA[l], "принят" if dec["pr"][l]["prinyat"] else "не принят", dec["pr"][l]["prichina"], STATUS[l]) for l in SLOI]
    lst += [(l, NAZV[l] + " контроль", KONTROL[l], "—", "—", POMETKI_K[l]) for l in SLOI] + [(i, NAZV[i] + " без условия", SPRAV[i], "—", "—", POMETKA_SPR[i]) for i in SPRAV]
    lst += [("g22", "Г22", "G22", "—", dec["sb"]["slovami"], "Г21 плюс принятые слои")] + ([("g22r", "Г22р", "G22r", "—", "Г22 + Др расширенного набора", "кандидат Р"), ("s22r", "С22р", "S22r", "—", "цепочка С с Др", "кандидат С")] if dec["sb"]["sostav"] else [])
    for per in PERIODY:
        P, b_, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G21", per)
        for l, sl, ryad, prin, pri, st in lst:
            m = m17_per(P, f"f_{ryad}", per)
            rows.append(dict(h=h, period=per, sloj=sl, ryad=ryad, osnova="G21", m17=m, m17_osnovy=g, prirashchenie=m - g, ot_osnovy_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1), m17_luchshej=b_["m17"],
                             ot_luchshej_pct=100 * (m / b_["m17"] - 1), prinyat=prin, prichina=pri, pust_na_gorizonte=("нет" if dec["izm"][(l, h)] else "да") if l in SLOI else "—", status=st))
    return rows


def _dat(x) -> str:
    return " ".join(pd.to_datetime(pd.Series(sorted(x))).dt.strftime("%Y-%m-%d"))


def srabotal(P: pd.DataFrame, l: str) -> np.ndarray:
    """Строки, где слой (или вариант без условия) изменил прогноз: поправка огибающей > 0, множитель Рс ≠ 1."""
    if l in ("ohsh", "ohn", "oh"):
        return (P[f"{l}_dln"] > 0).to_numpy()
    return ((P["rssh_gamma" if l == "rssh" else "rs_gamma"] * P["rs_u"]) != 0).to_numpy()


def usloviya(Pf: dict, Pt: dict) -> pd.DataFrame:
    """USLOVIYA: по панели (`full` — ряд 2017–2025; `T2019` — ряд, обрезанный 2019 годом, на котором принимается решение: только 2019 год), слою (и варианту без условия), горизонту и году даты прогноза (0 — 2017–2025 панели full): дат ленты,
    дат с широтой ≥ 0,5 (Ох — широта x; Рс — широта s²), строк, строк срабатывания слоя и варианта без условия, доля; для Ох — строк с насыщением обоих деревьев и из них с x > τ; для 2019, 2020 и 2022 годов — перечни дат с широтой ≥ 0,5 (`daty_shirota`) и дат срабатывания хотя бы на одной строке (`daty_srab`).
    Строки панели т2019 за 2019 год считаются на данных до конца 2019 года (порог τ и процентиль — по истории до 2019), поэтому могут отличаться от строк панели full за тот же год."""
    rows = []
    for panel, PP, gody in (("full", Pf, (0, *range(2017, 2026))), ("T2019", Pt, (2019,))):
        for l in (*SLOI, "oh", "rs"):
            for h in GOR:
                P, ox = PP[h], l in ("ohsh", "ohn", "oh")
                sh, f, fb = P["oh_shx" if ox else "rs_shs"], srabotal(P, l), srabotal(P, BEZ[l])
                nas, hv = P["oh_nas"].to_numpy() > 0, P["oh_srab"].to_numpy() > 0
                for god in gody:
                    k = np.ones(len(P), bool) if god == 0 else (P["date"].dt.year == god).to_numpy()
                    dsh = P.loc[k, ["date"]].assign(w=sh[k]).groupby("date")["w"].max()
                    lst = god in (2019, 2020, 2022)
                    rows.append(dict(panel=panel, sloj=NAZV[l], h=h, god=god, n_dat=len(dsh), n_dat_shirota=int((dsh >= 0.5).sum()), n_strok=int(k.sum()), n_srab=int(f[k].sum()), n_srab_bez=int(fb[k].sum()), dolya_bez=f[k].sum() / fb[k].sum() if fb[k].sum() else np.nan,
                                     n_nas=int(nas[k].sum()) if ox else np.nan, n_nas_hvost=int((nas & hv)[k].sum()) if ox else np.nan,
                                     daty_shirota=_dat(dsh.index[dsh >= 0.5]) if lst else "", daty_srab=_dat(P.loc[k & f, "date"].unique()) if lst else ""))
    return pd.DataFrame(rows)


def po_godam(Pf: dict) -> pd.DataFrame:
    """PO_GODAM: М17 Г21, слоёв, контролей, справочных вариантов и Г22 по годам даты прогноза (2017–2025), три горизонта; приращения слоя, контроля, справочного варианта и Г22 к Г21."""
    rows = []
    for h in GOR:
        for god in range(2017, 2026):
            m = {r: metr.m17(Pf[h], f"f_{r}", (god, god)) for r in (*varianty()[1:], "G22")}
            row = dict(h=h, god=god, n_strok=int((Pf[h]["date"].dt.year == god).sum()), **{f"m17_{r}": m[r] for r in m})
            for l in SLOI:
                row |= {f"prir_{l}": m[IMYA[l]] - m["G21"], f"prir_{l}_kontrol": m[KONTROL[l]] - m["G21"]}
            rows.append(row | {f"prir_{i}": m[SPRAV[i]] - m["G21"] for i in SPRAV} | dict(prir_g22=m["G22"] - m["G21"], prir_g19d=m["G19d"] - m["G21"]))
    return pd.DataFrame(rows)


def stroki(Pf: dict, n: int = 15) -> pd.DataFrame:
    """STROKI: по каждому слою и горизонту на full — до `n` строк срабатывания с наибольшим выигрышем (потеря стала ниже) и до `n` с наибольшим проигрышем: прогноз и потеря QLIKE было (Г21) / стало (слой), широта даты, поправка; даты — текстом."""
    out = []
    for l in SLOI:
        for h in GOR:
            P = Pf[h]
            pop, ok = (P["rssh_gamma"] * P["rs_u"] if l == "rssh" else P[f"{l}_dln"]), srabotal(P, l)  # поправка в логарифме прогноза
            Q = P[ok].assign(popravka=pop[ok])
            Q = Q.assign(poteri_bylo=metr.qlike(Q["f_G21"], Q["rv"]), poteri_stalo=metr.qlike(Q[f"f_{IMYA[l]}"], Q["rv"]))
            Q = Q.assign(delta_poteri=Q["poteri_stalo"] - Q["poteri_bylo"]).sort_values("delta_poteri", kind="stable")
            for vid, S in (("vyigrysh", Q[Q["delta_poteri"] < 0].head(n)), ("proigrysh", Q[Q["delta_poteri"] > 0].tail(n).iloc[::-1])):
                out.append(pd.DataFrame(dict(sloj=NAZV[l], h=h, vid=vid, ticker=S["ticker"], date=pd.to_datetime(S["date"]).dt.strftime("%Y-%m-%d"), tp=pd.to_datetime(S["tp"]).dt.strftime("%Y-%m-%d"), shirina=S["rs_shs" if l == "rssh" else "oh_shx"],
                                             popravka=S["popravka"], rv=S["rv"], f_bylo=S["f_G21"], f_stalo=S[f"f_{IMYA[l]}"], poteri_bylo=S["poteri_bylo"], poteri_stalo=S["poteri_stalo"], delta_poteri=S["delta_poteri"])))
    return pd.concat(out, ignore_index=True)


def znach(Pf: dict, Pt: dict, dec: dict) -> list:
    """Г21, слои и Г22 (Г22р, С22р) против HAR-J (У-08) на full, full без 2022 и т2019 и пары слой (Г22, если не равен Г21) против Г21 (DM на d_t, плюс — лучше) до поправки Холма; `baza` — HAR-J или Г21."""
    g22 = ("G22", *(("G22r", "S22r") if dec["sb"]["sostav"] else ()))
    rows = [dict(r, baza="HAR-J", m17_baza=r["m17_harj"]) for r in T17.znach(Pf, Pt, ("G21", *IMYA.values(), *g22))]
    for imya in (*IMYA.values(), *(("G22",) if dec["sb"]["sostav"] else ())):
        for h in GOR:
            for per, P, god in (("full", Pf[h], (2017, 2025)), ("full_bez2022", Pf[h][Pf[h]["date"].dt.year != 2022], (2017, 2025)), ("T2019", Pt[h], (2019, 2019))):
                d = metr.d_t(P, f"f_{imya}", "f_G21", god)
                rows.append(dict(pravilo=f"{imya}_vs_G21", period=per, h=h, **Z.dm(d.to_numpy(), h), m17_pravilo=metr.m17(P, f"f_{imya}", god), m17_baza=metr.m17(P, "f_G21", god), baza="G21"))
    return rows


def ryady_2026(dec: dict) -> tuple:
    return tuple((r, f"f_{r}") for r in ("G19d", "G21", *IMYA.values(), *SPRAV.values(), "G22", *(("G22r", "S22r") if dec["sb"]["sostav"] else ()))) + tuple((k, f"f_{k}") for k in KOMP)


def period_2026(R: dict, y: dict, dec: dict) -> tuple:
    """PERIOD_2026: Г19д, Г21, слои, справочные варианты, Г22 и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; SOSTAV_2026 — ряды пула."""
    ry, rows = ryady_2026(dec), []
    for h in GOR:
        Pf, Pt, Y = R["full"][h]["P"], R["T2019"][h]["P"], y[h]["P"]
        for pul, P, sr in (("polnyj", Pf, SREZY_2026[:1]), ("urezannyj", Y, SREZY_2026)):
            for srez, god in sr:
                Q = P[(P["date"].dt.year >= god[0]) & (P["date"].dt.year <= god[1])]
                cel = CELI[("full", h)] if srez != "2026_yan_fev" else np.nan
                for ryad, col in ry:
                    m = metr.m17(Q, col, god)
                    rows.append(dict(h=h, pul=pul, srez=srez, ryad=ryad, m17=m, n_strok=int(len(Q)), cel=cel, ot_celi_pct=100 * (m / cel - 1)))
        for ryad, col in ry:
            cel, m = CELI[("T2019", h)], metr.m17(Pt, col, (2019, 2019))
            rows.append(dict(h=h, pul="polnyj", srez="t2019", ryad=ryad, m17=m, n_strok=int((Pt["date"].dt.year == 2019).sum()), cel=cel, ot_celi_pct=100 * (m / cel - 1)))
    d = pd.DataFrame(rows)
    pol = d[(d["pul"] == "polnyj") & (d["srez"] == "2017_2025")].set_index(["h", "ryad"])["m17"]
    d["ot_polnogo_pct"] = [100 * (r.m17 / pol[(r.h, r.ryad)] - 1) if (r.pul == "urezannyj" and r.srez == "2017_2025") else np.nan for r in d.itertuples()]
    return d, pd.DataFrame([dict(h=h, n_ryadov=len(y[h]["cols"]), ryady=" ".join(c[2:] for c in y[h]["cols"])) for h in GOR])


def ryady(R: dict, y: dict, dec: dict) -> dict:
    """Ряды Г19д, Г21, слоёв, контролей, справочных вариантов, Г22 (Г22р, С22р): full, T2019 (год 2019), Y2026 (строки 2026 года), `*_pul2026_2017_2025` × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya in ("G19d", "G21", *IMYA.values(), *KONTROL.values(), *SPRAV.values(), "G22", *(("G22r", "S22r") if dec["sb"]["sostav"] else ())):
        col = f"f_{imya}"
        for h in GOR:
            P, Pt, Y = R["full"][h]["P"], R["T2019"][h]["P"], y[h]["P"]
            out[f"{imya}_full_h{h}"] = T8._ryad(P, col)
            out[f"{imya}_T2019_h{h}"] = T8._ryad(Pt[Pt["date"].dt.year == 2019], col)
            out[f"{imya}_Y2026_h{h}"] = T8._ryad(Y[Y["date"].dt.year == 2026], col)
            out[f"{imya}_pul2026_2017_2025_h{h}"] = T8._ryad(Y[Y["date"].dt.year <= 2025], col)
    return out


def popytki_otkrytiya(tab: dict, dec: dict) -> tuple:
    """Попытки и открытия листа (карточка K25): слои, контроли, справочные варианты и Г22 (Г22р, С22р; только если Г22 не равен Г21) на full и т2019 (REZ), слои, справочные варианты и Г22 на пуле 2026 года справочно."""
    g22 = (("G22", "G22r", "S22r") if dec["sb"]["sostav"] else ())
    r = tab["REZ"]
    r = r[r["pravilo"].isin([*IMYA.values(), *KONTROL.values(), *SPRAV.values(), *g22]) & r["period"].isin(["full", "T2019"])]
    ps = {**{IMYA[l]: STATUS[l] for l in SLOI}, **{KONTROL[l]: POMETKA + "; " + POMETKI_K[l] for l in SLOI}, **{SPRAV[i]: POMETKA + "; " + POMETKA_SPR[i] for i in SPRAV}, **{k: POMETKA + "; Г21 плюс принятые слои" for k in g22}}
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=[ps[p] for p in r["pravilo"]]))
    q = tab["PERIOD_2026"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"].isin([*IMYA.values(), *SPRAV.values(), *g22]))]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 22)
    p.insert(2, "kartochka", KARTOCHKA)
    return p, T16.otkrytiya(p, REG_DIR).assign(krug=22)


def tablicy_vse(R: dict, y: dict, komp: dict, dec: dict) -> tuple:
    """Таблицы круга 22 по панелям R (full, T2019) и y (Y2026) с решением `dec` (`reshenie`, `sborka`); столбец `f_G22` уже во всех панелях."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    tab = {"REZ": rez_vse(Pf, Pt, komp, varianty(dec)), "SLOI": pd.DataFrame([x for h in GOR for x in sloi_tabl(h, Pf[h], Pt[h], komp[h], dec)]), "USLOVIYA": usloviya(Pf, Pt), "PO_GODAM": po_godam(Pf),
           "STROKI": stroki(Pf), "ZNACH": pd.DataFrame(Z.s_holm(znach(Pf, Pt, dec)))}
    tab["PERIOD_2026"], tab["SOSTAV_2026"] = period_2026(R, y, dec)
    tab["POPYTKI_k22"], tab["OTKRYTIYA_k22"] = popytki_otkrytiya(tab, dec)
    return tab, ryady(R, y, dec)
