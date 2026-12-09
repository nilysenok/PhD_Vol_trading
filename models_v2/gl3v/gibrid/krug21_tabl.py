"""Таблицы круга 21 (К24, Z48): REZ, SLOI, SHIROTA, PO_GODAM, STROKI, ZNACH, PERIOD_2026, SOSTAV_2026, POPYTKI_k21, OTKRYTIYA_k21 и ряды.

Имена рядов в панелях: `G7d`; `G19d` — основа (круг 19, ступень `vtoroj`); `G21_ogsh`, `G21_ogu`, `G21_lpsh` — слои Ог-ш, Ог-у, Лп-ш поверх Г19д, `*_k` — их контроли; `G21_og`, `G21_lp` — исходные Ог и Лп поверх Г19д без условия (справочно, в принятии не участвуют);
`G21` — Г19д с принятыми слоями (ничего не принято — Г19д); при принятом слое — `G21r` (Г21 + Др), `S21r` (цепочка С с Др); `K_*`, `Kr_*`, `Sr_*` — сборки (после выбора столбцы убираются).
Правило принятия (К24, У-15, не смягчено): слой ниже Г19д на full на всех непустых горизонтах, не выше на т2019 (допуск 1e-12), контроль выигрыша не даёт (М17 контроля на full не ниже М17 Г19д). Сборка нескольких принятых — `GATES_Z48.md`, чтение 7.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug10_tabl as T10, krug14_tabl as T14, krug16_a_tabl as T16, krug17_ab_tabl as T17, krug8_tabl as T8, metr, pravila_shir as SH, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import SREZY_2026, _srez

OUT_T, OUT_D = puti.REPO / "docs/plany/gibrid/krug_21", puti.REPO / "data/regen/gl3v_gibrid/krug_21"
REG_DIR = puti.REPO / "docs/plany/gibrid"
POMETKA, EPS, _m = T8.POMETKA, T10.EPS, T10._m
SLOI = ("ogsh", "ogu", "lpsh")
NAZV = {"ogsh": "Ог-ш", "ogu": "Ог-у", "lpsh": "Лп-ш"}
IMYA = {l: f"G21_{l}" for l in SLOI}
KONTROL = {l: f"G21_{l}_k" for l in SLOI}
ISHODNYE = {"og": "G21_og", "lp": "G21_lp"}
ISHODNYJ = {"ogsh": "og", "ogu": "og", "lpsh": "lp"}
NAZV_ISH = {"og": "Ог", "lp": "Лп"}
KOMP = ("harj", "lgbm", "xgb")
KARTOCHKA = "K24"
STATUS = {"ogsh": "слой К24 А: огибающая короткого горизонта только при общерыночном хвосте (широта хвоста x на дату ≥ 0,5); отбор по full и тесту 2019 на уровне семейств",
          "ogu": "слой К24 Б: огибающая короткого горизонта только при устойчивом хвосте (хвост у бумаги две известные даты прогноза подряд); отбор по full и тесту 2019 на уровне семейств",
          "lpsh": "слой К24 В: поправка на разброс ошибок только при общерыночном хвосте (широта хвоста v на дату ≥ 0,5); отбор по full и тесту 2019 на уровне семейств"}
POMETKI_K = {"ogsh": "контроль Ог-ш: ряд S сдвинут на 250 строк, широта по сдвинутому ряду", "ogu": "контроль Ог-у: ряд S сдвинут на 250 строк, устойчивость по сдвинутому ряду",
             "lpsh": "контроль Лп-ш: множитель и ряд v сдвинуты на 250 дат, широта по сдвинутому ряду"}
POMETKA_ISH = {"og": "справочно: исходный Ог поверх Г19д без условия", "lp": "справочно: исходный Лп поверх Г19д без условия"}


def varianty(dec=None) -> tuple:
    """Варианты таблицы REZ: Г7д, Г19д, слои и контроли, исходные Ог и Лп; при решении `dec` — Г21 (и Г21р, С21р при принятом слое)."""
    v = ("G7d", "G19d", *[x for l in SLOI for x in (IMYA[l], KONTROL[l])], *ISHODNYE.values())
    return v if dec is None else v + ("G21",) + (("G21r", "S21r") if dec["sb"]["sostav"] else ())


def rez_vse(Pf: dict, Pt: dict, komp: dict, var=None) -> pd.DataFrame:
    return pd.DataFrame([x for h in GOR for x in T14.rez(h, Pf[h], Pt[h], komp[h], var or varianty())])


def izmenil(Pf: dict) -> dict:
    """Слой не пуст на full горизонта: ряд отличается от Г19д больше чем на 1e-12 (относительно); ключ (слой, h)."""
    return {(l, h): bool(np.abs(Pf[h][f"f_{IMYA[l]}"].to_numpy() / Pf[h]["f_G19d"].to_numpy() - 1).max() > EPS) for l in SLOI for h in GOR}


def prinyatie_sloya(rez_df: pd.DataFrame, izm: dict, l: str) -> dict:
    """Правило К24 (У-15, не смягчено) для слоя `l`; причина словами."""
    v, k = IMYA[l], KONTROL[l]
    hs = [h for h in GOR if izm[(l, h)]]
    full_ne = [h for h in hs if not _m(rez_df, v, h, "full") < _m(rez_df, "G19d", h, "full")]
    t19 = [(h, _m(rez_df, v, h, "T2019") - _m(rez_df, "G19d", h, "T2019")) for h in hs if _m(rez_df, v, h, "T2019") > _m(rez_df, "G19d", h, "T2019") + EPS]
    kon = [h for h in hs if not T14.ischez(_m(rez_df, "G19d", h, "full"), _m(rez_df, k, h, "full"))]
    pr = ["слой пуст на всех горизонтах"] if not hs else []
    pr += ["на full не ниже Г19д: h" + ", h".join(map(str, full_ne))] if full_ne else []
    pr += ["на т2019 выше Г19д: " + ", ".join(f"h{h} ({d:+.5f})" for h, d in t19)] if t19 else []
    pr += ["контроль дал выигрыш: h" + ", h".join(map(str, kon))] if kon else []
    return dict(prinyat=not pr, ne_pust_na=hs, prichina="; ".join(pr) if pr else "ниже Г19д на full на горизонтах слоя, т2019 не выше, контроль без выигрыша")


def vyigrysh_h22(Pf: dict, prin: tuple) -> dict:
    """Выигрыш принятых слоёв на h22 full: М17 Г19д − М17 слоя (плюс — лучше)."""
    return {l: m17_per(Pf[22], "f_G19d", "full") - m17_per(Pf[22], f"f_{IMYA[l]}", "full") for l in prin}


def kandidaty(Pf: dict, prin: tuple) -> list:
    """Составы, которые считаются во второй части: нет принятых — []; один — он; несколько — сборка всех и слой с наибольшим выигрышем на h22 full."""
    if not prin:
        return []
    if len(prin) == 1:
        return [prin]
    vy = vyigrysh_h22(Pf, prin)
    return [prin, (max(prin, key=lambda l: vy[l]),)]


def reshenie(Pf: dict, Pt: dict, komp: dict) -> dict:
    """Решение по панелям слоёв (без Г21): {pr — принятие по слоям, izm, prin — принятые, kand — составы второй части}."""
    izm = izmenil(Pf)
    rez = rez_vse(Pf, Pt, komp, varianty())
    pr = {l: prinyatie_sloya(rez, izm, l) for l in SLOI}
    prin = tuple(l for l in SLOI if pr[l]["prinyat"])
    return dict(pr=pr, izm=izm, prin=prin, kand=kandidaty(Pf, prin))


def sborka(Pf: dict, dec: dict) -> dict:
    """Г21 из принятых слоёв: ничего — Г19д; один — он; несколько — сборка, если её М17 на full не выше (1e-12) М17 каждого принятого слоя отдельно на всех горизонтах (столбцы `f_K_*` — вторая часть), иначе слой с наибольшим выигрышем на h22 full.
    {sostav, slovami, ne_huzhe — проверка сборки или None, vyigrysh_h22}."""
    prin = dec["prin"]
    if not prin:
        return dict(sostav=(), slovami="Г21 = Г19д (ни один слой не принят)", ne_huzhe=None, vyigrysh_h22={})
    if len(prin) == 1:
        return dict(sostav=prin, slovami=f"Г21 = Г19д + {NAZV[prin[0]]}", ne_huzhe=None, vyigrysh_h22={})
    vy, k = vyigrysh_h22(Pf, prin), "_".join(prin)
    ok = all(m17_per(Pf[h], f"f_K_{k}", "full") <= m17_per(Pf[h], f"f_{IMYA[l]}", "full") + EPS for l in prin for h in GOR)
    if ok:
        return dict(sostav=prin, slovami="Г21 = Г19д + " + " + ".join(NAZV[l] for l in prin) + " (сборка не хуже каждого слоя отдельно на full на всех горизонтах)", ne_huzhe=True, vyigrysh_h22=vy)
    b = max(prin, key=lambda l: vy[l])
    return dict(sostav=(b,), slovami=f"Г21 = Г19д + {NAZV[b]} (сборка хуже слоя отдельно на full; входит слой с наибольшим выигрышем на h22)", ne_huzhe=False, vyigrysh_h22=vy)


def ustanovit_g21(P: pd.DataFrame, sb: dict) -> None:
    """Столбцы `f_G21` (и `f_G21r`, `f_S21r` при принятом слое) панели по выбранному составу; столбцы сборок убираются."""
    if sb["sostav"]:
        n = "_".join(sb["sostav"])
        P["f_G21"], P["f_G21r"], P["f_S21r"] = (P[f"f_{p}_{n}"].to_numpy() for p in ("K", "Kr", "Sr"))
    else:
        P["f_G21"] = P["f_G19d"].to_numpy()
    P.drop(columns=[c for c in P if c.startswith(("f_K_", "f_Kr_", "f_Sr_"))], inplace=True)


def sloi_tabl(h, Pf, Pt, komp, dec) -> list:
    """SLOI: слои, контроли, исходные слои и Г21 (Г21р, С21р) против Г19д (приращение М17 на full, без 2022, т2019; к цели и лучшей компоненте); принят ли, причина, пуст ли на горизонте."""
    best, rows = luchshie(komp), []
    lst = [(l, NAZV[l], IMYA[l], "принят" if dec["pr"][l]["prinyat"] else "не принят", dec["pr"][l]["prichina"], STATUS[l]) for l in SLOI]
    lst += [(l, NAZV[l] + " контроль", KONTROL[l], "—", "—", POMETKI_K[l]) for l in SLOI] + [(i, NAZV_ISH[i] + " исходный", ISHODNYE[i], "—", "—", POMETKA_ISH[i]) for i in ISHODNYE]
    lst += [("g21", "Г21", "G21", "—", dec["sb"]["slovami"], "Г19д плюс принятые слои")] + ([("g21r", "Г21р", "G21r", "—", "Г21 + Др расширенного набора", "кандидат Р"), ("s21r", "С21р", "S21r", "—", "цепочка С с Др", "кандидат С")] if dec["sb"]["sostav"] else [])
    for per in PERIODY:
        P, b_, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G19d", per)
        for l, sl, ryad, prin, pri, st in lst:
            m = m17_per(P, f"f_{ryad}", per)
            rows.append(dict(h=h, period=per, sloj=sl, ryad=ryad, osnova="G19d", m17=m, m17_osnovy=g, prirashchenie=m - g, ot_osnovy_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1), m17_luchshej=b_["m17"],
                             ot_luchshej_pct=100 * (m / b_["m17"] - 1), prinyat=prin, prichina=pri, pust_na_gorizonte=("нет" if dec["izm"][(l, h)] else "да") if l in SLOI else "—", status=st))
    return rows


def _dat(x) -> str:
    return " ".join(pd.to_datetime(pd.Series(sorted(x))).dt.strftime("%Y-%m-%d"))


def shirota(Pf: dict) -> pd.DataFrame:
    """SHIROTA: по слою, горизонту и году даты прогноза (0 — 2017–2025): дат ленты, дат с широтой ≥ 0,5, строк, строк срабатывания слоя против строк срабатывания исходного слоя и их доля; для 2019 и 2022 годов — перечни дат
    с широтой ≥ 0,5 (`daty_shirota`) и дат, где слой сработал хотя бы на одной строке (`daty_srab`). Ог на h1 пуст (нули)."""
    rows = []
    for l in SLOI:
        for h in GOR:
            P = Pf[h]
            sh = P["lp_shv"] if l == "lpsh" else P["og_shx"]
            fired = ((P["lpsh_m"] - 1).abs() > 0) if l == "lpsh" else (P[f"{l}_dln"] > 0)
            isx = ((P["lp_m"] - 1).abs() > 0) if l == "lpsh" else (P["og_dln"] > 0)
            for god in (0, *range(2017, 2026)):
                k = np.ones(len(P), bool) if god == 0 else (P["date"].dt.year == god).to_numpy()
                dsh = P.loc[k, ["date"]].assign(w=sh[k]).groupby("date")["w"].max()
                n_f, n_i = int(fired[k].sum()), int(isx[k].sum())
                rows.append(dict(sloj=NAZV[l], h=h, god=god, n_dat=len(dsh), n_dat_shirota=int((dsh >= SH.POROG).sum()), n_strok=int(k.sum()), n_srab=n_f, n_srab_ishodnyj=n_i, dolya_ishodnogo=n_f / n_i if n_i else np.nan,
                                 daty_shirota=_dat(dsh.index[dsh >= SH.POROG]) if god in (2019, 2022) else "", daty_srab=_dat(P.loc[k & fired.to_numpy(), "date"].unique()) if god in (2019, 2022) else ""))
    return pd.DataFrame(rows)


def po_godam(Pf: dict) -> pd.DataFrame:
    """PO_GODAM: М17 Г19д, слоёв, контролей, исходных Ог и Лп и Г21 по годам даты прогноза (2017–2025), три горизонта; приращения слоя, контроля, исходного слоя и Г21 к Г19д."""
    rows = []
    for h in GOR:
        for god in range(2017, 2026):
            m = {r: metr.m17(Pf[h], f"f_{r}", (god, god)) for r in (*varianty()[1:], "G21")}
            row = dict(h=h, god=god, n_strok=int((Pf[h]["date"].dt.year == god).sum()), **{f"m17_{r}": m[r] for r in m})
            for l in SLOI:
                row |= {f"prir_{l}": m[IMYA[l]] - m["G19d"], f"prir_{l}_kontrol": m[KONTROL[l]] - m["G19d"]}
            rows.append(row | {f"prir_{i}": m[ISHODNYE[i]] - m["G19d"] for i in ISHODNYE} | dict(prir_g21=m["G21"] - m["G19d"]))
    return pd.DataFrame(rows)


def stroki(Pf: dict, n: int = 15) -> pd.DataFrame:
    """STROKI: по каждому слою и горизонту на full — до `n` строк срабатывания слоя с наибольшим выигрышем (потеря стала ниже) и до `n` с наибольшим проигрышем: прогноз и потеря QLIKE было (Г19д) / стало (слой), широта даты, поправка; даты — текстом."""
    out = []
    for l in SLOI:
        for h in (1, 5, 22) if l == "lpsh" else (5, 22):
            P = Pf[h]
            Q = P[((P["lpsh_m"] - 1).abs() > 0) if l == "lpsh" else (P[f"{l}_dln"] > 0)]
            Q = Q.assign(poteri_bylo=metr.qlike(Q["f_G19d"], Q["rv"]), poteri_stalo=metr.qlike(Q[f"f_{IMYA[l]}"], Q["rv"]))
            Q = Q.assign(delta_poteri=Q["poteri_stalo"] - Q["poteri_bylo"]).sort_values("delta_poteri", kind="stable")
            for vid, S in (("vyigrysh", Q[Q["delta_poteri"] < 0].head(n)), ("proigrysh", Q[Q["delta_poteri"] > 0].tail(n).iloc[::-1])):
                out.append(pd.DataFrame(dict(sloj=NAZV[l], h=h, vid=vid, ticker=S["ticker"], date=pd.to_datetime(S["date"]).dt.strftime("%Y-%m-%d"), tp=pd.to_datetime(S["tp"]).dt.strftime("%Y-%m-%d"), shirina=S["lp_shv"] if l == "lpsh" else S["og_shx"],
                                             popravka=np.log(S["lpsh_m"]) if l == "lpsh" else S[f"{l}_dln"], rv=S["rv"], f_bylo=S["f_G19d"], f_stalo=S[f"f_{IMYA[l]}"], poteri_bylo=S["poteri_bylo"], poteri_stalo=S["poteri_stalo"], delta_poteri=S["delta_poteri"])))
    return pd.concat(out, ignore_index=True)


def znach(Pf: dict, Pt: dict, dec: dict) -> list:
    """Г19д, слои и Г21 (Г21р, С21р) против HAR-J (У-08) на full, full без 2022 и т2019 и пары слой (Г21, если не равен Г19д) против Г19д (DM на d_t, плюс — лучше) до поправки Холма; `baza` — HAR-J или Г19д."""
    g21 = ("G21", *(("G21r", "S21r") if dec["sb"]["sostav"] else ()))
    rows = [dict(r, baza="HAR-J", m17_baza=r["m17_harj"]) for r in T17.znach(Pf, Pt, ("G19d", *IMYA.values(), *g21))]
    for imya in (*IMYA.values(), *(("G21",) if dec["sb"]["sostav"] else ())):
        for h in GOR:
            for per, P, god in (("full", Pf[h], (2017, 2025)), ("full_bez2022", Pf[h][Pf[h]["date"].dt.year != 2022], (2017, 2025)), ("T2019", Pt[h], (2019, 2019))):
                d = metr.d_t(P, f"f_{imya}", "f_G19d", god)
                rows.append(dict(pravilo=f"{imya}_vs_G19d", period=per, h=h, **Z.dm(d.to_numpy(), h), m17_pravilo=metr.m17(P, f"f_{imya}", god), m17_baza=metr.m17(P, "f_G19d", god), baza="G19d"))
    return rows


def _ryady_2026(dec: dict) -> tuple:
    return tuple((r, f"f_{r}") for r in ("G19d", *IMYA.values(), *ISHODNYE.values(), "G21", *(("G21r", "S21r") if dec["sb"]["sostav"] else ()))) + tuple((k, f"f_{k}") for k in KOMP)


def period_2026(R: dict, y: dict, dec: dict) -> tuple:
    """PERIOD_2026: Г19д, слои, исходные Ог и Лп, Г21 и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; SOSTAV_2026 — ряды пула."""
    ryady_, rows = _ryady_2026(dec), []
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


def ryady(R: dict, y: dict, dec: dict) -> dict:
    """Ряды Г19д, слоёв, контролей, исходных слоёв, Г21 (Г21р, С21р): full, T2019 (год 2019), Y2026 (строки 2026 года), `*_pul2026_2017_2025` × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya in ("G19d", *IMYA.values(), *KONTROL.values(), *ISHODNYE.values(), "G21", *(("G21r", "S21r") if dec["sb"]["sostav"] else ())):
        col = f"f_{imya}"
        for h in GOR:
            P, Pt, Y = R["full"][h]["P"], R["T2019"][h]["P"], y[h]["P"]
            out[f"{imya}_full_h{h}"] = T8._ryad(P, col)
            out[f"{imya}_T2019_h{h}"] = T8._ryad(Pt[Pt["date"].dt.year == 2019], col)
            out[f"{imya}_Y2026_h{h}"] = T8._ryad(Y[Y["date"].dt.year == 2026], col)
            out[f"{imya}_pul2026_2017_2025_h{h}"] = T8._ryad(Y[Y["date"].dt.year <= 2025], col)
    return out


def popytki_otkrytiya(tab: dict, dec: dict) -> tuple:
    """Попытки и открытия листа (карточка K24): слои, контроли, исходные слои и Г21 (Г21р, С21р; Г21 — если не равен Г19д) на full и т2019 (REZ), слои, исходные слои и Г21 на пуле 2026 года справочно."""
    g21 = (("G21", "G21r", "S21r") if dec["sb"]["sostav"] else ())
    r = tab["REZ"]
    r = r[r["pravilo"].isin([*IMYA.values(), *KONTROL.values(), *ISHODNYE.values(), *g21]) & r["period"].isin(["full", "T2019"])]
    ps = {**{IMYA[l]: STATUS[l] for l in SLOI}, **{KONTROL[l]: POMETKA + "; " + POMETKI_K[l] for l in SLOI}, **{ISHODNYE[i]: POMETKA + "; " + POMETKA_ISH[i] for i in ISHODNYE},
          **{k: POMETKA + "; Г19д плюс принятые слои" for k in g21}}
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=[ps[p] for p in r["pravilo"]]))
    q = tab["PERIOD_2026"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"].isin([*IMYA.values(), *ISHODNYE.values(), *g21]))]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 21)
    p.insert(2, "kartochka", KARTOCHKA)
    return p, T16.otkrytiya(p, REG_DIR).assign(krug=21)


def tablicy_vse(R: dict, y: dict, komp: dict, dec: dict) -> tuple:
    """Таблицы круга 21 по панелям R (full, T2019) и y (Y2026) с решением `dec` (`reshenie`, `sborka`); столбец `f_G21` уже во всех панелях."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    tab = {"REZ": rez_vse(Pf, Pt, komp, varianty(dec)), "SLOI": pd.DataFrame([x for h in GOR for x in sloi_tabl(h, Pf[h], Pt[h], komp[h], dec)]), "SHIROTA": shirota(Pf), "PO_GODAM": po_godam(Pf),
           "STROKI": stroki(Pf), "ZNACH": pd.DataFrame(Z.s_holm(znach(Pf, Pt, dec)))}
    tab["PERIOD_2026"], tab["SOSTAV_2026"] = period_2026(R, y, dec)
    tab["POPYTKI_k21"], tab["OTKRYTIYA_k21"] = popytki_otkrytiya(tab, dec)
    return tab, ryady(R, y, dec)
