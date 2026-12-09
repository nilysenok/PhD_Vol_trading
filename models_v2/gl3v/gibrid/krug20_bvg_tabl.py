"""Таблицы круга 20, части Б, В, Г (К23, Z46): REZ_BVG, SLOI_BVG, YACHEJKI_BVG, PO_GODAM_BVG, STROKI_BVG (Сг2), ZNACH_BVG, PERIOD_2026_BVG, SOSTAV_2026_BVG, POPYTKI_k20bvg, OTKRYTIYA_k20bvg и ряды.

Имена рядов в панелях: `G7d`; `G19d` — основа (круг 19, ступень `vtoroj`); `G20b_cb`, `G20b_ek`, `G20b_sg2` — слои Цб, Эк, Сг2 поверх Г19д, `*_k` — их контроли; `K_cb_ek` … — сочетания принятых слоёв (в таблицы идёт только выбранное); `G20` — Г20 (основа плюс принятые слои; ничего не принято — Г19д).
Правило принятия (К23, У-15, не смягчено): слой ниже Г19д на full на всех непустых горизонтах, не выше на т2019 (допуск 1e-12), контроль выигрыша не даёт (М17 контроля на full не ниже М17 Г19д). Сборка нескольких принятых слоёв и запасное правило — `GATES_Z46.md`, чтение 7.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug10_tabl as T10, krug14_tabl as T14, krug16_a_tabl as T16, krug17_ab_tabl as T17, krug18_a_tabl as T18, krug8_tabl as T8, metr, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_20"
REG_DIR = puti.REPO / "docs/plany/gibrid"
POMETKA, EPS, _m = T8.POMETKA, T10.EPS, T10._m
SLOI = ("cb", "ek", "sg2")
NAZV = {"cb": "Цб", "ek": "Эк", "sg2": "Сг2"}
IMYA = {l: f"G20b_{l}" for l in SLOI}
KONTROL = {l: f"G20b_{l}_k" for l in SLOI}
KOMP = ("harj", "lgbm", "xgb")
KARTOCHKA = "K23BVG"
STATUS = {"cb": "слой К23 Б: дни плановых заседаний Банка России (известны на d по дате публикации календаря); отбор по full и тесту 2019 на уровне семейств",
          "ek": "слой К23 В: дни квартальной экспирации срочных контрактов (фактические дни, перенос — по дате объявления); отбор по full и тесту 2019 на уровне семейств",
          "sg2": "слой К23 Г: сезонное слагаемое q·c·g² прошлогоднего события (g² — строка h1 в день гэпа); отбор по full и тесту 2019 на уровне семейств, после просмотра части А"}
POMETKI_K = {"cb": "контроль Цб: дни заседаний сдвинуты на 5 сессий вперёд", "ek": "контроль Эк: дни экспирации сдвинуты на 5 сессий вперёд", "sg2": "контроль Сг2: годовщина сдвинута на 60 сессий вперёд"}


def kombi_imya(prin) -> str:
    return "K_" + "_".join(prin)


def varianty(g20: bool = True) -> tuple:
    return ("G7d", "G19d", *[x for l in SLOI for x in (IMYA[l], KONTROL[l])]) + (("G20",) if g20 else ())


def rez_vse(Pf: dict, Pt: dict, komp: dict, var=None) -> pd.DataFrame:
    return pd.DataFrame([x for h in GOR for x in T14.rez(h, Pf[h], Pt[h], komp[h], var or varianty())])


def izmenil(Pf: dict) -> dict:
    """Слой не пуст на full горизонта: ряд отличается от Г19д больше чем на 1e-12 (относительно); ключ (слой, h)."""
    return {(l, h): bool(np.abs(Pf[h][f"f_{IMYA[l]}"].to_numpy() / Pf[h]["f_G19d"].to_numpy() - 1).max() > EPS) for l in SLOI for h in GOR}


def prinyatie_sloya(rez_df: pd.DataFrame, izm: dict, l: str) -> dict:
    """Правило К23 (У-15, не смягчено) для слоя `l`; причина словами."""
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


def sborka(Pf: dict, prin: tuple) -> dict:
    """Г20 из принятых слоёв `prin` (порядок Цб, Эк, Сг2): ничего — Г19д; один — он; несколько — сочетание, если его М17 на full не выше (1e-12) М17 каждого принятого слоя отдельно на всех горизонтах,
    иначе слой с наибольшим выигрышем на h22 full (М17 Г19д − М17 слоя). {imya — столбец, slovami, ne_huzhe — проверка сочетания или None, vyigrysh_h22}."""
    if not prin:
        return dict(imya="G19d", slovami="Г20 = Г19д (ни один слой не принят)", ne_huzhe=None, vyigrysh_h22={})
    if len(prin) == 1:
        return dict(imya=IMYA[prin[0]], slovami=f"Г20 = Г19д + {NAZV[prin[0]]}", ne_huzhe=None, vyigrysh_h22={})
    vy = {l: m17_per(Pf[22], "f_G19d", "full") - m17_per(Pf[22], f"f_{IMYA[l]}", "full") for l in prin}
    k = kombi_imya(prin)
    ok = all(m17_per(Pf[h], f"f_{k}", "full") <= m17_per(Pf[h], f"f_{IMYA[l]}", "full") + EPS for l in prin for h in GOR)
    if ok:
        return dict(imya=k, slovami="Г20 = Г19д + " + " + ".join(NAZV[l] for l in prin) + " (сборка не хуже каждого слоя отдельно на full на всех горизонтах)", ne_huzhe=True, vyigrysh_h22=vy)
    b = max(prin, key=lambda l: vy[l])
    return dict(imya=IMYA[b], slovami=f"Г20 = Г19д + {NAZV[b]} (сборка хуже слоя отдельно на full; входит слой с наибольшим выигрышем на h22)", ne_huzhe=False, vyigrysh_h22=vy)


def reshenie(Pf: dict, Pt: dict, komp: dict) -> dict:
    """Решение по панелям (без столбца Г20): {pr — принятие по слоям, izm, prin — принятые, sb — сборка (`sborka`)}."""
    izm = izmenil(Pf)
    rez = rez_vse(Pf, Pt, komp, varianty(False))
    pr = {l: prinyatie_sloya(rez, izm, l) for l in SLOI}
    prin = tuple(l for l in SLOI if pr[l]["prinyat"])
    return dict(pr=pr, izm=izm, prin=prin, sb=sborka(Pf, prin))


def sloi_bvg(h, Pf, Pt, komp, dec) -> list:
    """SLOI_BVG: слой, контроль и Г20 против Г19д (приращение М17 на full, без 2022, т2019; к цели и лучшей компоненте); принят ли, причина, пуст ли на горизонте."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b_, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G19d", per)
        lst = [(l, NAZV[l], IMYA[l], "принят" if dec["pr"][l]["prinyat"] else "не принят", dec["pr"][l]["prichina"], STATUS[l]) for l in SLOI]
        lst += [(l, NAZV[l] + " контроль", KONTROL[l], "—", "—", POMETKI_K[l]) for l in SLOI] + [("g20", "Г20", "G20", "—", dec["sb"]["slovami"], "Г19д плюс принятые слои")]
        for l, sl, ryad, prin, pri, st in lst:
            m = m17_per(P, f"f_{ryad}", per)
            rows.append(dict(h=h, period=per, sloj=sl, ryad=ryad, osnova="G19d", m17=m, m17_osnovy=g, prirashchenie=m - g, ot_osnovy_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1), m17_luchshej=b_["m17"], ot_luchshej_pct=100 * (m / b_["m17"] - 1),
                             prinyat=prin, prichina=pri, pust_na_gorizonte=("нет" if dec["izm"][(l, h)] else "да") if l in SLOI else "—", status=st))
    return rows


def _god_p(Pf, h, y):
    P26 = y[h]["P"]
    return [(0, Pf[h]), *[(g, Pf[h][Pf[h]["date"].dt.year == g]) for g in range(2017, 2026)], (2026, P26[P26["date"].dt.year == 2026])]


def yachejki(Pf: dict, y: dict) -> pd.DataFrame:
    """YACHEJKI_BVG: по слою, горизонту и году (0 — 2017–2025; 2026 — строки 05.01–03.02.2026 пула 2026 года). Цб и Эк: строк, строк ячейки (после исключения гэпа и выходных), строк контроля, множитель ячейки (среднее, минимум, максимум), среднее число известных строк,
    множитель на последней строке ячейки года (шагом вперёд на конец года; дата и число известных строк тут же). Сг2: помеченных строк, строк со слагаемым > 0, попаданий, q и n, a на конец года (последняя строка года), помеченных строк контроля и q контроля."""
    rows = []
    for h in GOR:
        for god, P in _god_p(Pf, h, y):
            for l in ("cb", "ek"):
                Q = P[P[f"{l}_yach"] > 0]
                z = Q.sort_values(["date", "ticker"], kind="stable").iloc[-1] if len(Q) else None
                rows.append(dict(sloj=NAZV[l], h=h, god=god, n_strok=len(P), n_yachejki=len(Q), n_kontrol=int((P[f"{l}_yach_k"] > 0).sum()), mnozhitel_sred=float(Q[f"{l}_m"].mean()) if len(Q) else np.nan, mnozhitel_min=float(Q[f"{l}_m"].min()) if len(Q) else np.nan,
                                 mnozhitel_max=float(Q[f"{l}_m"].max()) if len(Q) else np.nan, n_izv_sred=float(Q[f"{l}_n"].mean()) if len(Q) else np.nan, mnozhitel_posl=float(z[f"{l}_m"]) if z is not None else np.nan,
                                 data_posl=z["date"].strftime("%Y-%m-%d") if z is not None else np.nan, n_posl=int(z[f"{l}_n"]) if z is not None else np.nan))
            L = P.sort_values(["date", "ticker"], kind="stable").iloc[-1]
            rows.append(dict(sloj="Сг2", h=h, god=god, n_strok=len(P), n_metka=int((P["sg2_metka"] == 1).sum()), n_term_pos=int((P["sg2_term"] > 0).sum()), n_popadanij=int(((P["sg2_metka"] == 1) & (P["sg2_popal"] == 1)).sum()), q_konec=float(L["sg2_q"]), n_q=int(L["sg2_n"]),
                             a_q=int(L["sg2_a"]), n_kontrol=int((P["sg2_k_metka"] == 1).sum()), q_konec_kontrol=float(L["sg2_k_q"])))
    return pd.DataFrame(rows)


def znach(Pf: dict, Pt: dict, dec: dict) -> list:
    """Г19д, слои и Г20 против HAR-J (У-08) на full, full без 2022 и т2019; пары слой (и Г20, если не равен Г19д) против Г19д (DM на d_t, плюс — лучше) до поправки Холма; `baza` — HAR-J или Г19д."""
    imena = ("G19d", *IMYA.values(), "G20")
    rows = [dict(r, baza="HAR-J", m17_baza=r["m17_harj"]) for r in T17.znach(Pf, Pt, imena)]
    for imya in (*IMYA.values(), *(("G20",) if dec["sb"]["imya"] != "G19d" else ())):
        for h in GOR:
            for per, P, god in (("full", Pf[h], (2017, 2025)), ("full_bez2022", Pf[h][Pf[h]["date"].dt.year != 2022], (2017, 2025)), ("T2019", Pt[h], (2019, 2019))):
                d = metr.d_t(P, f"f_{imya}", "f_G19d", god)
                rows.append(dict(pravilo=f"{imya}_vs_G19d", period=per, h=h, **Z.dm(d.to_numpy(), h), m17_pravilo=metr.m17(P, f"f_{imya}", god), m17_baza=metr.m17(P, "f_G19d", god), baza="G19d"))
    return rows


def po_godam(Pf: dict) -> pd.DataFrame:
    """PO_GODAM_BVG: М17 Г19д, слоёв, контролей и Г20 по годам даты прогноза (2017–2025), три горизонта; приращения к Г19д и вклад слоя в М17 full по году (сумма по годам = приращение full)."""
    rows = []
    for h in GOR:
        vk = {l: T18.vklad_strok(Pf[h], "G19d", IMYA[l], (2017, 2025)) for l in SLOI}
        for god in range(2017, 2026):
            m = {r: metr.m17(Pf[h], f"f_{r}", (god, god)) for r in varianty()[1:]}
            row = dict(h=h, god=god, n_strok=int((Pf[h]["date"].dt.year == god).sum()), **{f"m17_{r}": m[r] for r in m})
            for l in SLOI:
                mk, v = vk[l]
                row |= {f"prir_{l}": m[IMYA[l]] - m["G19d"], f"prir_{l}_kontrol": m[KONTROL[l]] - m["G19d"], f"vklad_full_{l}": float(v[(Pf[h]["date"].dt.year == god).to_numpy()[mk.to_numpy()]].sum())}
            rows.append(row | dict(prir_g20=m["G20"] - m["G19d"]))
    return pd.DataFrame(rows)


def _tekst(x) -> pd.Series:
    return pd.to_datetime(x).dt.strftime("%Y-%m-%d")


def stroki_sg2(Pf: dict, n: int = 15) -> pd.DataFrame:
    """STROKI_BVG (Сг2): на full по горизонту — до `n` помеченных строк со слагаемым > 0 с наибольшим выигрышем (потеря стала ниже) и до `n` с наибольшим проигрышем: прогноз и потеря QLIKE было (Г19д) / стало (Сг2), g², q, c, попадание; даты — текстом."""
    out = []
    for h in GOR:
        Q = Pf[h][Pf[h]["sg2_term"] > 0]
        Q = Q.assign(poteri_bylo=metr.qlike(Q["f_G19d"], Q["rv"]), poteri_stalo=metr.qlike(Q["f_G20b_sg2"], Q["rv"]))
        Q = Q.assign(delta_poteri=Q["poteri_stalo"] - Q["poteri_bylo"]).sort_values("delta_poteri", kind="stable")
        for vid, S in (("vyigrysh", Q[Q["delta_poteri"] < 0].head(n)), ("proigrysh", Q[Q["delta_poteri"] > 0].tail(n).iloc[::-1])):
            out.append(pd.DataFrame(dict(h=h, vid=vid, ticker=S["ticker"], date=_tekst(S["date"]), tp=_tekst(S["tp"]), gap_proshlyj=_tekst(S["sg2_G"]), g2=S["sg2_g2"], q=S["sg2_q"], c=S["dk_c"], term=S["sg2_term"], popal=S["sg2_popal"].astype(int), rv=S["rv"],
                                         f_bylo=S["f_G19d"], f_stalo=S["f_G20b_sg2"], poteri_bylo=S["poteri_bylo"], poteri_stalo=S["poteri_stalo"], delta_poteri=S["delta_poteri"])))
    return pd.concat(out, ignore_index=True)


def period_2026(R: dict, y: dict) -> tuple:
    """PERIOD_2026_BVG: Г19д, слои, Г20 и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; SOSTAV_2026_BVG — ряды пула."""
    ryady_ = tuple((r, f"f_{r}") for r in ("G19d", *IMYA.values(), "G20")) + tuple((k, f"f_{k}") for k in KOMP)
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


def ryady(R: dict, y: dict, dec: dict) -> dict:
    """Ряды Г19д, слоёв, контролей и Г20: full, T2019 (год 2019), Y2026 (строки 2026 года), `*_pul2026_2017_2025` × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya in ("G19d", *IMYA.values(), *KONTROL.values(), "G20"):
        col = f"f_{imya}"
        for h in GOR:
            P, Pt, Y = R["full"][h]["P"], R["T2019"][h]["P"], y[h]["P"]
            out[f"{imya}_full_h{h}"] = T8._ryad(P, col)
            out[f"{imya}_T2019_h{h}"] = T8._ryad(Pt[Pt["date"].dt.year == 2019], col)
            out[f"{imya}_Y2026_h{h}"] = T8._ryad(Y[Y["date"].dt.year == 2026], col)
            out[f"{imya}_pul2026_2017_2025_h{h}"] = T8._ryad(Y[Y["date"].dt.year <= 2025], col)
    return out


def popytki_otkrytiya(tab: dict, dec: dict) -> tuple:
    """Попытки и открытия листа (карточка K23BVG): слои, контроли и Г20 (если не равен Г19д) на full и т2019 (REZ_BVG), слои и Г20 на пуле 2026 года справочно."""
    g20 = ("G20",) if dec["sb"]["imya"] != "G19d" else ()
    r = tab["REZ_BVG"]
    r = r[r["pravilo"].isin([*IMYA.values(), *KONTROL.values(), *g20]) & r["period"].isin(["full", "T2019"])]
    ps = {**{IMYA[l]: STATUS[l] for l in SLOI}, **{KONTROL[l]: POMETKA + "; " + POMETKI_K[l] for l in SLOI}, "G20": POMETKA + "; Г19д плюс принятые слои"}
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=[ps[p] for p in r["pravilo"]]))
    q = tab["PERIOD_2026_BVG"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"].isin([*IMYA.values(), *g20]))]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 20)
    p.insert(2, "kartochka", KARTOCHKA)
    return p, T16.otkrytiya(p, REG_DIR).assign(krug=20)


def tablicy_vse(R: dict, y: dict, komp: dict, dec: dict) -> tuple:
    """Таблицы круга 20, части Б–Г по панелям R (full, T2019) и y (Y2026) с решением `dec` (`reshenie`); столбец `f_G20` уже во всех панелях."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    tab = {"REZ_BVG": rez_vse(Pf, Pt, komp), "SLOI_BVG": pd.DataFrame([x for h in GOR for x in sloi_bvg(h, Pf[h], Pt[h], komp[h], dec)]), "YACHEJKI_BVG": yachejki(Pf, y), "PO_GODAM_BVG": po_godam(Pf),
           "STROKI_BVG": stroki_sg2(Pf), "ZNACH_BVG": pd.DataFrame(Z.s_holm(znach(Pf, Pt, dec)))}
    tab["PERIOD_2026_BVG"], tab["SOSTAV_2026_BVG"] = period_2026(R, y)
    tab["POPYTKI_k20bvg"], tab["OTKRYTIYA_k20bvg"] = popytki_otkrytiya(tab, dec)
    return tab, ryady(R, y, dec)


def shest_chisel(out_t) -> str:
    """Шесть чисел Г19д, слоёв, контролей и Г20 (цель / факт / отклонение / к Г19д / к лучшей / статус) и без 2022 — из записанного `REZ_BVG.csv`."""
    r, s = pd.read_csv(out_t / "REZ_BVG.csv"), []
    for imya in ("G19d", *[x for l in SLOI for x in (IMYA[l], KONTROL[l])], "G20"):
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
OTCHET, METKA_OT, METKA_DO, SHIRINA = "OTCHET_BVG.md", "<!-- CHISLA:bvg -->", "<!-- /CHISLA:bvg -->", 60
PER_IMYA = {"full": "full", "T2019": "т2019", "full_bez2022": "б.2022"}


def _f(x, fmt: str) -> str:
    return "—" if x != x else format(x, fmt)


def _shest(r: pd.DataFrame, imya: str) -> list:
    L = ["", f"{imya}: h период цель  факт     откл.  к Г19д"]
    for per in PER_IMYA:
        for h in GOR:
            x = r[(r["pravilo"] == imya) & (r["h"] == h) & (r["period"] == per)].iloc[0]
            o = r[(r["pravilo"] == "G19d") & (r["h"] == h) & (r["period"] == per)].iloc[0]["m17"]
            L.append(f"h{h:<2} {PER_IMYA[per]:<6} {_f(x['cel'], '.3f'):>5} {x['m17']:.6f} {_f(x['ot_celi_pct'], '+5.1f'):>6}% {100 * (x['m17'] / o - 1):+6.2f}%")
    return L


def _mnozhiteli(ya: pd.DataFrame, l: str) -> list:
    L = ["", f"Множитель {NAZV[l]} на конец года / известных строк", "год    h1          h5          h22"]
    for god in (*range(2017, 2026), 2026):
        v = [ya[(ya["sloj"] == NAZV[l]) & (ya["h"] == h) & (ya["god"] == god)].iloc[0] for h in GOR]
        L.append(f"{god} " + " ".join(f"{_f(x['mnozhitel_posl'], '.4f')}/{_f(x['n_posl'], '.0f'):>4}" for x in v))
    t = [ya[(ya["sloj"] == NAZV[l]) & (ya["h"] == h) & (ya["god"] == 0)].iloc[0] for h in GOR]
    return L + ["строк ячейки 2017–2025: " + ", ".join(f"h{h} {int(x['n_yachejki'])}" for h, x in zip(GOR, t)), "строк контроля: " + ", ".join(f"h{h} {int(x['n_kontrol'])}" for h, x in zip(GOR, t))]


def blok(out_t) -> str:
    """Блок чисел отчёта из записанных таблиц `*_BVG.csv`: принятие слоёв, приращения к Г19д, шесть чисел Г19д, слоёв и Г20, множители Цб и Эк по годам, метки Сг2, значимость против HAR-J, 2026 год. Строки не шире 60 знаков."""
    import textwrap
    r, s, ya, z, p = (pd.read_csv(out_t / f"{k}_BVG.csv") for k in ("REZ", "SLOI", "YACHEJKI", "ZNACH", "PERIOD_2026"))
    L = []
    for l in SLOI:
        x = s[(s["ryad"] == IMYA[l]) & (s["h"] == 1) & (s["period"] == "full")].iloc[0]
        L += [f"{NAZV[l]} (правило К23, У-15): " + x["prinyat"], *textwrap.wrap("Причина: " + x["prichina"], SHIRINA)]
    L += textwrap.wrap(s[s["ryad"] == "G20"].iloc[0]["prichina"], SHIRINA) + ["", "Приращение М17 к Г19д (минус — ниже основы)", "h   ряд      full       б.2022     т2019"]
    for h in GOR:
        for ryad, nm in [(x, n) for l in SLOI for x, n in ((IMYA[l], NAZV[l]), (KONTROL[l], NAZV[l] + " к."))] + [("G20", "Г20")]:
            v = [s[(s["h"] == h) & (s["ryad"] == ryad) & (s["period"] == per)].iloc[0]["prirashchenie"] for per in ("full", "full_bez2022", "T2019")]
            L.append(f"h{h:<2} {nm:<8} " + " ".join(f"{x:+.6f}" for x in v))
    for imya in ("G19d", *IMYA.values(), "G20"):
        L += _shest(r, imya)
    for l in ("cb", "ek"):
        L += _mnozhiteli(ya, l)
    for h in GOR:
        m = ya[(ya["sloj"] == "Сг2") & (ya["h"] == h)]
        g = m[m["god"] == 0].iloc[0]
        L += ["", f"Сг2, h{h}: год метки поп. слаг>0 q конца года", *[f"  {int(x.god)} {int(x.n_metka):>6} {int(x.n_popadanij):>4} {int(x.n_term_pos):>6} {x.q_konec:.5f}" for x in m[m["god"] > 0].itertuples()],
              f"  всего {int(g.n_metka)} помеченных, {int(g.n_popadanij)} попаданий, слагаемое > 0 на {int(g.n_term_pos)}", f"  контроль: {int(g.n_kontrol)} помеченных, q {g.q_konec_kontrol:.5f}"]
    L += ["", "Против HAR-J (У-08, full) и пары против Г19д:", "p двусторонний / HLN / Холм 3"]
    for h in GOR:
        for imya in ("G19d", *IMYA.values(), "G20", *[f"{x}_vs_G19d" for x in IMYA.values()]):
            x = z[(z["pravilo"] == imya) & (z["period"] == "full") & (z["h"] == h)].iloc[0]
            L.append(f"h{h:<2} {imya:<16} {x['p2']:.4f} {x['p2_hln']:.4f} {x['p2_holm3']:.4f}")
    L += ["", "05.01–03.02.2026 (пул 2026), М17: Г19д / Цб / Эк / Сг2 / Г20"]
    for h in GOR:
        x = [p[(p["h"] == h) & (p["pul"] == "urezannyj") & (p["srez"] == "2026_yan_fev") & (p["ryad"] == k)].iloc[0]["m17"] for k in ("G19d", *IMYA.values(), "G20")]
        L.append(f"h{h:<2} " + " ".join(f"{v:.6f}" for v in x))
    return "\n".join(L)


def obnovit_otchet(out_t) -> None:
    """Пересобирает блок между метками в `OTCHET_BVG.md` из записанных таблиц; нет файла или меток — `FileNotFoundError`."""
    f = out_t / OTCHET
    if not f.exists() or METKA_OT not in f.read_text() or METKA_DO not in f.read_text():
        raise FileNotFoundError(f"{f}: нет файла или меток блока чисел")
    t = f.read_text()
    f.write_text(t[: t.index(METKA_OT) + len(METKA_OT)] + "\n```\n" + blok(out_t) + "\n```\n" + t[t.index(METKA_DO):])
