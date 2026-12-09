"""Таблицы круга 16, часть А (К19, Z29): REZ_A (шесть чисел пяти цепочек и вариантов), SLOI_A (Дс и Др: приращения, правило принятия), KONTROL_A, ZNACH_A, PO_GODAM_A, PVER_A (p̂ во времени), SOBYTIYA_A, STROKI_A, POKRYTIE_A, PERIOD_2026_A, реестры и ряды пяти цепочек.

Имена рядов в панелях: `G7d`; `G16d` — Г7д с Дс; `G16r` — Г16д + Др (кандидат Р); `S16d`, `S16r` — цепочка С круга 15 на основе Г16д и Г16р; `G7d_dr` — Др поверх Г7д без Дс (справочно); `G16d_k`, `G16r_k` — контроли Дс и Др.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug10_tabl as T10, krug14_tabl as T14, krug15_tabl as T15, krug8_tabl as T8, metr, pravila_dr as DR, pravila_ds as DS, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_16"
POMETKA, EPS, _m = T8.POMETKA, T10.EPS, T10._m
CEPI = ("G7d", "G16d", "G16r", "S16d", "S16r")
VARIANTY = CEPI + ("G7d_dr", "G16d_k", "G16r_k")
STATUS = {"G16d": "уточнение дат известности по первичному раскрытию; слой выбран после просмотра 25 строк h5 — отбор по full и тесту 2019",
          "G16r": "кандидат Р: дивиденды по подтверждённой рекомендации совета директоров; ждёт владельца (У-11, У-21)",
          "S16d": "кандидат С (К18): отступление от правила принятия (по горизонтам); основа — Г16д (Дс)", "S16r": "кандидат С (К18) на основе Г16р; кандидат Р: ждёт владельца (У-11, У-21)"}
SLOI = {"Ds": ("Дс", "G16d", "G7d", "G16d_k"), "Dr": ("Др", "G16r", "G16d", "G16r_k"), "Dr_g7d": ("Др поверх Г7д", "G7d_dr", "G7d", None)}
SDSTATUS = {"Ds": "уточнение входных дат (У-19): применено независимо от знака; правило принятия — справочно", "Dr": STATUS["G16r"], "Dr_g7d": "справочно: Др поверх Г7д без Дс; " + STATUS["G16r"]}
POMETKI_K = {"G16d_k": "контроль Дс: день гэпа событий Дс на следующую сессию", "G16r_k": "контроль Др: слагаемое на строках с tp — сессия после дня гэпа по рекомендованной дате реестра"}
PROSMOTR = (("full", 0.00286), ("T2019", 0.01166))  # просмотр дирижёра 09.12 до карточки: вклад 25 строк h5 в М17 основы (К19, «Раскрытие»)


def rez_vse(Pf: dict, Pt: dict, komp: dict) -> pd.DataFrame:
    return pd.DataFrame([x for h in GOR for x in T14.rez(h, Pf[h], Pt[h], komp[h], VARIANTY)])


def izmenil(Pf: dict) -> dict:
    """Слой не пуст на full горизонта: ряд отличается от основы больше чем на 1e-12 (относительно); ключ (слой, h)."""
    return {(L, h): bool(np.abs(Pf[h][f"f_{v}"].to_numpy() / Pf[h][f"f_{b}"].to_numpy() - 1).max() > EPS) for L, (_, v, b, _k) in SLOI.items() for h in GOR}


def prinyatie(rez_df: pd.DataFrame, izm: dict) -> dict:
    """Правило К08–К17 (У-15, не смягчено): слой ниже основы на full на всех непустых горизонтах, не выше на т2019 (допуск 1e-12), контроль выигрыша не даёт (М17 контроля не ниже основы на full); причина словами."""
    out = {}
    for L, (_, v, b, k) in SLOI.items():
        hs = [h for h in GOR if izm[(L, h)]]
        full_ne = [h for h in hs if not _m(rez_df, v, h, "full") < _m(rez_df, b, h, "full")]
        t19 = [(h, _m(rez_df, v, h, "T2019") - _m(rez_df, b, h, "T2019")) for h in hs if _m(rez_df, v, h, "T2019") > _m(rez_df, b, h, "T2019") + EPS]
        kon = [h for h in hs if k and not T14.ischez(_m(rez_df, b, h, "full"), _m(rez_df, k, h, "full"))]
        pr = ["слой пуст на всех горизонтах"] if not hs else []
        pr += ["на full не ниже основы: h" + ", h".join(map(str, full_ne))] if full_ne else []
        pr += ["на т2019 выше основы: " + ", ".join(f"h{h} ({d:+.5f})" for h, d in t19)] if t19 else []
        pr += ["контроль дал выигрыш: h" + ", h".join(map(str, kon))] if kon else []
        out[L] = dict(prinyat=not pr, ne_pust_na=hs, prichina="; ".join(pr) if pr else "ниже основы на full на горизонтах слоя, т2019 не выше, контроль без выигрыша")
    return out


def sloi_a(h, Pf, Pt, komp, pr, izm) -> list:
    """SLOI_A: Дс, Др и Др поверх Г7д отдельно (приращение к своей основе, к цели, к лучшей компоненте; правило принятия с причиной; пуст ли на горизонте) и контроли."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b_, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        for L, (s, v, osn, k) in SLOI.items():
            g = m17_per(P, f"f_{osn}", per)
            for sl, ryad, prin in [(s, v, "принят" if pr[L]["prinyat"] else "не принят")] + ([(f"{s} контроль", k, "—")] if k else []):
                m = m17_per(P, f"f_{ryad}", per)
                rows.append(dict(h=h, period=per, sloj=sl, ryad=ryad, osnova=osn, m17=m, m17_osnovy=g, prirashchenie=m - g, ot_osnovy_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1),
                                 m17_luchshej=b_["m17"], ot_luchshej_pct=100 * (m / b_["m17"] - 1), prinyat=prin, prichina=pr[L]["prichina"] if prin != "—" else "—", pust_na_gorizonte="нет" if izm[(L, h)] else "да",
                                 status=SDSTATUS[L]))
    return rows


def kontrol_tabl(h, Pf, Pt) -> list:
    """KONTROL_A: М17 основы, слоя и контроля по срезам, выигрыши, «выигрыша нет» (М17 контроля не ниже основы) — Дс и Др."""
    rows = []
    for per in PERIODY:
        P = _srez(Pf, Pt, per)
        for L in ("Ds", "Dr"):
            s, v, osn, k = SLOI[L]
            g, a, c = (m17_per(P, f"f_{x}", per) for x in (osn, v, k))
            rows.append(dict(h=h, period=per, sloj=s, osnova=osn, m17_osnovy=g, m17_sloj=a, m17_kontrol=c, vyigrysh=g - a, vyigrysh_kontrol=g - c, vyigrysh_net="да" if T14.ischez(g, c) else "нет"))
    return rows


def znach(Pf: dict, Pt: dict) -> list:
    """Пять цепочек против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in CEPI:
        for h in GOR:
            c = f"f_{imya}"
            rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf[h], c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf[h], c, h, bez_2022=True)),
                     dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt[h], c, h, god=(2019, 2019)))]
    return rows


def po_godam(Pf: dict) -> pd.DataFrame:
    """PO_GODAM_A: М17 пяти цепочек по годам даты прогноза (2017–2025), три горизонта; разности Г16д − Г7д, Г16р − Г16д, С16д − Г7д, С16р − С16д."""
    rows = []
    for h in GOR:
        for god in range(2017, 2026):
            m = {r: metr.m17(Pf[h], f"f_{r}", (god, god)) for r in CEPI}
            rows.append(dict(h=h, god=god, n_strok=int((Pf[h]["date"].dt.year == god).sum()), **{f"m17_{r}": m[r] for r in CEPI}, Ds=m["G16d"] - m["G7d"], Dr=m["G16r"] - m["G16d"],
                             S16d_minus_G7d=m["S16d"] - m["G7d"], S16r_minus_S16d=m["S16r"] - m["S16d"]))
    return pd.DataFrame(rows)


def pver(S: pd.DataFrame, X_raw, cal) -> pd.DataFrame:
    """PVER_A: p̂ во времени по датам Дс — на дату известности каждой использованной рекомендации (n, a, p̂ до события, `vid` = rekomendaciya) и на дату известности её исхода (после события, `vid` = iskhod)."""
    e = DR.sobytiya_dr(S, X_raw, cal)
    rows = []
    for r in e.sort_values(["R", "ticker"]).itertuples():
        for vid, d in (("rekomendaciya", r.R), ("iskhod", r.X)):
            p, n, a = DR.phat(e, [d])
            rows.append(dict(vid=vid, data=d, ticker=r.ticker, record_date=r.record_date, gap_rek=r.gap, rek_publ_izvestno=r.R, reshenie_izvestno=r.X, rek_dps=r.dps, utverzhdena="да" if r.utv else "нет", n=int(n[0]), a=int(a[0]), phat=float(p[0])))
    return pd.DataFrame(rows).sort_values(["data", "vid"], kind="stable").reset_index(drop=True)


def stroki(P: pd.DataFrame, h: int, srez: str) -> pd.DataFrame:
    """Строки панели `P`, где изменился флаг известности Дс (`div_s_*` против `div_o_*`) или добавлено слагаемое Др: прогноз и потеря QLIKE было / стало."""
    ds = (P["div_s_gap_tp"] != P["div_o_gap_tp"]) | ((P["div_s_gap_tp"] == 1) & (np.abs(P["div_s_g2"] - P["div_o_g2"]) > EPS))  # g² вне строк гэпа цепочка не читает
    dr = P["dr_term"] > 0
    out = []
    for sl, m, a, b in (("Дс", ds, "G7d", "G16d"), ("Др", dr, "G16d", "G16r")):
        Q = P[m]
        out.append(pd.DataFrame(dict(sloj=sl, srez=srez, h=h, ticker=Q["ticker"], date=Q["date"], tp=Q["tp"], gap_tp_bylo=Q["div_o_gap_tp"], gap_tp_stalo=Q["div_s_gap_tp"], g2_bylo=Q["div_o_g2"], g2_stalo=Q["div_s_g2"],
                                     dr_g2=Q["dr_g2"], dr_phat=Q["dr_phat"], dr_term=Q["dr_term"], rv=Q["rv"], f_bylo=Q[f"f_{a}"], f_stalo=Q[f"f_{b}"], poteri_bylo=metr.qlike(Q[f"f_{a}"], Q["rv"]), poteri_stalo=metr.qlike(Q[f"f_{b}"], Q["rv"]))))
    return pd.concat(out, ignore_index=True)


def stroki_vse(Pf: dict, y: dict) -> pd.DataFrame:
    """STROKI_A: строки full и Y2026 (2026 год) по трём горизонтам; сортировка по слою, горизонту, бумаге, дате."""
    parts = [stroki(Pf[h], h, "full") for h in GOR] + [stroki(y[h]["P"][y[h]["P"]["date"].dt.year == 2026], h, "Y2026") for h in GOR]
    d = pd.concat(parts, ignore_index=True)
    return d.assign(delta_poteri=d["poteri_stalo"] - d["poteri_bylo"]).sort_values(["sloj", "h", "srez", "ticker", "date"], kind="stable").reset_index(drop=True)


def sobytiya_a(S: pd.DataFrame, st: pd.DataFrame, ktx: dict, Xb) -> pd.DataFrame:
    """SOBYTIYA_A: каждое событие фактов — подтверждено ли, прежняя и новая дата известности, использовано ли в Дс и Др, причина; число изменённых строк по горизонтам (Дс — флаг гэпа, Др — слагаемое)."""
    cal = ktx["cal"]
    rows = []
    for r in S.itertuples():
        gap = DS.EV.gap_date(r.record_date, cal)
        gdr = DS.EV.gap_date(pd.Timestamp(r.rek_reestr), cal) if r.rek_ok else pd.NaT
        nov = Xb[r.raw_i] if r.v_nabore else pd.NaT
        d = dict(ticker=r.ticker, record_date=r.record_date, dps_svod=r.dps_svod, paket=r.paket, v_nabore="да" if r.v_nabore else "нет", rek_podtv=int(r.rek_podtv), sobr_podtv=int(r.sobr_podtv),
                 stary_izv=r.stary_izv, novy_izv=nov, izmenenie_dnej=(pd.Timestamp(nov) - r.stary_izv).days if r.v_nabore else np.nan, ispolzovano_ds="да" if r.sobr_ok else "нет", ispolzovano_dr="да" if r.rek_ok else "нет",
                 gap_svod=gap, gap_rek=gdr, utverzhdena=("да" if r.rek_utv else "нет") if r.rek_ok else "—", prichina_ds=r.prichina_sobr, prichina_dr=r.prichina_rek)
        for sl, kol in (("Дс", "ds"), ("Др", "dr")):
            for h in GOR:
                q = st[(st["sloj"] == sl) & (st["h"] == h) & (st["ticker"] == r.ticker) & (st["tp"] == (gap if sl == "Дс" else gdr))]
                d[f"stroki_{kol}_h{h}"] = int(len(q)) if (r.sobr_ok if sl == "Дс" else r.rek_ok) else 0
        rows.append(d)
    t = pd.DataFrame(rows)
    for c in ("record_date", "stary_izv", "novy_izv", "gap_svod", "gap_rek"):
        t[c] = pd.to_datetime(t[c]).dt.strftime("%Y-%m-%d")  # пропуск — NaN: в файле и в памяти строка «nan» одна (NaT и «nan» сверка считала бы разными)
    return t


def g2_polnoe(P: pd.DataFrame, ev: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """Событие и строка панели: g² при полной информации — ln(1 − ΣDPS/P_d)², P_d — закрытие даты d строки (ticker, tp = день гэпа); одинаковый день гэпа — сумма выплат. Колонки: ticker, gap, g2."""
    s = ev.groupby(["ticker", "gap"], as_index=False).agg(dps=("dps", "sum"))
    m = s.merge(P[["ticker", "date", "tp"]], left_on=["ticker", "gap"], right_on=["ticker", "tp"]).merge(close.rename(columns={"close": "pd"}), on=["ticker", "date"], how="left")
    x = m["dps"] / m["pd"]
    ok = np.isfinite(x) & (x > 0) & (x < 1)
    return m.assign(g2=np.where(ok, np.log1p(-np.where(ok, x, 0.0)) ** 2, 0.0))[["ticker", "gap", "g2"]]


def pokrytie(Pf: dict, S: pd.DataFrame, ktx: dict) -> pd.DataFrame:
    """POKRYTIE_A: доля суммы g² (при полной информации; события набора, у которых есть строка с tp = день гэпа) по горизонтам h5 и h22, покрытая событиями Дс (изменили дату известности), Др (рекомендация использована) и подтверждёнными решениями."""
    ev = DS.EV.with_gap(ktx["raw"], ktx["cal"])
    ev = ev.assign(raw_i=[i for i in range(len(ktx["raw"])) if pd.notna(DS.EV.gap_date(ktx["raw"].loc[i, "record_date"], ktx["cal"]))])
    rows = []
    for h in GOR:
        g = g2_polnoe(Pf[h], ev, ktx["close"])
        w = ev.merge(g, on=["ticker", "gap"], how="inner")
        tot = float(g["g2"].sum())
        for nazv, ids in (("все события набора", set(ev["raw_i"])), ("есть строка факта", set(S["raw_i"][S["v_nabore"]])), ("решение собрания подтверждено и использовано (Дс)", set(S["raw_i"][S["sobr_ok"]])),
                          ("рекомендация использована (Др)", set(S["raw_i"][S["rek_ok"]]))):
            u = w[w["raw_i"].isin(ids)].drop_duplicates(["ticker", "gap"])
            rows.append(dict(h=h, gruppa=nazv, n_sobytij=len(ids & set(ev["raw_i"])), n_s_strokoj=len(u), summa_g2=float(u["g2"].sum()), dolya_g2=float(u["g2"].sum()) / tot if tot > 0 else np.nan, summa_g2_vseh=tot))
    return pd.DataFrame(rows)


def ryady(R: dict, y: dict) -> dict:
    """Ряды пяти цепочек: full (все строки), T2019 (год 2019), Y2026 (строки 2026 года), `*_pul2026_2017_2025` (2017–2025 на пуле 2026 года) × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya in CEPI:
        col = f"f_{imya}"
        for h in GOR:
            P, Pt, Y = R["full"][h]["P"], R["T2019"][h]["P"], y[h]["P"]
            out[f"{imya}_full_h{h}"] = T8._ryad(P, col)
            out[f"{imya}_T2019_h{h}"] = T8._ryad(Pt[Pt["date"].dt.year == 2019], col)
            out[f"{imya}_Y2026_h{h}"] = T8._ryad(Y[Y["date"].dt.year == 2026], col)
            out[f"{imya}_pul2026_2017_2025_h{h}"] = T8._ryad(Y[Y["date"].dt.year <= 2025], col)
    return out


def period_2026(R: dict, y: dict) -> tuple:
    """PERIOD_2026_A: пять цепочек и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; SOSTAV_2026_A — ряды пула."""
    ryady_ = tuple((r, f"f_{r}") for r in CEPI) + (("harj", "f_harj"), ("lgbm", "f_lgbm"), ("xgb", "f_xgb"))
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


def vid(pravilo: str) -> str:
    """Вид открытия: «основное» — четыре цепочки К19А; «контроль»; «справочно» — Др поверх Г7д; «просмотр до карточки» — первая строка листа."""
    return "контроль" if pravilo.endswith("_k") else "просмотр до карточки" if pravilo.startswith("prosmotr") else "справочно" if pravilo == "G7d_dr" else "основное"


def pometka(pravilo: str) -> str:
    if pravilo.startswith("prosmotr"):
        return "просмотр дирижёра 09.12 до карточки: 25 строк h5, где гэп известен по дате рекомендации, но не по строгому правилу; число — вклад строк в М17 основы (не М17 ряда)"
    if pravilo in POMETKI_K:
        return POMETKI_K[pravilo]
    if pravilo == "G7d_dr":
        return "справочно: Др поверх Г7д без Дс; " + STATUS["G16r"]
    return POMETKA + "; " + STATUS[pravilo]


def otkrytiya(pop: pd.DataFrame, reg_dir) -> pd.DataFrame:
    """Нарастающий счёт открытий листа с итога круга 1: пара «правило × срез» — full и T2019, число — пара × горизонт; прочие срезы не считаются."""
    k1pop, k1otk = pd.read_csv(reg_dir / "POPYTKI.csv"), pd.read_csv(reg_dir / "OTKRYTIYA.csv")
    k1 = k1pop[(k1pop["krug"] == 1) & k1pop["period"].isin(["full", "T2019"])]
    seen, last = set(zip(k1["pravilo"], k1["period"])), k1otk[k1otk["krug"] == 1].iloc[-1]
    n = {"full": int(last["nakop_pary_full"]), "T2019": int(last["nakop_pary_T2019"])}
    ch = {"full": int(last["nakop_chisla_full"]), "T2019": int(last["nakop_chisla_T2019"])}
    rows = []
    srt = pop[pop["period"].isin(["full", "T2019"])].assign(_p=lambda x: x["pravilo"].str.startswith("prosmotr")).sort_values(["_p", "period", "gorizont"], ascending=[False, True, True], kind="stable")
    for r in srt.itertuples():
        if (r.pravilo, r.period) not in seen:
            seen.add((r.pravilo, r.period))
            n[r.period] += 1
        ch[r.period] += 1
        rows.append(dict(nomer=len(rows) + 1, krug=16, pravilo=r.pravilo, vid=vid(r.pravilo), period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def popytki_otkrytiya(tab: dict, reg_dir) -> tuple:
    """Попытки и открытия листа: первая строка — просмотр дирижёра (full, T2019), затем варианты REZ_A (кроме Г7д — число уже в круге 13), цепочки на пуле 2026 года (справочно)."""
    pr = pd.DataFrame([dict(pravilo="prosmotr_dirizhera_09_12_25_strok_h5", gorizont=5, period=p, m17=v, pometka=pometka("prosmotr")) for p, v in PROSMOTR])
    r = tab["REZ_A"][tab["REZ_A"]["pravilo"] != "G7d"]
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=[pometka(p) for p in r["pravilo"]]))
    q = tab["PERIOD_2026_A"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"].isin(["G16d", "G16r", "S16d", "S16r"]))]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([pr, a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 16)
    p.insert(2, "kartochka", "K19A")
    return p, otkrytiya(p, reg_dir)


def tablicy_vse(R: dict, y: dict, komp: dict, reg_dir, ktx: dict) -> tuple:
    """Таблицы круга 16а по панелям R (full, T2019), y (Y2026), решениям `prinyatie` и событиям `ktx`."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    rez_df = rez_vse(Pf, Pt, komp)
    izm = izmenil(Pf)
    pr = prinyatie(rez_df, izm)
    S, raw = ktx["S"], ktx["raw"]
    Xb = DS.izvestnost_ds(raw, S)["announce_pit"].to_numpy()
    st = stroki_vse(Pf, y)
    tab = {"REZ_A": rez_df, "SLOI_A": pd.DataFrame([x for h in GOR for x in sloi_a(h, Pf[h], Pt[h], komp[h], pr, izm)]), "KONTROL_A": pd.DataFrame([x for h in GOR for x in kontrol_tabl(h, Pf[h], Pt[h])]),
           "ZNACH_A": pd.DataFrame(Z.s_holm(znach(Pf, Pt))), "PO_GODAM_A": po_godam(Pf), "PVER_A": pver(S, Xb, ktx["cal"]), "STROKI_A": st, "SOBYTIYA_A": sobytiya_a(S, st, ktx, Xb), "POKRYTIE_A": pokrytie(Pf, S, ktx)}
    tab["PERIOD_2026_A"], tab["SOSTAV_2026_A"] = period_2026(R, y)
    tab["POPYTKI_k16a"], tab["OTKRYTIYA_k16a"] = popytki_otkrytiya(tab, reg_dir)
    return tab, ryady(R, y)


def shest_chisel(out_t) -> str:
    """Шесть чисел пяти цепочек (цель / факт / отклонение / к Г7д / к лучшей / статус), без 2022 и планки 0–3 — из записанных `REZ_A.csv` и `ZNACH_A.csv`."""
    r, z, s = pd.read_csv(out_t / "REZ_A.csv"), pd.read_csv(out_t / "ZNACH_A.csv"), []
    for imya in CEPI:
        g = r[r["pravilo"] == imya]
        s += [f"{imya}: Число        Цель   Факт     Откл.   К Г7д    К лучш.  Статус"]
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                cel = f"{x['cel']:.3f}" if x["cel"] == x["cel"] else "  —  "
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {x['ot_celi_pct'] if x['cel'] == x['cel'] else float('nan'):+6.1f} % {x['ot_g7d_pct']:+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
        p = T15.planki(r, z, imya)
        s.append(f"{imya}: планка 0 {'да' if p['p0'] else 'нет'}; 1 {'да' if p['p1'] else 'нет'}; 2 {'да' if p['p2'] else 'нет'} (Холм 3: {'да' if p['p2_holm3'] else 'нет'}); 3: {p['p3']} из 6")
    return "\n".join(s)
