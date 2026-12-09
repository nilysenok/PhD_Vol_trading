"""Таблицы круга 18, часть А (К21, Z36): SOBYTIYA_A, PROHODY_A, STROKI_A, RAZLOZHENIE_A, LESTNICA_A, POKRYTIE_A, PVER_A, REZ_A, SLOI_A, KONTROL_A, ZNACH_A, PO_GODAM_A, PERIOD_2026_A, POPYTKI_k18a, OTKRYTIYA_k18a и ряды четырёх цепочек.

Имена вариантов в панелях: `G7d`; `G17d`, `G17r`, `S17d`, `S17r` — ступень 1 лестницы (три прохода, прежние правила; побитно равны рядам круга 17); `G18d` (Г7д с Дс на фактах четырёх проходов с уточнениями У-25, У-26, нечисловой размер),
`G18r` (= Г18д + Др, кандидат Р), `S18d`, `S18r` — цепочка С круга 15 на Г18д и Г18р; контроли `G18d_k` (Дс), `G18r_k` (Др).
Разложение приращения М17 по строкам: М17 = среднее по 17 бумагам среднего потерь бумаги, поэтому Δ М17 = Σ по строкам Δпотери / (17·n_бумаги) — делится по строкам точно.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.m17 import N_TICKERS
from . import krug10_tabl as T10, krug14_tabl as T14, krug15_tabl as T15, krug16_a_tabl as T16, krug17_ab_tabl as T17, krug8_tabl as T8, metr, pravila_ds as DS, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_18"
K17_T = puti.REPO / "docs/plany/gibrid/krug_17"
POMETKA, EPS, _m = T8.POMETKA, T10.EPS, T10._m
CEPI = ("G18d", "G18r", "S18d", "S18r")
K17 = ("G17d", "G17r", "S17d", "S17r")
VARIANTY = ("G7d", "G17d", "G17r", *CEPI[:2], "G18d_k", "G18r_k", *CEPI[2:])
SLOI = {"Ds": ("Дс", "G18d", "G7d", "G18d_k"), "Dr": ("Др", "G18r", "G18d", "G18r_k"), "Ds17": ("Дс против круга 17", "G18d", "G17d", None), "Dr17": ("Др против круга 17", "G18r", "G17r", None)}
STATUS = {"G18d": "уточнение дат известности по первичному раскрытию, четыре прохода фактов, уточнения У-25 и У-26; слой выбран после просмотра 25 строк h5 — отбор по full и тесту 2019",
          "G18r": "кандидат Р: дивиденды по подтверждённой рекомендации совета директоров; ждёт владельца (У-11, У-21)",
          "S18d": "кандидат С (К18): отступление от правила принятия (по горизонтам); основа — Г18д", "S18r": "кандидат С (К18) на основе Г18р; кандидат Р: ждёт владельца (У-11, У-21)"}
SDSTATUS = {"Ds": "уточнение входных дат (У-19): применено независимо от знака; правило принятия — справочно", "Dr": STATUS["G18r"], "Ds17": "справочно: приращение четвёртого прохода и уточнений против круга 17",
            "Dr17": "справочно: приращение четвёртого прохода и уточнений против круга 17; " + STATUS["G18r"]}
POMETKI_K = {"G18d_k": "контроль Дс: день гэпа событий Дс на следующую сессию", "G18r_k": "контроль Др: слагаемое на строках с tp — сессия после дня гэпа по рекомендованной дате реестра"}
ETAPY = {2: "У-25", 3: "У-26", 4: "нечисловой размер", 5: "четвёртый проход"}
SRAVN_S = ["sobr_ok", "sobr_izv", "rek_ok", "rek_izv", "rek_utv", "rek_dps", "rek_reestr"]


def ds_maska(P: pd.DataFrame) -> pd.Series:
    """Строки, где изменился флаг известности Дс (`div_s_*` против `div_o_*`); g² вне строк гэпа цепочка не читает."""
    return (P["div_s_gap_tp"] != P["div_o_gap_tp"]) | ((P["div_s_gap_tp"] == 1) & (np.abs(P["div_s_g2"] - P["div_o_g2"]) > EPS))


def stroki(P: pd.DataFrame, h: int, srez: str) -> pd.DataFrame:
    """Строки панели `P`, где изменился флаг известности Дс или добавлено слагаемое Др: прогноз и потеря QLIKE было / стало (Дс — Г7д → Г18д; Др — Г18д → Г18р)."""
    out = []
    for sl, m, a, b in (("Дс", ds_maska(P), "G7d", "G18d"), ("Др", P["dr_term"] > 0, "G18d", "G18r")):
        Q = P[m]
        out.append(pd.DataFrame(dict(sloj=sl, srez=srez, h=h, ticker=Q["ticker"], date=Q["date"], tp=Q["tp"], gap_tp_bylo=Q["div_o_gap_tp"], gap_tp_stalo=Q["div_s_gap_tp"], g2_bylo=Q["div_o_g2"], g2_stalo=Q["div_s_g2"],
                                     dr_g2=Q["dr_g2"], dr_phat=Q["dr_phat"], dr_term=Q["dr_term"], rv=Q["rv"], f_bylo=Q[f"f_{a}"], f_stalo=Q[f"f_{b}"], poteri_bylo=metr.qlike(Q[f"f_{a}"], Q["rv"]), poteri_stalo=metr.qlike(Q[f"f_{b}"], Q["rv"]))))
    return pd.concat(out, ignore_index=True)


def novoe_k17(st: pd.DataFrame) -> pd.DataFrame:
    """Пометка «новое против круга 17»: строки нет в `krug_17/STROKI_A.csv` (ключ слой, срез, h, бумага, дата) либо потеря «стало» отличается больше чем на 1e-12; `v_k17` — строка в круге 17 была."""
    old = pd.read_csv(K17_T / "STROKI_A.csv", parse_dates=["date"])[["sloj", "srez", "h", "ticker", "date", "poteri_stalo"]].rename(columns=dict(poteri_stalo="poteri_stalo_k17"))
    m = st.merge(old, on=["sloj", "srez", "h", "ticker", "date"], how="left")
    net = m["poteri_stalo_k17"].isna()
    return m.assign(v_k17=np.where(net, "нет", "да"), novoe_k17=np.where(net | ((m["poteri_stalo"] - m["poteri_stalo_k17"]).abs() > EPS), "да", "нет"))


def stroki_vse(Pf: dict, y: dict) -> pd.DataFrame:
    """STROKI_A: строки full и Y2026 (2026 год) по трём горизонтам; сортировка по слою, горизонту, бумаге, дате; пометка «новое против круга 17»."""
    parts = [stroki(Pf[h], h, "full") for h in GOR] + [stroki(y[h]["P"][y[h]["P"]["date"].dt.year == 2026], h, "Y2026") for h in GOR]
    d = pd.concat(parts, ignore_index=True)
    d = d.assign(delta_poteri=d["poteri_stalo"] - d["poteri_bylo"]).sort_values(["sloj", "h", "srez", "ticker", "date"], kind="stable").reset_index(drop=True)
    return novoe_k17(d)


def vklad_strok(P: pd.DataFrame, a: str, b: str, god: tuple) -> tuple:
    """(маска строк, вклад строки в М17(b) − М17(a)): Δпотери / (17·n бумаги) на строках окна, где есть оба прогноза; сумма вкладов = М17(b) − М17(a)."""
    La, Lb = metr.poteri(P, f"f_{a}"), metr.poteri(P, f"f_{b}")
    m = metr.okno(P, god) & La.notna() & Lb.notna()
    n = P.loc[m, "ticker"].map(P.loc[m, "ticker"].value_counts())
    return m, ((Lb - La)[m] / (N_TICKERS * n))


def razlozhenie_tabl(R1: dict, R5: dict) -> pd.DataFrame:
    """RAZLOZHENIE_A: приращение М17 цепочки к Г7д на full и т2019 по горизонтам = «помеченные строки» (строки `STROKI_A` цепочки: флаг Дс изменён либо слагаемое Др > 0) + «пересчёт оценок» (все прочие строки: прогноз меняется только через
    пересчитанные шагом вперёд веса, c, множители). В помеченных строках изменение включает и пересчёт (без второго счёта не отделить). Цепочки: Г17д и Г17р (ступень 1), Г18д и Г18р."""
    rows = []
    for R, nazv, imya in ((R1, "G17d", "G18d"), (R1, "G17r", "G18r"), (R5, "G18d", "G18d"), (R5, "G18r", "G18r")):
        for per, kl, god in (("full", "full", (2017, 2025)), ("T2019", "T2019", (2019, 2019))):
            for h in GOR:
                P = R[kl][h]["P"]
                m, v = vklad_strok(P, "G7d", imya, god)
                mk = ds_maska(P) | ((P["dr_term"] > 0) if imya.endswith("r") else False)
                mk = mk[m]
                tot = m17_per(P, f"f_{imya}", per) - m17_per(P, "f_G7d", per)
                a, b = float(v[mk].sum()), float(v[~mk].sum())
                if abs(a + b - tot) > 1e-12:
                    raise ValueError(f"разложение {nazv} h{h} {per}: {a + b:.3e} против {tot:.3e}")
                rows.append(dict(ryad=nazv, h=h, period=per, prirashchenie=tot, pomechennye=a, pereschet_otsenok=b, dolya_pomechennyh=a / tot if tot else np.nan, n_strok=int(m.sum()), n_pomechennyh=int(mk.sum()),
                                 n_izmenilos_bolshe_1e12=int((np.abs(metr.poteri(P, f"f_{imya}")[m] - metr.poteri(P, "f_G7d")[m]) > EPS).sum())))
    return pd.DataFrame(rows)


def lestnica_chisla(R: dict) -> dict:
    """М17 ряда `G18d` и `G18r` ступени (имена в панели — итоговые) и Г7д: {(ряд, срез, h): м17} по срезам full, full_bez2022, т2019."""
    out = {}
    for h in GOR:
        for per in PERIODY:
            P = _srez(R["full"][h]["P"], R["T2019"][h]["P"], per)
            for imya in ("G7d", "G18d", "G18r"):
                out[(imya, per, h)] = m17_per(P, f"f_{imya}", per)
    return out


def lestnica_tabl(steps: list) -> pd.DataFrame:
    """LESTNICA_A: по ступеням (номер, описание, число проходов, уточнения, число событий в Дс и Др, шесть чисел основной и кандидата Р и без 2022) — М17, приращение к предыдущей ступени, к Г7д, к цели. Ступени 2–4 считаются тем же кодом, что итог."""
    rows, prev = [], {}
    for s in steps:
        for (imya, per, h), m in s["chisla"].items():
            if imya == "G7d":
                continue
            g7, cel = s["chisla"][("G7d", per, h)], CELI.get((per, h), np.nan)
            rows.append(dict(stupen=s["nomer"], opisanie=s["opisanie"], prohodov=s["prohodov"], u25=int(s["u"].u25), u26=int(s["u"].u26), nechisl=int(s["u"].nechisl), n_ds=s["n_ds"], n_dr=s["n_dr"],
                             ryad=imya, h=h, period=per, m17=m, ot_predydushchej=m - prev[(imya, per, h)] if (imya, per, h) in prev else np.nan, ot_g7d=m - g7, cel=cel, ot_celi_pct=100 * (m / cel - 1) if cel == cel else np.nan,
                             ravna_predydushchej="да" if (imya, per, h) in prev and m == prev[(imya, per, h)] else "нет"))
        prev = s["chisla"]
    return pd.DataFrame(rows)


def prohody_a(S: pd.DataFrame) -> pd.DataFrame:
    """PROHODY_A: по проходам — событий запрошено (в файлах прохода), новых (впервые), подтверждено рекомендаций и решений, использовано в Др и Дс (проход-источник группы); строка «итого» — события и использование после сведения."""
    inn = lambda s, p: s.fillna("").astype(str).str.split(",").map(lambda x: str(p) in x)
    rows = []
    for p in (1, 2, 3, 4):
        rows.append(dict(prohod=str(p), zaprosheno=int(inn(S["prohody"], p).sum()), novyh=int((S["prohody"].astype(str).str.split(",").str[0] == str(p)).sum()), podtv_rek=int(inn(S["rek_podtv_prohody"], p).sum()),
                         podtv_sobr=int(inn(S["sobr_podtv_prohody"], p).sum()), ispolzovano_dr=int((S["rek_ok"] & (S["rek_prohod"] == p)).sum()), ispolzovano_ds=int((S["sobr_ok"] & (S["sobr_prohod"] == p)).sum())))
    rows.append(dict(prohod="itogo", zaprosheno=len(S), novyh=len(S), podtv_rek=int(S["rek_podtv"].sum()), podtv_sobr=int(S["sobr_podtv"].sum()), ispolzovano_dr=int(S["rek_ok"].sum()), ispolzovano_ds=int(S["sobr_ok"].sum())))
    return pd.DataFrame(rows)


def stupen_izmeneniya(Ss: list) -> list:
    """По событиям итоговой таблицы `Ss[-1]`: на какой ступени лестницы событие впервые изменилось (дата известности, использование, утверждённость): «» — не менялось с ступени 1; «новое: четвёртый проход» — события нет в ступенях 1–4."""
    kl = lambda S: [(t, str(r)[:10], round(float(d), 9)) for t, r, d in zip(S["ticker"], S["record_date"], S["dps_svod"])]
    ind = [{k: i for i, k in enumerate(kl(S))} for S in Ss]
    fin, out = Ss[-1], []
    for i, k in enumerate(kl(fin)):
        if k not in ind[0]:
            out.append("новое: четвёртый проход")
            continue
        prev, st = Ss[0].iloc[ind[0][k]], ""
        for j in range(1, len(Ss)):
            cur = Ss[j].iloc[ind[j][k]]
            if any(not ((pd.isna(prev[c]) and pd.isna(cur[c])) or prev[c] == cur[c]) for c in SRAVN_S):
                st = ETAPY[j + 1]
                break
            prev = cur
        out.append(st)
    return out


def sobytiya(S: pd.DataFrame, st: pd.DataFrame, ktx: dict, Xb, Ss: list) -> pd.DataFrame:
    """SOBYTIYA_A: события четырёх проходов (`krug16_a_tabl.sobytiya_a`) + проходы, проход-источник групп, расхождения, У-23, нечисловые размеры, дата известности по Дс в круге 17 и её изменение, ступень лестницы, на которой событие изменилось."""
    t = T16.sobytiya_a(S, st, ktx, Xb)
    for c in (*T17.EXTRA_S, "rek_dps_tekst", "sobr_dps_tekst"):
        t[c] = S[c].to_numpy()
    for c in ("rashozhdenie_rek", "rashozhdenie_sobr", "rek_podtv_prohody", "sobr_podtv_prohody", "rek_dps_tekst", "sobr_dps_tekst"):
        t[c] = t[c].replace("", np.nan)
    t["u23"] = np.where(t["u23"].astype(bool), "да", "нет")
    old = pd.read_csv(K17_T / "SOBYTIYA_A.csv")
    kl = lambda d: list(zip(d["ticker"], d["record_date"].astype(str), d["dps_svod"].astype(float).round(9)))
    m = dict(zip(kl(old), old["novy_izv"]))
    t["novy_izv_k17"] = [m.get(k, np.nan) for k in kl(t)]
    t["izmenenie_k17_dnej"] = (pd.to_datetime(t["novy_izv"]) - pd.to_datetime(t["novy_izv_k17"])).dt.days
    t["stupen_izmeneniya"] = pd.Series(stupen_izmeneniya(Ss), index=t.index).replace("", np.nan)  # пусто — в файле и в памяти одинаково (NaN)
    return t


def sloi_a(h, Pf, Pt, komp, pr, izm) -> list:
    """SLOI_A: Дс и Др (приращение к своей основе, к цели, к лучшей компоненте; правило принятия с причиной; пуст ли на горизонте) и контроли; справочно — Г18д против Г17д и Г18р против Г17р."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b_, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        for L, (s, v, osn, k) in SLOI.items():
            g = m17_per(P, f"f_{osn}", per)
            prin = ("принят" if pr[L]["prinyat"] else ("справочно" if L == "Ds" else "не принят")) if L in pr else "—"
            prich = pr[L]["prichina"] if L in pr else "справочно: правило принятия к этой паре не применяется"
            for sl, ryad, p_, pc, st in [(s, v, prin, prich, SDSTATUS[L])] + ([(f"{s} контроль", k, "—", "—", POMETKI_K[k])] if k else []):
                m = m17_per(P, f"f_{ryad}", per)
                rows.append(dict(h=h, period=per, sloj=sl, ryad=ryad, osnova=osn, m17=m, m17_osnovy=g, prirashchenie=m - g, ot_osnovy_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1), m17_luchshej=b_["m17"],
                                 ot_luchshej_pct=100 * (m / b_["m17"] - 1), prinyat=p_, prichina=pc, pust_na_gorizonte=("нет" if izm[(L, h)] else "да") if L in izm else "—", status=st))
    return rows


def izmenil(Pf: dict) -> dict:
    """Слой не пуст на full горизонта: ряд отличается от основы больше чем на 1e-12 (относительно); ключ (слой, h); только Дс и Др."""
    return {(L, h): bool(np.abs(Pf[h][f"f_{v}"].to_numpy() / Pf[h][f"f_{b}"].to_numpy() - 1).max() > EPS) for L, (_, v, b, _k) in SLOI.items() if _k for h in GOR}


def prinyatie(rez_df: pd.DataFrame, izm: dict) -> dict:
    """Правило К08–К21 (У-15, не смягчено): слой ниже основы на full на всех непустых горизонтах, не выше на т2019 (допуск 1e-12), контроль выигрыша не даёт (М17 контроля не ниже основы на full); причина словами."""
    out = {}
    for L, (_, v, b, k) in SLOI.items():
        if not k:
            continue
        hs = [h for h in GOR if izm[(L, h)]]
        full_ne = [h for h in hs if not _m(rez_df, v, h, "full") < _m(rez_df, b, h, "full")]
        t19 = [(h, _m(rez_df, v, h, "T2019") - _m(rez_df, b, h, "T2019")) for h in hs if _m(rez_df, v, h, "T2019") > _m(rez_df, b, h, "T2019") + EPS]
        kon = [h for h in hs if not T14.ischez(_m(rez_df, b, h, "full"), _m(rez_df, k, h, "full"))]
        pr = ["слой пуст на всех горизонтах"] if not hs else []
        pr += ["на full не ниже основы: h" + ", h".join(map(str, full_ne))] if full_ne else []
        pr += ["на т2019 выше основы: " + ", ".join(f"h{h} ({d:+.5f})" for h, d in t19)] if t19 else []
        pr += ["контроль дал выигрыш: h" + ", h".join(map(str, kon))] if kon else []
        out[L] = dict(prinyat=not pr, ne_pust_na=hs, prichina="; ".join(pr) if pr else "ниже основы на full на горизонтах слоя, т2019 не выше, контроль без выигрыша")
    return out


def kontrol_a(h, Pf, Pt) -> list:
    """KONTROL_A: М17 основы, слоя и контроля по срезам, выигрыши, «выигрыша нет» (М17 контроля не ниже основы) — Дс и Др."""
    rows = []
    for per in PERIODY:
        P = _srez(Pf, Pt, per)
        for L in ("Ds", "Dr"):
            s, v, osn, k = SLOI[L]
            g, a, c = (m17_per(P, f"f_{x}", per) for x in (osn, v, k))
            rows.append(dict(h=h, period=per, sloj=s, osnova=osn, m17_osnovy=g, m17_sloj=a, m17_kontrol=c, vyigrysh=g - a, vyigrysh_kontrol=g - c, vyigrysh_net="да" if T14.ischez(g, c) else "нет"))
    return rows


def znach_a(Pf: dict, Pt: dict) -> list:
    """Четыре цепочки против HAR-J (У-08) и Г18р против Г18д (DM на d_t(Г18р, Г18д), плюс — Г18р лучше) на full, full без 2022 и т2019 (до поправки Холма); `baza` — HAR-J или Г18д."""
    rows = [dict(r, baza="HAR-J", m17_baza=r["m17_harj"]) for r in T17.znach(Pf, Pt, CEPI)]
    for h in GOR:
        for per, P, god in (("full", Pf[h], (2017, 2025)), ("full_bez2022", Pf[h][Pf[h]["date"].dt.year != 2022], (2017, 2025)), ("T2019", Pt[h], (2019, 2019))):
            d = metr.d_t(P, "f_G18r", "f_G18d", god)
            rows.append(dict(pravilo="G18r_vs_G18d", period=per, h=h, **Z.dm(d.to_numpy(), h), m17_pravilo=metr.m17(P, "f_G18r", god), m17_baza=metr.m17(P, "f_G18d", god), baza="G18d"))
    return rows


def po_godam(Pf: dict) -> pd.DataFrame:
    """PO_GODAM_A: М17 цепочек по годам даты прогноза (2017–2025), три горизонта; разности Г17д − Г7д, Г18д − Г17д (новое против круга 17), Г18д − Г7д, Г18р − Г18д, С18д − Г7д, С18р − С18д."""
    rows = []
    for h in GOR:
        for god in range(2017, 2026):
            m = {r: metr.m17(Pf[h], f"f_{r}", (god, god)) for r in ("G7d", "G17d", *CEPI)}
            rows.append(dict(h=h, god=god, n_strok=int((Pf[h]["date"].dt.year == god).sum()), **{f"m17_{r}": m[r] for r in m}, G17d_minus_G7d=m["G17d"] - m["G7d"], Ds=m["G18d"] - m["G7d"], Ds_novoe_k17=m["G18d"] - m["G17d"],
                             Dr=m["G18r"] - m["G18d"], S18d_minus_G7d=m["S18d"] - m["G7d"], S18r_minus_S18d=m["S18r"] - m["S18d"]))
    return pd.DataFrame(rows)


def period_2026(R: dict, y: dict) -> tuple:
    """PERIOD_2026_A: Г7д, Г17д, четыре цепочки и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; SOSTAV_2026_A — ряды пула."""
    ryady_ = tuple((r, f"f_{r}") for r in ("G7d", "G17d", *CEPI)) + tuple((k, f"f_{k}") for k in T17.KOMP)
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
    """Вид открытия: «основное» — четыре цепочки К21А; «контроль»; «справочно» — ступени лестницы 2–4 и пул 2026 года."""
    return "контроль" if pravilo.endswith("_k") else "справочно" if "_st" in pravilo or pravilo.endswith("_urez_pul") else "основное"


def pometka(pravilo: str) -> str:
    if pravilo in POMETKI_K:
        return POMETKA + "; " + POMETKI_K[pravilo]
    if "_st" in pravilo:
        return "справочно: ступень лестницы К21А (" + pravilo.split("_st")[1] + "); " + POMETKA
    return POMETKA + "; " + STATUS[pravilo]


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
        rows.append(dict(nomer=len(rows) + 1, krug=18, pravilo=r.pravilo, vid=vid(r.pravilo), period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def popytki_otkrytiya(tab: dict, steps: list, reg_dir) -> tuple:
    """Попытки и открытия листа (карточка K21A): варианты REZ_A на full и т2019 × три горизонта (кроме Г7д, Г17д, Г17р — числа прежних листов), ступени лестницы 2–4 (справочно, считаются открытыми), пул 2026 года — справочно."""
    r, ch = tab["REZ_A"], ("G18d", "G18d_k", "G18r", "G18r_k", "S18d", "S18r")
    r = r[r["pravilo"].isin(ch) & r["period"].isin(["full", "T2019"])]
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=[pometka(p) for p in r["pravilo"]]))
    ls = tab["LESTNICA_A"]
    ls = ls[ls["stupen"].isin([2, 3, 4]) & ls["period"].isin(["full", "T2019"])]
    s = pd.DataFrame(dict(pravilo=(ls["ryad"] + "_st" + ls["stupen"].astype(str)).to_numpy(), gorizont=ls["h"].to_numpy(), period=ls["period"].to_numpy(), m17=ls["m17"].to_numpy()))
    s["pometka"] = [pometka(p) for p in s["pravilo"]]
    q = tab["PERIOD_2026_A"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"].isin(CEPI))]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, s, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 18)
    p.insert(2, "kartochka", "K21A")
    return p, otkrytiya(p, reg_dir)


def tablicy_a(R: dict, y: dict, komp: dict, ktx: dict, R1: dict, steps: list, Ss: list, reg_dir) -> tuple:
    """Таблицы части А (`*_A.csv`) по панелям итоговой ступени (`R`, `y`), ступени 1 (`R1`), лестнице `steps`, событиям `Ss` (по ступеням) и `ktx`; ряды четырёх цепочек."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    S, raw = ktx["S"], ktx["raw"]
    Xb = DS.izvestnost_ds(raw, S)["announce_pit"].to_numpy()
    st = stroki_vse(Pf, y)
    rez_df = pd.DataFrame([x for h in GOR for x in T14.rez(h, Pf[h], Pt[h], komp[h], VARIANTY)])
    izm = izmenil(Pf)
    pr = prinyatie(rez_df, izm)
    tab = {"SOBYTIYA_A": sobytiya(S, st, ktx, Xb, Ss), "STROKI_A": st, "RAZLOZHENIE_A": razlozhenie_tabl(R1, R), "LESTNICA_A": lestnica_tabl(steps), "POKRYTIE_A": T17.pokrytie(Pf, S, ktx), "PVER_A": T16.pver(S, Xb, ktx["cal"]),
           "PROHODY_A": prohody_a(S), "REZ_A": rez_df, "SLOI_A": pd.DataFrame([x for h in GOR for x in sloi_a(h, Pf[h], Pt[h], komp[h], pr, izm)]), "KONTROL_A": pd.DataFrame([x for h in GOR for x in kontrol_a(h, Pf[h], Pt[h])]),
           "ZNACH_A": pd.DataFrame(Z.s_holm(znach_a(Pf, Pt))), "PO_GODAM_A": po_godam(Pf)}
    tab["PERIOD_2026_A"], tab["SOSTAV_2026_A"] = period_2026(R, y)
    tab["POPYTKI_k18a"], tab["OTKRYTIYA_k18a"] = popytki_otkrytiya(tab, steps, reg_dir)
    return tab, T17.ryady(R, y, CEPI)


def shest_chisel(out_t) -> str:
    """Шесть чисел Г7д, Г17д и четырёх цепочек (цель / факт / отклонение / к Г7д / к лучшей / статус), без 2022 и планки 0–3 — из записанных `REZ_A.csv` и `ZNACH_A.csv`."""
    r, z, s = pd.read_csv(out_t / "REZ_A.csv"), pd.read_csv(out_t / "ZNACH_A.csv"), []
    for imya in ("G7d", "G17d", *CEPI):
        g = r[r["pravilo"] == imya]
        s += [f"{imya}: Число        Цель   Факт     Откл.   К Г7д    К лучш.  Статус"]
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                ok, otk = x["cel"] == x["cel"], x["ot_celi_pct"]
                cel, ot = (f"{x['cel']:.3f}", f"{otk:+6.1f} %") if ok else ("  —  ", "   —   ")
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {ot} {x['ot_g7d_pct']:+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
        if imya in CEPI:
            p = T15.planki(r, z[z["baza"] == "HAR-J"], imya)
            s.append(f"{imya}: планка 0 {'да' if p['p0'] else 'нет'}; 1 {'да' if p['p1'] else 'нет'}; 2 {'да' if p['p2'] else 'нет'} (Холм 3: {'да' if p['p2_holm3'] else 'нет'}); 3: {p['p3']} из 6")
    return "\n".join(s)
