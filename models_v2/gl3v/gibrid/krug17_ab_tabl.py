"""Таблицы круга 17, части А и Б (К20, Z33): `*_A.csv` (SOBYTIYA, STROKI, POKRYTIE, PVER, PROHODY — только факты и Дс/Др), `YACHEJKI_B`, `*_AB.csv` (REZ, SLOI, KONTROL, ZNACH, PO_GODAM, PERIOD_2026, SOSTAV_2026), POPYTKI_k17ab, OTKRYTIYA_k17ab и ряды цепочек.

Имена вариантов в панелях: `G7d`; `G16d`, `G16r`, `S16d`, `S16r` — прежние ряды круга 16 (только чтение, ключ ticker, date); `G17d` (Г7д с Дс на фактах трёх проходов), `G17r` (= Г17д + Др), `S17d`, `S17r` — цепочка С круга 15; `G17m` — слой Мс поверх Г17д, `G17m_k` — его контроль;
`G17p` — Г17п (слой Мс, если принят, иначе Г17д); если слой принят — пересборка на Г17п: `G17p_r`, `S17p_d`, `S17p_r`; контроли `G17d_k`, `G17r_k`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug10_tabl as T10, krug14_tabl as T14, krug15_tabl as T15, krug16_a_tabl as T16, krug8_tabl as T8, metr, pravila_ds as DS, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_17"
K16_T, K16_D = puti.REPO / "docs/plany/gibrid/krug_16", puti.REPO / "data/regen/gl3v_gibrid/krug_16"
POMETKA, EPS, _m = T8.POMETKA, T10.EPS, T10._m
K16 = ("G16d", "G16r", "S16d", "S16r")
CEPI_A = ("G17d", "G17r", "S17d", "S17r")
CEPI_P = ("G17p_r", "S17p_d", "S17p_r")
SLOI = {"Ds": ("Дс", "G17d", "G7d", "G17d_k"), "Dr": ("Др", "G17r", "G17d", "G17r_k"), "Ms": ("Мс", "G17m", "G17d", "G17m_k")}
STATUS = {"G17d": "уточнение дат известности по первичному раскрытию, три прохода фактов; слой выбран после просмотра 25 строк h5 — отбор по full и тесту 2019",
          "G17r": "кандидат Р: дивиденды по подтверждённой рекомендации совета директоров; ждёт владельца (У-11, У-21)",
          "S17d": "кандидат С (К18): отступление от правила принятия (по горизонтам); основа — Г17д", "S17r": "кандидат С (К18) на основе Г17р; кандидат Р: ждёт владельца (У-11, У-21)",
          "G17m": "слой Мс (К20 Б): дни вступления в силу пересмотров индекса MSCI; отбор по full и тесту 2019 на уровне семейств", "G17p": "Г17п: Г17д со слоем Мс, если слой принят, иначе Г17д"}
SDSTATUS = {"Ds": "уточнение входных дат (У-19): применено независимо от знака; правило принятия — справочно", "Dr": STATUS["G17r"], "Ms": STATUS["G17m"]}
POMETKI_K = {"G17d_k": "контроль Дс: день гэпа событий Дс на следующую сессию", "G17r_k": "контроль Др: слагаемое на строках с tp — сессия после дня гэпа по рекомендованной дате реестра", "G17m_k": "контроль Мс: день вступления сдвинут на 5 сессий вперёд"}
KOMP = ("harj", "lgbm", "xgb")
EXTRA_S = ["prohody", "rek_prohod", "sobr_prohod", "rek_podtv_prohody", "sobr_podtv_prohody", "rashozhdenie_rek", "rashozhdenie_sobr", "u23"]


def varianty(prinyat_ms: bool) -> tuple:
    """Варианты REZ: Г7д, прежние ряды круга 16, Г17д, Г17р, С17д, С17р, контроли, слой Мс, контроль, Г17п (+ пересборка на Г17п, если слой принят)."""
    return ("G7d", *K16, *CEPI_A, "G17d_k", "G17r_k", "G17m", "G17m_k", "G17p") + (CEPI_P if prinyat_ms else ())


def tsepi_otchet(prinyat_ms: bool) -> tuple:
    """Цепочки отчёта и значимости: Г17д, Г17р, С17д, С17р, Г17п (+ пересборка на Г17п, если слой принят)."""
    return (*CEPI_A, "G17p") + (CEPI_P if prinyat_ms else ())


def dobavit_k16(R: dict, y: dict) -> None:
    """Столбцы `f_G16d`, `f_G16r`, `f_S16d`, `f_S16r` (ряды круга 16, ключ ticker, date) в панелях: full — все строки, T2019 — строки 2019 года, Y2026 — пул 2017–2025 и 2026 год; в full и Y2026 пропусков нет."""
    for n in K16:
        for h in GOR:
            rd = lambda s: pd.read_parquet(K16_D / f"{n}_{s}_h{h}.parquet")
            for P, ser, polnyj in ((R["full"][h]["P"], rd("full"), True), (R["T2019"][h]["P"], rd("T2019"), False), (y[h]["P"], pd.concat([rd("pul2026_2017_2025"), rd("Y2026")]), True)):
                v = ser.set_index(["ticker", "date"])["f"].reindex(pd.MultiIndex.from_arrays([P["ticker"], P["date"]])).to_numpy()
                if polnyj and np.isnan(v).any():
                    raise ValueError(f"{n} h{h}: в рядах круга 16 нет строк панели")
                P[f"f_{n}"] = v


def rez_vse(Pf: dict, Pt: dict, komp: dict, var) -> pd.DataFrame:
    return pd.DataFrame([x for h in GOR for x in T14.rez(h, Pf[h], Pt[h], komp[h], var)])


def izmenil(Pf: dict) -> dict:
    """Слой не пуст на full горизонта: ряд отличается от основы больше чем на 1e-12 (относительно); ключ (слой, h)."""
    return {(L, h): bool(np.abs(Pf[h][f"f_{v}"].to_numpy() / Pf[h][f"f_{b}"].to_numpy() - 1).max() > EPS) for L, (_, v, b, _k) in SLOI.items() for h in GOR}


def prinyatie(rez_df: pd.DataFrame, izm: dict) -> dict:
    """Правило К08–К20 (У-15, не смягчено): слой ниже основы на full на всех непустых горизонтах, не выше на т2019 (допуск 1e-12), контроль выигрыша не даёт (М17 контроля не ниже основы на full); причина словами."""
    out = {}
    for L, (_, v, b, k) in SLOI.items():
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


def sloi_ab(h, Pf, Pt, komp, pr, izm) -> list:
    """SLOI_AB: Дс, Др, Мс отдельно (приращение к своей основе, к цели, к лучшей компоненте; правило принятия с причиной; пуст ли на горизонте), контроли и Г17п."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b_, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        for L, (s, v, osn, k) in SLOI.items():
            g = m17_per(P, f"f_{osn}", per)
            for sl, ryad, prin in [(s, v, "принят" if pr[L]["prinyat"] else ("справочно" if L == "Ds" else "не принят"))] + [(f"{s} контроль", k, "—")]:
                m = m17_per(P, f"f_{ryad}", per)
                rows.append(dict(h=h, period=per, sloj=sl, ryad=ryad, osnova=osn, m17=m, m17_osnovy=g, prirashchenie=m - g, ot_osnovy_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1), m17_luchshej=b_["m17"],
                                 ot_luchshej_pct=100 * (m / b_["m17"] - 1), prinyat=prin, prichina=pr[L]["prichina"] if prin != "—" else "—", pust_na_gorizonte="нет" if izm[(L, h)] else "да", status=SDSTATUS[L] if prin != "—" else POMETKI_K[ryad]))
        g = m17_per(P, "f_G17d", per)
        m = m17_per(P, "f_G17p", per)
        rows.append(dict(h=h, period=per, sloj="Г17п", ryad="G17p", osnova="G17d", m17=m, m17_osnovy=g, prirashchenie=m - g, ot_osnovy_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1), m17_luchshej=b_["m17"],
                         ot_luchshej_pct=100 * (m / b_["m17"] - 1), prinyat="—", prichina="—", pust_na_gorizonte="—", status=STATUS["G17p"]))
    return rows


def kontrol_ab(h, Pf, Pt) -> list:
    """KONTROL_AB: М17 основы, слоя и контроля по срезам, выигрыши, «выигрыша нет» (М17 контроля не ниже основы) — Дс, Др, Мс."""
    rows = []
    for per in PERIODY:
        P = _srez(Pf, Pt, per)
        for L, (s, v, osn, k) in SLOI.items():
            g, a, c = (m17_per(P, f"f_{x}", per) for x in (osn, v, k))
            rows.append(dict(h=h, period=per, sloj=s, osnova=osn, m17_osnovy=g, m17_sloj=a, m17_kontrol=c, vyigrysh=g - a, vyigrysh_kontrol=g - c, vyigrysh_net="да" if T14.ischez(g, c) else "нет"))
    return rows


def znach(Pf: dict, Pt: dict, cepi) -> list:
    """Цепочки против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in cepi:
        for h in GOR:
            c = f"f_{imya}"
            rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf[h], c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf[h], c, h, bez_2022=True)),
                     dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt[h], c, h, god=(2019, 2019)))]
    return rows


def po_godam(Pf: dict, cepi) -> pd.DataFrame:
    """PO_GODAM_AB: М17 цепочек по годам даты прогноза (2017–2025), три горизонта; разности Г17д − Г7д, Г17р − Г17д, Мс − Г17д, Г17п − Г17д, С17д − Г7д, С17р − С17д."""
    rows = []
    for h in GOR:
        for god in range(2017, 2026):
            m = {r: metr.m17(Pf[h], f"f_{r}", (god, god)) for r in ("G7d", "G17m", *cepi)}
            rows.append(dict(h=h, god=god, n_strok=int((Pf[h]["date"].dt.year == god).sum()), **{f"m17_{r}": m[r] for r in m}, Ds=m["G17d"] - m["G7d"], Dr=m["G17r"] - m["G17d"], Ms=m["G17m"] - m["G17d"], G17p=m["G17p"] - m["G17d"],
                             S17d_minus_G7d=m["S17d"] - m["G7d"], S17r_minus_S17d=m["S17r"] - m["S17d"]))
    return pd.DataFrame(rows)


def stroki(P: pd.DataFrame, h: int, srez: str) -> pd.DataFrame:
    """Строки панели `P`, где изменился флаг известности Дс (`div_s_*` против `div_o_*`) или добавлено слагаемое Др: прогноз и потеря QLIKE было / стало (Дс — Г7д → Г17д; Др — Г17д → Г17р)."""
    ds = (P["div_s_gap_tp"] != P["div_o_gap_tp"]) | ((P["div_s_gap_tp"] == 1) & (np.abs(P["div_s_g2"] - P["div_o_g2"]) > EPS))
    out = []
    for sl, m, a, b in (("Дс", ds, "G7d", "G17d"), ("Др", P["dr_term"] > 0, "G17d", "G17r")):
        Q = P[m]
        out.append(pd.DataFrame(dict(sloj=sl, srez=srez, h=h, ticker=Q["ticker"], date=Q["date"], tp=Q["tp"], gap_tp_bylo=Q["div_o_gap_tp"], gap_tp_stalo=Q["div_s_gap_tp"], g2_bylo=Q["div_o_g2"], g2_stalo=Q["div_s_g2"],
                                     dr_g2=Q["dr_g2"], dr_phat=Q["dr_phat"], dr_term=Q["dr_term"], rv=Q["rv"], f_bylo=Q[f"f_{a}"], f_stalo=Q[f"f_{b}"], poteri_bylo=metr.qlike(Q[f"f_{a}"], Q["rv"]), poteri_stalo=metr.qlike(Q[f"f_{b}"], Q["rv"]))))
    return pd.concat(out, ignore_index=True)


def novoe_k16(st: pd.DataFrame) -> pd.DataFrame:
    """Пометка «новое против круга 16»: строки нет в `krug_16/STROKI_A.csv` (ключ слой, срез, h, бумага, дата) либо потеря «стало» отличается больше чем на 1e-12; `v_k16` — строка в круге 16 была."""
    old = pd.read_csv(K16_T / "STROKI_A.csv", parse_dates=["date"])[["sloj", "srez", "h", "ticker", "date", "poteri_stalo", "f_stalo"]].rename(columns=dict(poteri_stalo="poteri_stalo_k16", f_stalo="f_stalo_k16"))
    m = st.merge(old, on=["sloj", "srez", "h", "ticker", "date"], how="left")
    net = m["poteri_stalo_k16"].isna()
    return m.assign(v_k16=np.where(net, "нет", "да"), novoe_k16=np.where(net | ((m["poteri_stalo"] - m["poteri_stalo_k16"]).abs() > EPS), "да", "нет"))


def stroki_vse(Pf: dict, y: dict) -> pd.DataFrame:
    """STROKI_A: строки full и Y2026 (2026 год) по трём горизонтам; сортировка по слою, горизонту, бумаге, дате; пометка «новое против круга 16»."""
    parts = [stroki(Pf[h], h, "full") for h in GOR] + [stroki(y[h]["P"][y[h]["P"]["date"].dt.year == 2026], h, "Y2026") for h in GOR]
    d = pd.concat(parts, ignore_index=True)
    d = d.assign(delta_poteri=d["poteri_stalo"] - d["poteri_bylo"]).sort_values(["sloj", "h", "srez", "ticker", "date"], kind="stable").reset_index(drop=True)
    return novoe_k16(d)


def sobytiya(S: pd.DataFrame, st: pd.DataFrame, ktx: dict, Xb) -> pd.DataFrame:
    """SOBYTIYA_A: события трёх проходов (`krug16_a_tabl.sobytiya_a`) + проходы, проход-источник каждой группы, расхождения проходов, У-23, дата известности по Дс в круге 16 (`novy_izv_k16`) и её изменение."""
    t = T16.sobytiya_a(S, st, ktx, Xb)
    for c in EXTRA_S:
        t[c] = S[c].to_numpy()
    for c in ("rashozhdenie_rek", "rashozhdenie_sobr", "rek_podtv_prohody", "sobr_podtv_prohody"):
        t[c] = t[c].replace("", np.nan)
    t["u23"] = np.where(t["u23"].astype(bool), "да", "нет")
    old = pd.read_csv(K16_T / "SOBYTIYA_A.csv")
    kl = lambda d: list(zip(d["ticker"], d["record_date"].astype(str), d["dps_svod"].astype(float).round(9)))
    m = dict(zip(kl(old), old["novy_izv"]))
    t["novy_izv_k16"] = [m.get(k, np.nan) for k in kl(t)]
    t["izmenenie_k16_dnej"] = (pd.to_datetime(t["novy_izv"]) - pd.to_datetime(t["novy_izv_k16"])).dt.days
    return t


def prohody_a(S: pd.DataFrame) -> pd.DataFrame:
    """PROHODY_A: по проходам — событий запрошено (в файлах прохода), новых (впервые), подтверждено рекомендаций и решений, использовано в Др и Дс (проход-источник группы); строка «итого» — события и использование после сведения."""
    inn = lambda s, p: s.fillna("").astype(str).str.split(",").map(lambda x: str(p) in x)
    rows = []
    for p in (1, 2, 3):
        rows.append(dict(prohod=str(p), zaprosheno=int(inn(S["prohody"], p).sum()), novyh=int((S["prohody"].astype(str).str.split(",").str[0] == str(p)).sum()), podtv_rek=int(inn(S["rek_podtv_prohody"], p).sum()),
                         podtv_sobr=int(inn(S["sobr_podtv_prohody"], p).sum()), ispolzovano_dr=int((S["rek_ok"] & (S["rek_prohod"] == p)).sum()), ispolzovano_ds=int((S["sobr_ok"] & (S["sobr_prohod"] == p)).sum())))
    rows.append(dict(prohod="itogo", zaprosheno=len(S), novyh=len(S), podtv_rek=int(S["rek_podtv"].sum()), podtv_sobr=int(S["sobr_podtv"].sum()), ispolzovano_dr=int(S["rek_ok"].sum()), ispolzovano_ds=int(S["sobr_ok"].sum())))
    return pd.DataFrame(rows)


def pokrytie(Pf: dict, S: pd.DataFrame, ktx: dict) -> pd.DataFrame:
    """POKRYTIE_A: доля суммы g² (при полной информации; события набора со строкой tp = день гэпа) по горизонтам и годам дня гэпа (0 — все годы), покрытая событиями с фактом, Дс (решение использовано) и Др (рекомендация использована)."""
    ev = DS.EV.with_gap(ktx["raw"], ktx["cal"])
    ev = ev.assign(raw_i=[i for i in range(len(ktx["raw"])) if pd.notna(DS.EV.gap_date(ktx["raw"].loc[i, "record_date"], ktx["cal"]))])
    gr = (("все события набора", set(ev["raw_i"])), ("есть строка факта", set(S["raw_i"][S["v_nabore"]])), ("решение собрания использовано (Дс)", set(S["raw_i"][S["sobr_ok"]])), ("рекомендация использована (Др)", set(S["raw_i"][S["rek_ok"]])))
    rows = []
    for h in GOR:
        g = T16.g2_polnoe(Pf[h], ev, ktx["close"])
        w = ev.merge(g, on=["ticker", "gap"], how="inner")
        for god in (0, *range(2017, 2026)):
            wy = w if god == 0 else w[w["gap"].dt.year == god]
            tot = float(wy.drop_duplicates(["ticker", "gap"])["g2"].sum())
            for nazv, ids in gr:
                u = wy[wy["raw_i"].isin(ids)].drop_duplicates(["ticker", "gap"])
                rows.append(dict(h=h, god=god, gruppa=nazv, n_s_strokoj=len(u), summa_g2=float(u["g2"].sum()), dolya_g2=float(u["g2"].sum()) / tot if tot > 0 else np.nan, summa_g2_vseh=tot))
    return pd.DataFrame(rows)


def yachejki(Pf: dict, y: dict) -> pd.DataFrame:
    """YACHEJKI_B: по горизонту и году (0 — 2017–2025; 2026 — строки 05.01–03.02.2026 пула 2026 года) — число строк, число строк ячейки Мс (после исключения гэпа и выходных сессий), множитель ячейки (среднее, минимум, максимум), среднее число известных строк, число строк контроля."""
    rows = []
    for h in GOR:
        P26 = y[h]["P"]
        for god, P in [(0, Pf[h]), *[(g, Pf[h][Pf[h]["date"].dt.year == g]) for g in range(2017, 2026)], (2026, P26[P26["date"].dt.year == 2026])]:
            Q = P[P["ms_yach"] > 0]
            rows.append(dict(h=h, god=god, n_strok=len(P), n_yachejki=len(Q), n_kontrol=int((P["ms_yach_k"] > 0).sum()), mnozhitel_sred=float(Q["ms_m"].mean()) if len(Q) else np.nan, mnozhitel_min=float(Q["ms_m"].min()) if len(Q) else np.nan,
                             mnozhitel_max=float(Q["ms_m"].max()) if len(Q) else np.nan, n_izv_sred=float(Q["ms_n"].mean()) if len(Q) else np.nan))
    return pd.DataFrame(rows)


def period_2026(R: dict, y: dict, cepi) -> tuple:
    """PERIOD_2026_AB: Г7д, Г16д, цепочки и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; SOSTAV_2026_AB — ряды пула."""
    ryady_ = tuple((r, f"f_{r}") for r in ("G7d", "G16d", *cepi, "G17m")) + tuple((k, f"f_{k}") for k in KOMP)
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


def ryady(R: dict, y: dict, imena) -> dict:
    """Ряды цепочек: full (все строки), T2019 (год 2019), Y2026 (строки 2026 года), `*_pul2026_2017_2025` (2017–2025 на пуле 2026 года) × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya in imena:
        col = f"f_{imya}"
        for h in GOR:
            P, Pt, Y = R["full"][h]["P"], R["T2019"][h]["P"], y[h]["P"]
            out[f"{imya}_full_h{h}"] = T8._ryad(P, col)
            out[f"{imya}_T2019_h{h}"] = T8._ryad(Pt[Pt["date"].dt.year == 2019], col)
            out[f"{imya}_Y2026_h{h}"] = T8._ryad(Y[Y["date"].dt.year == 2026], col)
            out[f"{imya}_pul2026_2017_2025_h{h}"] = T8._ryad(Y[Y["date"].dt.year <= 2025], col)
    return out


def pometka(pravilo: str) -> str:
    if pravilo in POMETKI_K:
        return POMETKA + "; " + POMETKI_K[pravilo]
    return POMETKA + "; " + STATUS.get(pravilo, "пересборка на Г17п: " + STATUS["G17p"])


def popytki_otkrytiya(tab: dict, reg_dir, prinyat_ms: bool) -> tuple:
    """Попытки и открытия листа (карточка K20AB): варианты REZ_AB на full и т2019 × три горизонта, кроме Г7д, прежних рядов круга 16 и Г17п при непринятом слое (число то же, что у Г17д); пул 2026 года — справочно."""
    r, ch = tab["REZ_AB"], ("G17d", "G17d_k", "G17r", "G17r_k", "S17d", "S17r", "G17m", "G17m_k") + (("G17p",) + CEPI_P if prinyat_ms else ())
    r = r[r["pravilo"].isin(ch) & r["period"].isin(["full", "T2019"])]
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=[pometka(p) for p in r["pravilo"]]))
    q = tab["PERIOD_2026_AB"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"].isin(["G17d", "G17r", "S17d", "S17r", "G17m"]))]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 17)
    p.insert(2, "kartochka", "K20AB")
    return p, T16.otkrytiya(p, reg_dir).assign(krug=17)


def tablicy_a(R: dict, y: dict, ktx: dict) -> tuple:
    """Таблицы части А (`*_A.csv`) по панелям режима «a» и ряды четырёх цепочек."""
    Pf = {h: R["full"][h]["P"] for h in GOR}
    S, raw = ktx["S"], ktx["raw"]
    Xb = DS.izvestnost_ds(raw, S)["announce_pit"].to_numpy()
    st = stroki_vse(Pf, y)
    tab = {"SOBYTIYA_A": sobytiya(S, st, ktx, Xb), "STROKI_A": st, "POKRYTIE_A": pokrytie(Pf, S, ktx), "PVER_A": T16.pver(S, Xb, ktx["cal"]), "PROHODY_A": prohody_a(S)}
    return tab, ryady(R, y, CEPI_A)


def tablicy_ab(R: dict, y: dict, komp: dict, reg_dir, pr: dict) -> tuple:
    """Таблицы `*_AB`, `YACHEJKI_B`, реестры и ряды по панелям режима «ab» (с `f_G16*`, `f_G17p`, при принятии слоя — и пересборкой); `pr` — решение о принятии слоёв (`prinyatie`)."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    ms = pr["Ms"]["prinyat"]
    izm, cepi = izmenil(Pf), tsepi_otchet(ms)
    tab = {"REZ_AB": rez_vse(Pf, Pt, komp, varianty(ms))}
    tab["SLOI_AB"] = pd.DataFrame([x for h in GOR for x in sloi_ab(h, Pf[h], Pt[h], komp[h], pr, izm)])
    tab["KONTROL_AB"] = pd.DataFrame([x for h in GOR for x in kontrol_ab(h, Pf[h], Pt[h])])
    tab["YACHEJKI_B"] = yachejki(Pf, y)
    tab["ZNACH_AB"] = pd.DataFrame(Z.s_holm(znach(Pf, Pt, cepi)))
    tab["PO_GODAM_AB"] = po_godam(Pf, cepi)
    tab["PERIOD_2026_AB"], tab["SOSTAV_2026_AB"] = period_2026(R, y, cepi)
    tab["POPYTKI_k17ab"], tab["OTKRYTIYA_k17ab"] = popytki_otkrytiya(tab, reg_dir, ms)
    return tab, ryady(R, y, (*cepi, "G17m"))


def shest_chisel(out_t) -> str:
    """Шесть чисел цепочек (цель / факт / отклонение / к Г7д / к лучшей / статус), без 2022 и планки 0–3 — из записанных `REZ_AB.csv` и `ZNACH_AB.csv`."""
    r, z, s = pd.read_csv(out_t / "REZ_AB.csv"), pd.read_csv(out_t / "ZNACH_AB.csv"), []
    for imya in ("G7d", "G16d", "G16r", *[p for p in tsepi_otchet(True) if (r["pravilo"] == p).any()], "G17m"):
        g = r[r["pravilo"] == imya]
        s += [f"{imya}: Число        Цель   Факт     Откл.   К Г7д    К лучш.  Статус"]
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                ok, otk = x["cel"] == x["cel"], x["ot_celi_pct"]
                cel, ot = (f"{x['cel']:.3f}", f"{otk:+6.1f} %") if ok else ("  —  ", "   —   ")
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {ot} {x['ot_g7d_pct']:+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
        if (z["pravilo"] == imya).any():
            p = T15.planki(r, z, imya)
            s.append(f"{imya}: планка 0 {'да' if p['p0'] else 'нет'}; 1 {'да' if p['p1'] else 'нет'}; 2 {'да' if p['p2'] else 'нет'} (Холм 3: {'да' if p['p2_holm3'] else 'нет'}); 3: {p['p3']} из 6")
    return "\n".join(s)
