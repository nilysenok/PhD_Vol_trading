"""Таблицы круга 19, частей А и Б (К22, Z42): LESTNICA, REZ, ZNACH, REKOMENDACII, SOSTAV, PVER, STROKI, HRUPKOST, POKRYTIE, KONTROL, PERIOD_2026 (`*_AB.csv`), реестры и ряды цепочек. Каждая таблица — строки ступени (столбец `stupen` добавляет `krug19_ab`).

Имена вариантов в панелях: `G7d`; `G18d`, `G18r` (четыре прохода, прежний набор — круг 18); `G19d` (Дс на пяти / шести проходах), `G19r_p` (+ Др на прежнем наборе — выплаченные, справочно), `G19r` (+ Др на расширенном наборе — кандидат Р), `G19r_zh` (жёсткий набор, справочно),
`S19d`, `S19r` — цепочка С круга 15; контроли `G19d_k` (Дс), `G19r_k`, `G19r_p_k` (Др: слагаемое на сессию позже дня гэпа).
Вклад рекомендации в М17 — сумма вкладов строк `krug18_a_tabl.vklad_strok` (Δпотери / (17·n бумаги)) по строкам, где рекомендация действует (`DR.aktivno`); вклад строки делится поровну между рекомендациями, действующими в ней.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import div_fakty4 as D4, div_fakty5 as F5, krug10_tabl as T10, krug14_tabl as T14, krug15_tabl as T15, krug16_a_tabl as T16, krug17_ab_tabl as T17, krug18_a_tabl as T18, krug8_tabl as T8, metr, pravila_dr as DR, pravila_dr2 as DR2, pravila_ds as DS, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import SREZY_2026, _srez, _status

OUT_T, REG = puti.REPO / "docs/plany/gibrid/krug_19", puti.REPO / "docs/plany/gibrid"
POMETKA, EPS, _m = T8.POMETKA, T10.EPS, T10._m
CEPI = ("G19d", "G19r", "G19r_p", "G19r_zh", "S19d", "S19r")
VARIANTY = ("G7d", "G18d", "G18r", "G19d", "G19d_k", "G19r_p", "G19r_p_k", "G19r", "G19r_k", "G19r_zh", "S19d", "S19r")
SLOI = {"Ds": ("Дс", "G19d", "G7d", "G19d_k"), "Dr": ("Др, расширенный набор", "G19r", "G19d", "G19r_k"), "Drp": ("Др, прежний набор", "G19r_p", "G19d", "G19r_p_k")}
REESTRY = ("POPYTKI_k19ab", "OTKRYTIYA_k19ab", "POPYTKI_k19ab2", "OTKRYTIYA_k19ab2")
KARTOCHKA = {"pervyj": "K22AB", "vtoroj": "K22AB2"}
KRAJNIJ = pd.Timestamp("2200-01-01")
STATUS = {"G19d": "уточнение дат известности по первичному раскрытию, пять проходов фактов; слой выбран после просмотра 25 строк h5 — отбор по full и тесту 2019",
          "G19r": "кандидат Р: дивиденды по подтверждённой рекомендации совета директоров, набор включает неутверждённые и изменённые рекомендации; ждёт владельца (У-11, У-21)",
          "G19r_p": "справочно: Др на прежнем наборе (только выплаченные) — показ завышения; не результат кандидата", "G19r_zh": "справочно: жёсткий набор (плюс случаи без подтверждения по Д8); не результат кандидата",
          "S19d": "кандидат С (К18): отступление от правила принятия (по горизонтам); основа — Г19д", "S19r": "кандидат С (К18) на основе Г19р; кандидат Р: ждёт владельца (У-11, У-21)"}
POMETKI_K = {"G19d_k": "контроль Дс: день гэпа событий Дс на следующую сессию", "G19r_k": "контроль Др: слагаемое на строках с tp — сессия после дня гэпа по предложенной дате реестра",
             "G19r_p_k": "контроль Др на прежнем наборе: слагаемое на сессию позже дня гэпа"}
SHAGI = (("G18d", 1, "четыре прохода, прежний набор", None), ("G18r", 1, "четыре прохода, прежний набор", None), ("G19d", 2, "пять (vtoroj — шесть) проходов, прежний набор", "G18d"),
         ("G19r_p", 2, "пять (vtoroj — шесть) проходов, прежний набор", "G18r"), ("G19r", 3, "расширенный набор (кандидат Р)", "G19r_p"), ("G19r_zh", 3, "жёсткий набор (справочно)", "G19r"))


def vid_ryada(imya: str) -> str:
    """Имя ряда реестра без суффикса ступени `_v2`."""
    return imya[:-3] if imya.endswith("_v2") else imya


def rez_vse(Pf: dict, Pt: dict, komp: dict) -> pd.DataFrame:
    return pd.DataFrame([x for h in GOR for x in T14.rez(h, Pf[h], Pt[h], komp[h], VARIANTY)])


def lestnica(Pf: dict, Pt: dict, K: dict, nab: dict, stupen: str) -> pd.DataFrame:
    """LESTNICA_AB: шаги 1 (Г18д, Г18р — четыре прохода, прежний набор), 2 (Г19д, Г19р-п — прежний набор на пяти / шести проходах), 3 (Г19р — расширенный набор, Г19р-ж — жёсткий): М17 по срезам, к Г7д, к цели, к предшественнику, число событий Дс и Др."""
    n_ds = {1: int(K["k4"]["S"]["sobr_ok"].sum()), 2: int(K["k5"]["S"]["sobr_ok"].sum()), 3: int(K["k5"]["S"]["sobr_ok"].sum())}
    n_dr = {"G18d": 0, "G18r": int(K["k4"]["S"]["rek_ok"].sum()), "G19d": 0, "G19r_p": len(nab["p"]), "G19r": len(nab["r"]), "G19r_zh": len(nab["zh"])}
    proh = {1: len(D4.PAPKI4), 2: len(F5.papki(stupen)), 3: len(F5.papki(stupen))}
    rows = []
    for imya, shag, opis, pred in SHAGI:
        for h in GOR:
            for per in PERIODY:
                P = _srez(Pf[h], Pt[h], per)
                m, g7, cel = m17_per(P, f"f_{imya}", per), m17_per(P, "f_G7d", per), CELI.get((per, h), np.nan)
                mp = m17_per(P, f"f_{pred}", per) if pred else np.nan
                rows.append(dict(shag=shag, opisanie=opis, ryad=imya, predshestvennik=pred or "—", prohodov=proh[shag], n_ds=n_ds[shag], n_dr=n_dr[imya], h=h, period=per, m17=m, ot_predshestvennika=m - mp if pred else np.nan,
                                 ot_g7d=m - g7, cel=cel, ot_celi_pct=100 * (m / cel - 1) if cel == cel else np.nan))
    return pd.DataFrame(rows)


def znach(Pf: dict, Pt: dict) -> list:
    """Цепочки CEPI против HAR-J (У-08) на full, full без 2022 и тесте 2019 и пары Г19р против Г19д, Г19р против Г19р-п (DM на d_t, плюс — первая лучше) до поправки Холма; `baza` — HAR-J, Г19д или Г19р-п."""
    rows = [dict(r, baza="HAR-J", m17_baza=r["m17_harj"]) for r in T17.znach(Pf, Pt, CEPI)]
    for pr, ba in (("G19r", "G19d"), ("G19r", "G19r_p")):
        for h in GOR:
            for per, P, god in (("full", Pf[h], (2017, 2025)), ("full_bez2022", Pf[h][Pf[h]["date"].dt.year != 2022], (2017, 2025)), ("T2019", Pt[h], (2019, 2019))):
                d = metr.d_t(P, f"f_{pr}", f"f_{ba}", god)
                rows.append(dict(pravilo=f"{pr}_vs_{ba}", period=per, h=h, **Z.dm(d.to_numpy(), h), m17_pravilo=metr.m17(P, f"f_{pr}", god), m17_baza=metr.m17(P, f"f_{ba}", god), baza=ba))
    return rows


def aktivnost(P: pd.DataFrame, e: pd.DataFrame) -> list:
    """Маски строк панели `P` по рекомендациям `e`: та же бумага, tp = день гэпа, рекомендация известна и исход ещё нет (`DR.aktivno`)."""
    t, d, tp = P["ticker"].to_numpy(), P["date"].to_numpy("datetime64[ns]"), P["tp"].to_numpy("datetime64[ns]")
    return [(t == r.ticker) & (tp == np.datetime64(r.gap)) & np.asarray(DR.aktivno(np.datetime64(r.R), np.datetime64(r.X), d)) for r in e.itertuples()]


def vklady(P: pd.DataFrame, e: pd.DataFrame, ryad: str) -> tuple:
    """По рекомендациям `e`: (маски строк, вклад каждой в М17(ряд) − М17(Г19д) на full, число строк); вклад строки делится поровну между действующими в ней рекомендациями; минус — выигрыш."""
    masks = aktivnost(P, e)
    m, v = T18.vklad_strok(P, "G19d", ryad, (2017, 2025))
    vf = v.reindex(P.index, fill_value=0.0).to_numpy()
    cnt = np.maximum(sum(mk.astype(int) for mk in masks), 1) if masks else None
    return masks, [float((vf[mk] / cnt[mk]).sum()) for mk in masks], [int(mk.sum()) for mk in masks]


def rek_tabl(nab: dict, Pf: dict) -> pd.DataFrame:
    """REKOMENDACII_AB: каждая рекомендация жёсткого набора (надмножество расширенного): бумага, даты, размер, предложенный реестр и день гэпа, исход и дата его известности, «a», входит ли в расширенный / прежний набор, число строк и вклад в М17 (full) по горизонтам
    в ряде Г19р (для рекомендаций расширенного набора) и Г19р-ж (все)."""
    e, ez = nab["r"], nab["zh"]
    kl = lambda d: list(zip(d["ticker"], d["rek_publ"], d["dps"].round(9))) if "rek_publ" in d else list(zip(d["ticker"], d["R"], d["dps"].round(9)))
    osn, prez = set(kl(e)), set(zip(nab["p"]["ticker"], nab["p"]["R"], nab["p"]["dps"].round(9)))
    cols = {h: dict(zip(("r", "zh"), (vklady(Pf[h], e, "G19r"), vklady(Pf[h], ez, "G19r_zh")))) for h in GOR}
    kr = {k: i for i, k in enumerate(kl(e))}
    rows = []
    for j, r in enumerate(ez.itertuples()):
        k = (r.ticker, r.rek_publ, round(r.dps, 9))
        d = dict(ticker=r.ticker, rek_publ=r.rek_publ.strftime("%Y-%m-%d"), rek_izvestna_s=r.R.strftime("%Y-%m-%d"), rek_dps=r.dps, rek_reestr=r.rek_reestr.strftime("%Y-%m-%d"), gap=r.gap.strftime("%Y-%m-%d"), istochnik=r.istochnik, ishod=r.ishod,
                 ishod_izvesten_s="не подтверждён" if r.X >= KRAJNIJ else r.X.strftime("%Y-%m-%d"), v_a="да" if r.utv else "нет", v_rasshirennom="да" if r.osnovnoj else "нет", v_prezhnem="да" if (r.ticker, r.R, round(r.dps, 9)) in prez else "нет")
        for h in GOR:
            mz, vz, nz = cols[h]["zh"]
            d |= {f"strok_h{h}": nz[j], f"vklad_m17_h{h}": cols[h]["r"][1][kr[k]] if k in kr else np.nan, f"vklad_zh_m17_h{h}": vz[j]}
        rows.append(d)
    return pd.DataFrame(rows).sort_values(["rek_publ", "ticker"], kind="stable").reset_index(drop=True)


def sostav(K: dict, nab: dict) -> pd.DataFrame:
    """SOSTAV_AB: состав наборов и сведение случаев: рекомендаций в наборах (прежний, расширенный, жёсткий), случаев `NEUTV_*` (ключей первого прохода, заменено / снято как «не случай» / добавлено вторым проходом), снято как дубль выплаченного события, не вошло по полям."""
    N, S, F, cal = K["k5"]["N"], K["k5"]["S"], K["k5"]["F"], K["k5"]["cal"]
    zanyato = {(s["ticker"], pd.Timestamp(p)) for s, _, p in DR2.vyplachennye(S, F, cal)}
    chl = DR2.chleny_neutv(N, False)
    dubl = int(sum((t, pd.Timestamp(p)) in zanyato for t, p in zip(chl["ticker"], chl["rek_publ_data"])))
    v = dict(rek_v_prezhnem_nabore=len(nab["p"]), rek_v_rasshirennom_nabore=len(nab["r"]), rek_v_zhestkom_nabore=len(nab["zh"]), neutv_klyuchej=len(N), neutv_kluchej_pervyj=K["info"]["kluchej_pervyj"], neutv_zameneno_vtorym=K["info"]["zameneno"],
             neutv_ne_sluchaj=K["info"]["ne_sluchaj"], neutv_dobavleno_vtorym=K["info"]["dobavleno"], neutv_snyato_kak_dubl=dubl, neutv_ne_voshlo_po_polyam=len(N) - len(DR2.chleny_neutv(N, True)), sobytij_fakty=len(S), sobytij_ds=int(S["sobr_ok"].sum()))
    return pd.DataFrame(dict(pokazatel=list(v), znachenie=list(v.values())))


def pver(nab: dict) -> pd.DataFrame:
    """PVER_AB: на конец каждого месяца 2017-01 … 2026-01: рекомендаций, известных к дате; n — с известным исходом; a — из них утверждённых без изменения; p̂ = (a + 1)/(n + 2) — для прежнего, расширенного и жёсткого наборов."""
    rows = []
    for nazv, k in (("prezhnij", "p"), ("rasshirennyj", "r"), ("zhestkij", "zh")):
        e = nab[k]
        for d in pd.date_range("2017-01-31", "2026-01-31", freq="ME"):
            p, n, a = DR.phat(e, [d])
            rows.append(dict(nabor=nazv, mesyac=d.strftime("%Y-%m"), n_rek_izvestno=int((e["R"] <= d).sum()), n=int(n[0]), a=int(a[0]), phat=float(p[0])))
    return pd.DataFrame(rows)


def stroki(P: pd.DataFrame, h: int, srez: str) -> pd.DataFrame:
    """Строки панели `P`, где изменился флаг известности Дс или добавлено слагаемое Др: прогноз и потеря QLIKE было / стало (Дс — Г7д → Г19д; Др — Г19д → Г19р); для Др — слагаемое прежнего набора и число действующих рекомендаций."""
    out = []
    for sl, m, a, b in (("Дс", T18.ds_maska(P), "G7d", "G19d"), ("Др", P["dr_term"] > 0, "G19d", "G19r")):
        Q = P[m]
        out.append(pd.DataFrame(dict(sloj=sl, srez=srez, h=h, ticker=Q["ticker"], date=Q["date"], tp=Q["tp"], gap_tp_bylo=Q["div_o_gap_tp"], gap_tp_stalo=Q["div_s_gap_tp"], g2_bylo=Q["div_o_g2"], g2_stalo=Q["div_s_g2"],
                                     dr_g2=Q["dr_g2"], dr_phat=Q["dr_phat"], dr_term=Q["dr_term"], dr_term_prezhnego=Q["dr_term_p"], dr_n_rek=Q["dr_n_ev"], rv=Q["rv"], f_bylo=Q[f"f_{a}"], f_stalo=Q[f"f_{b}"],
                                     poteri_bylo=metr.qlike(Q[f"f_{a}"], Q["rv"]), poteri_stalo=metr.qlike(Q[f"f_{b}"], Q["rv"]))))
    return pd.concat(out, ignore_index=True)


def stroki_vse(Pf: dict, y: dict) -> pd.DataFrame:
    """STROKI_AB: строки full и Y2026 (2026 год) по трём горизонтам; сортировка по слою, горизонту, бумаге, дате."""
    parts = [stroki(Pf[h], h, "full") for h in GOR] + [stroki(y[h]["P"][y[h]["P"]["date"].dt.year == 2026], h, "Y2026") for h in GOR]
    d = pd.concat(parts, ignore_index=True)
    return d.assign(delta_poteri=d["poteri_stalo"] - d["poteri_bylo"]).sort_values(["sloj", "h", "srez", "ticker", "date"], kind="stable").reset_index(drop=True)


def hrupkost(Pf: dict, nab: dict) -> pd.DataFrame:
    """HRUPKOST_AB: p против HAR-J на h22 full у Г19р без одной, двух, трёх крупнейших по выигрышу рекомендаций (слагаемое этих рекомендаций обнулено: f = f_Г19д на их строках; `vid` = bez_rekomendacij), и по горизонтам — число
    рекомендаций с выигрышем и с проигрышем, сумма выигрышей и доля трёх крупнейших (`vid` = sostav); вклад — `vklady` (минус — выигрыш)."""
    e, rows, P = nab["r"], [], Pf[22]
    masks, vk, ns = vklady(P, e, "G19r")
    order = [i for i in np.argsort(vk, kind="stable") if ns[i] > 0]
    for k in range(4):
        uz = np.zeros(len(P), bool)
        for i in order[:k]:
            uz |= masks[i]
        Pk = P.assign(f_bez=np.where(uz, P["f_G19d"].to_numpy(), P["f_G19r"].to_numpy()))
        z = Z.protiv_harj(Pk, "f_bez", 22)
        rows.append(dict(vid="bez_rekomendacij", h=22, k=k, isklyucheny="; ".join(f"{e.iloc[i]['ticker']} {e.iloc[i]['rek_publ']:%Y-%m-%d}" for i in order[:k]) or "—", m17=z["m17_pravilo"], m17_harj=z["m17_harj"],
                         p2=z["p2"], p1=z["p1"], p2_hln=z["p2_hln"], p1_hln=z["p1_hln"]))
    for h in GOR:
        mk, v, n = vklady(Pf[h], e, "G19r")
        v = np.array([x for x, c in zip(v, n) if c > 0])
        vyg = np.sort(-v[v < 0])[::-1]
        rows.append(dict(vid="sostav", h=h, k=np.nan, isklyucheny="—", n_vyigrysh=int((v < 0).sum()), n_proigrysh=int((v > 0).sum()), summa_vyigryshej=float(vyg.sum()), summa_proigryshej=float(v[v > 0].sum()),
                         dolya_top3=float(vyg[:3].sum() / vyg.sum()) if vyg.sum() > 0 else np.nan))
    return pd.DataFrame(rows)


def izmenil(Pf: dict) -> dict:
    """Слой не пуст на full горизонта: ряд отличается от основы больше чем на 1e-12 (относительно); ключ (слой, h)."""
    return {(L, h): bool(np.abs(Pf[h][f"f_{v}"].to_numpy() / Pf[h][f"f_{b}"].to_numpy() - 1).max() > EPS) for L, (_, v, b, _k) in SLOI.items() for h in GOR}


def prinyatie(rez_df: pd.DataFrame, izm: dict) -> dict:
    """Правило К08–К22 (У-15, не смягчено): слой ниже основы на full на всех непустых горизонтах, не выше на т2019 (допуск 1e-12), контроль выигрыша не даёт (М17 контроля не ниже основы на full); причина словами."""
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
        out[L] = dict(prinyat=not pr, prichina="; ".join(pr) if pr else "ниже основы на full на горизонтах слоя, т2019 не выше, контроль без выигрыша")
    return out


def kontrol(h, Pf, Pt, pr) -> list:
    """KONTROL_AB: М17 основы, слоя и контроля (слагаемое / гэп на сессию позже) по срезам, выигрыши, «выигрыша нет» (М17 контроля не ниже основы), решение по правилу принятия — Дс, Др на расширенном и на прежнем наборе."""
    rows = []
    for per in PERIODY:
        P = _srez(Pf, Pt, per)
        for L, (s, v, osn, k) in SLOI.items():
            g, a, c = (m17_per(P, f"f_{x}", per) for x in (osn, v, k))
            rows.append(dict(h=h, period=per, sloj=s, osnova=osn, m17_osnovy=g, m17_sloj=a, m17_kontrol=c, vyigrysh=g - a, vyigrysh_kontrol=g - c, vyigrysh_net="да" if T14.ischez(g, c) else "нет",
                             prinyat="справочно" if L == "Ds" else ("принят" if pr[L]["prinyat"] else "не принят"), prichina=pr[L]["prichina"]))
    return rows


def pokrytie(Pf: dict, S: pd.DataFrame, ktx: dict) -> pd.DataFrame:
    """POKRYTIE_AB: `schet` = gorizont — как `POKRYTIE_A` круга 18 (доля суммы g² на горизонте события набора со строкой tp = день гэпа; группа «есть строка факта» — критерий 95 %); `schet` = lyuboj_gorizont — g² события один раз, на самом дальнем горизонте (22, 5, 1),
    где у него есть строка (`h` = 0)."""
    base = T17.pokrytie(Pf, S, ktx).assign(schet="gorizont")
    ev = DS.EV.with_gap(ktx["raw"], ktx["cal"])
    ev = ev.assign(raw_i=[i for i in range(len(ktx["raw"])) if pd.notna(DS.EV.gap_date(ktx["raw"].loc[i, "record_date"], ktx["cal"]))])
    g = pd.concat([T16.g2_polnoe(Pf[h], ev, ktx["close"]) for h in (22, 5, 1)]).drop_duplicates(["ticker", "gap"])
    w = ev.merge(g, on=["ticker", "gap"], how="inner")
    gr = (("все события набора", set(ev["raw_i"])), ("есть строка факта", set(S["raw_i"][S["v_nabore"]])), ("решение собрания использовано (Дс)", set(S["raw_i"][S["sobr_ok"]])), ("рекомендация использована (Др)", set(S["raw_i"][S["rek_ok"]])))
    rows = []
    for god in (0, *range(2017, 2026)):
        wy = w if god == 0 else w[w["gap"].dt.year == god]
        tot = float(wy.drop_duplicates(["ticker", "gap"])["g2"].sum())
        for nazv, ids in gr:
            u = wy[wy["raw_i"].isin(ids)].drop_duplicates(["ticker", "gap"])
            rows.append(dict(h=0, god=god, gruppa=nazv, n_s_strokoj=len(u), summa_g2=float(u["g2"].sum()), dolya_g2=float(u["g2"].sum()) / tot if tot > 0 else np.nan, summa_g2_vseh=tot, schet="lyuboj_gorizont"))
    return pd.concat([base, pd.DataFrame(rows)], ignore_index=True)


def period_2026(R: dict, y: dict) -> pd.DataFrame:
    """PERIOD_2026_AB: Г7д, Г18д, цепочки и три компоненты в трёх срезах с пулом 2026 года (05.01–03.02.2026); рядом — полный пул на 2017–2025 и тест 2019."""
    ryady_ = tuple((r, f"f_{r}") for r in ("G7d", "G18d", *CEPI)) + tuple((k, f"f_{k}") for k in T17.KOMP)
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
    return d.assign(ot_polnogo_pct=[100 * (r.m17 / pol[(r.h, r.ryad)] - 1) if (r.pul == "urezannyj" and r.srez == "2017_2025") else np.nan for r in d.itertuples()])


def vid(pravilo: str) -> str:
    """Вид открытия: «основное» — Г19д, Г19р, С19д, С19р; «контроль»; «справочно» — Г19р-п, Г19р-ж и пул 2026 года."""
    p = vid_ryada(pravilo)
    return "контроль" if p.endswith("_k") else "справочно" if (p in ("G19r_p", "G19r_zh") or p.endswith("_urez_pul")) else "основное"


def pometka(pravilo: str) -> str:
    p = vid_ryada(pravilo)
    if p in POMETKI_K:
        return POMETKA + "; " + POMETKI_K[p]
    return POMETKA + ("; справочно; пул 2026" if p.endswith("_urez_pul") else "; " + STATUS[p])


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
        rows.append(dict(nomer=len(rows) + 1, krug=19, pravilo=r.pravilo, vid=vid(r.pravilo), period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"], nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def popytki_otkrytiya(rez: pd.DataFrame, per: pd.DataFrame, stupen: str, reg_dir=REG) -> tuple:
    """Попытки и открытия ступени: варианты REZ_AB на full и т2019 × три горизонта (кроме Г7д, Г18д, Г18р — числа прежних листов) и пул 2026 года (справочно). Имена ступени `vtoroj` — с суффиксом `_v2` (другие факты — новое правило)."""
    sfx = "" if stupen == "pervyj" else "_v2"
    r = rez[~rez["pravilo"].isin(["G7d", "G18d", "G18r"]) & rez["period"].isin(["full", "T2019"])]
    a = pd.DataFrame(dict(pravilo=(r["pravilo"] + sfx).to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy()))
    q = per[(per["pul"] == "urezannyj") & per["ryad"].isin(CEPI)]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul" + sfx).to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy()))
    p = pd.concat([a, b], ignore_index=True)
    p["pometka"] = [pometka(x) for x in p["pravilo"]]
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 19)
    p.insert(2, "kartochka", KARTOCHKA[stupen])
    return p, otkrytiya(p, reg_dir)


def tablicy(R: dict, y: dict, komp: dict, K: dict, nab: dict, stupen: str) -> tuple:
    """Таблицы ступени по панелям итога (`R`, `y`), контекстам `K` (`krug19_ab.kontekst19`) и наборам `nab`; ряды цепочек."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    rez = rez_vse(Pf, Pt, komp)
    izm = izmenil(Pf)
    pr = prinyatie(rez, izm)
    sfx = "" if stupen == "pervyj" else "2"
    tab = {"LESTNICA_AB": lestnica(Pf, Pt, K, nab, stupen), "REZ_AB": rez, "ZNACH_AB": pd.DataFrame(Z.s_holm(znach(Pf, Pt))), "REKOMENDACII_AB": rek_tabl(nab, Pf), "SOSTAV_AB": sostav(K, nab), "PVER_AB": pver(nab),
           "STROKI_AB": stroki_vse(Pf, y), "HRUPKOST_AB": hrupkost(Pf, nab), "POKRYTIE_AB": pokrytie(Pf, K["k5"]["S"], K["k5"]), "KONTROL_AB": pd.DataFrame([x for h in GOR for x in kontrol(h, Pf[h], Pt[h], pr)]), "PERIOD_2026_AB": period_2026(R, y)}
    tab[f"POPYTKI_k19ab{sfx}"], tab[f"OTKRYTIYA_k19ab{sfx}"] = popytki_otkrytiya(rez, tab["PERIOD_2026_AB"], stupen)
    return tab, T17.ryady(R, y, CEPI)


def shest_chisel(out_t, stupen: str | None = None, uzko: bool = False) -> str:
    """Шесть чисел Г7д, Г18д, Г18р и цепочек CEPI (цель / факт / отклонение / к Г7д / к лучшей / статус), без 2022 и планки 0–3 — из записанных `REZ_AB.csv` и `ZNACH_AB.csv` (все записанные ступени либо `stupen`); `uzko` — строки не шире 60 знаков (отчёт)."""
    r0, z0, s = pd.read_csv(out_t / "REZ_AB.csv"), pd.read_csv(out_t / "ZNACH_AB.csv"), []
    nm = {"full": "full", "T2019": "т2019", "full_bez2022": "б.2022"}
    for st in [stupen] if stupen else list(dict.fromkeys(r0["stupen"])):
        r, z = r0[r0["stupen"] == st], z0[z0["stupen"] == st]
        for imya in ("G7d", "G18d", "G18r", *CEPI):
            g = r[r["pravilo"] == imya]
            s += [f"{imya}: h период цель факт откл к Г7д к лучш статус" if uzko else f"[{st}] {imya}: Число        Цель   Факт     Откл.   К Г7д    К лучш.  Статус"]
            for per in ("full", "T2019", "full_bez2022"):
                for h in GOR:
                    x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                    ok, otk = x["cel"] == x["cel"], x["ot_celi_pct"]
                    if uzko:
                        cel, ot = (f"{x['cel']:.3f}", f"{otk:+5.1f}%") if ok else ("  —  ", "  —  ")
                        s.append(f"h{h:<2} {nm[per]:<6} {cel} {x['m17']:.6f} {ot:>6} {x['ot_g7d_pct']:+5.1f}% {x['ot_luchshej_pct']:+6.1f}% {_status(x)}")
                        continue
                    cel, ot = (f"{x['cel']:.3f}", f"{otk:+6.1f} %") if ok else ("  —  ", "   —   ")
                    s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {ot} {x['ot_g7d_pct']:+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
            if imya in CEPI:
                p = T15.planki(r, z[z["baza"] == "HAR-J"], imya)
                s.append(f"{imya}: планка 0 {'да' if p['p0'] else 'нет'}; 1 {'да' if p['p1'] else 'нет'}; 2 {'да' if p['p2'] else 'нет'} (Холм 3: {'да' if p['p2_holm3'] else 'нет'}); 3: {p['p3']} из 6")
    return "\n".join(s)
