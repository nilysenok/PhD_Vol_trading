"""Пакет Z11: таблицы PO_GODAM, PO_BUMAGAM, POPARNO, TABL_3_5…TABL_3_8 из срезов `paket_dannye.vse_sreza`.

Периоды: `full` — 2017–2025 (год даты прогноза), `full2026` — 2017 – 03.02.2026 (строки Y2026 05.01–03.02.2026 дописаны), `T2019` — тест 2019 (обучение 2014–2017, валидация 2018).
Ряда цепочки на 2026 год нет — гибрид в `full2026` пуст, пометка «ждёт круга 7»; XGBoost в 2026 году рядов нет — пуст там же.
Соответствие образцу `tab3` (нумерация блока Ж-314; в docx на единицу выше: 3.5 → 3.6 …): 3.5 — тест 2019 (М17, RMSE, MAE по моделям), 3.6 — М17 full, 3.7 — попарные DM, 3.8 — QLIKE, RMSE, MAE full.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metr, paket_dannye as PD, paket_metr as PM

KR = {"Гибрид": "gibrid", "HAR-J": "harj", "XGBoost": "xgb", "LightGBM": "lgbm", "опора XGBoost": "opora", "HAR-C": "harc", "GRU": "gru", "LSTM": "lstm"}
ZAKR = ("Гибрид", "HAR-J", "XGBoost", "LightGBM")
IMYA_PERIODA = {"full": "2017–2025", "full2026": "2017–03.02.2026", "full2026s": "2017–03.02.2026 (склейка)", "T2019": "тест 2019", "full_bez2022": "2017–2025 без 2022"}
JDET = "ждёт круга 7"


def pometka(P: pd.DataFrame, per: str) -> str:
    return JDET if per in ("full2026", "full2026s") and not P["f_gib"].notna().all() else ""


def podpis(D: dict, per: str) -> str:
    """Подпись второго периода: число периода — цепочка на урезанном пуле 2026 года для всей ленты; склейка (полный пул 2017–2025 + строки 2026) — не число периода."""
    if per == "full2026s":
        return "склейка: ряд полного пула 2017–2025 со строками 2026 — не число периода"
    if per == "full2026":
        return "пул 2026 на всей ленте — число периода" if ("full2026s", 1) in D else "склейка рядов full и 2026 (ряда на урезанном пуле нет)"
    return ""


def periody(D: dict, s: bool = True) -> tuple:
    """Периоды таблиц: full, второй период, склейка (если есть и `s`), тест 2019."""
    return ("full", "full2026") + (("full2026s",) if s and ("full2026s", 1) in D else ()) + ("T2019",)


def po_godam(D: dict) -> pd.DataFrame:
    """М17 по годам: гибрид и три закрытые компоненты; вклад года в М17 окна и его доля (Σ долей = 1). Строка `итого` — М17 окна."""
    rows = []
    for per in periody(D):
        for h in PD.GOR:
            P, god = D[(per, h)], PD.okno_perioda(per)
            mod = PD.modeli(h)
            t = {m: (PM.po_godam(P, mod[m], god) if PD.est(P, mod[m]) else None) for m in ZAKR}
            for y in sorted({int(y) for v in t.values() if v is not None for y in v["god"]} | {"итого"}, key=str):
                r = dict(period=per, h=h, god=str(y), pometka=pometka(P, per), podpis=podpis(D, per))
                for m, v in t.items():
                    k = KR[m]
                    if v is None:
                        r |= {f"m17_{k}": np.nan, f"vklad_{k}": np.nan, f"dolya_{k}": np.nan}
                    elif y == "итого":
                        r |= {f"m17_{k}": float(v["m17_okna"].iloc[0]), f"vklad_{k}": float(v["vklad"].sum()), f"dolya_{k}": float(v["dolya"].sum())}
                    else:
                        x = v[v["god"] == y].iloc[0]
                        r |= {f"m17_{k}": float(x["m17_goda"]), f"vklad_{k}": float(x["vklad"]), f"dolya_{k}": float(x["dolya"])}
                rows.append(r)
    return pd.DataFrame(rows)


def po_bumagam(D: dict) -> pd.DataFrame:
    """Средний QLIKE по 17 бумагам: гибрид, три компоненты и лучшие ряды пула; кто первый по бумаге: `pervyj_4` — среди гибрида и трёх закрытых, `pervyj_vse` — среди гибрида и всех рядов пула
    горизонта (`PD.ryady_vse`; состав — `sostav_vse`, числа первых мест — `chisla_vse`); строки `m17` (среднее по бумагам) и числа бумаг, где ряд первый. Срез `y2026` — только строки 05.01–03.02.2026
    (с числом строк; одна пара месяцев — не статистика)."""
    rows = []
    for per in (*periody(D, False), "y2026"):
        for h in PD.GOR:
            P, god = (D[("full2026", h)], (2026, 2026)) if per == "y2026" else (D[(per, h)], PD.okno_perioda(per))
            P = P[P["date"].dt.year == 2026] if per == "y2026" else P
            if P.empty:  # срез 2026 года без строк (цепочка без второго периода)
                continue
            n_tick = P[metr.okno(P, god)].groupby("ticker").size()
            pm = f"{int(n_tick.sum())} строк (05.01–03.02.2026); одна пара месяцев — не статистика" if per == "y2026" else pometka(P, per)
            pod = "только строки 05.01–03.02.2026 на пуле 2026" if per == "y2026" else podpis(D, per)
            mod = {m: c for m, c in PD.modeli(h).items() if m in KR}
            q = {m: PM.po_bumagam(P, c, god) for m, c in mod.items() if PD.est(P, c)}
            qv = {m: PM.po_bumagam(P, c, god) for m, c in ({"Гибрид": "f_gib"} | PD.ryady_vse(P, h)).items()} if PD.est(P, "f_gib") else dict(q)
            tick = sorted(P["ticker"].unique())
            cm = {m: v for m, v in q.items() if m in ZAKR}
            for t in tick:
                r = dict(period=per, h=h, vid="bumaga", bumaga=t, pometka=pm, podpis=pod, n_strok=int(n_tick.get(t, 0))) | {f"qlike_{KR[m]}": q[m][t] if m in q else np.nan for m in KR}
                r |= dict(pervyj_4=min(cm, key=lambda m: cm[m][t]), pervyj_vse=min(qv, key=lambda m: qv[m][t]))
                rows.append(r)
            sub = pd.DataFrame([x for x in rows if x["period"] == per and x["h"] == h and x["vid"] == "bumaga"])
            rows.append(dict(period=per, h=h, vid="m17", bumaga="среднее по бумагам", pometka=pm, podpis=pod, n_strok=int(n_tick.sum())) | {f"qlike_{KR[m]}": float(q[m].mean()) if m in q else np.nan for m in KR})
            for nm, kol in (("chislo_pervyj_4", "pervyj_4"), ("chislo_pervyj_vse", "pervyj_vse")):
                r = dict(period=per, h=h, vid=nm, bumaga="число бумаг, где ряд первый", pometka=pm, podpis=pod) | {f"qlike_{KR[m]}": int((sub[kol] == m).sum()) if m in q else np.nan for m in KR}
                if nm == "chislo_pervyj_vse":
                    chisla = sub["pervyj_vse"].value_counts()
                    r |= dict(n_ryadov_vse=len(qv), sostav_vse=", ".join(qv), chisla_vse="; ".join(f"{m} {n}" for m, n in chisla.items()))
                rows.append(r)
    return pd.DataFrame(rows)


def m17_po_ryadam(D: dict) -> pd.DataFrame:
    """М17 каждого ряда пула горизонта (`PD.ryady_vse`) и гибрида на срезах full, без 2022, т2019, по 03.02.2026; `gibrid_ustupaet` — М17 ряда ниже М17 гибрида (ряд лучше). Ряды — по возрастанию М17."""
    rows = []
    for per, src in (("full", "full"), ("full_bez2022", "full"), ("T2019", "T2019"), ("full2026", "full2026")):
        for h in PD.GOR:
            P, god = D[(src, h)], PD.okno_perioda(per)
            Q = P[P["date"].dt.year != 2022] if per == "full_bez2022" else P
            if not PD.est(Q, "f_gib"):
                continue
            mg = metr.m17(Q, "f_gib", god)
            x = [dict(period=per, h=h, ryad=m, stolbcy="+".join(PD.stolbcy(c)), m17_ryad=metr.m17(Q, c, god), m17_gibrid=mg) for m, c in PD.ryady_vse(Q, h).items()]
            rows += [r | dict(raznost=r["m17_ryad"] - mg, gibrid_ustupaet=bool(r["m17_ryad"] < mg)) for r in sorted(x, key=lambda r: r["m17_ryad"])]
    return pd.DataFrame(rows)


def poparno(D: dict) -> pd.DataFrame:
    """Попарные DM гибрида с тремя закрытыми, с лучшими рядами пула и с LSTM и HAR-J (точная) (они в 3.5 и 3.6): full, full без 2022, тест 2019, по 03.02.2026; три горизонта; Холм внутри горизонта
    (`p*_holm` — по всем парам горизонта: восемь рядов; `p*_holm3` — по трём закрытым)."""
    rows = []
    for per, src in (("full", "full"), ("full_bez2022", "full"), ("T2019", "T2019"), ("full2026", "full2026")):
        for h in PD.GOR:
            mod = PD.modeli(h)
            protiv = {m: mod[m] for m in ("HAR-J", "XGBoost", "LightGBM", *[n for n, _ in PD.PUL_LUCHSHIE], *[n for n, _ in PD.DOP_MODELI])}
            rows += PM.poparno(D[(src, h)], h, per, protiv)
    df = pd.DataFrame(rows)
    return PM.holm_vnutri(df)


def _kolonki(prefix: str) -> list:
    return [f"{prefix} h={h}" for h in PD.GOR]


def _met(D: dict, per: str, m: str) -> dict:
    """{h: metriki} модели `m` на срезе `per`."""
    return {h: PM.metriki(D[(per, h)], PD.modeli(h)[m] if m in PD.modeli(h) else "f_net", PD.okno_perioda(per)) for h in PD.GOR}


def _stroka_modeli(D: dict, per: str, m: str) -> dict:
    mt = _met(D, per, m)
    r = dict(period=IMYA_PERIODA[per], model=m)
    for nm, k in (("QLIKE", "qlike"), ("RMSE ×10⁴", "rmse"), ("MAE ×10⁴", "mae")):
        for h in PD.GOR:
            r[f"{nm} h={h}"] = np.nan if mt[h][k] is None else mt[h][k]
    for h in PD.GOR:
        r[f"n h={h}"] = mt[h]["n"]
    nul = [h for h in PD.GOR if mt[h]["qlike"] is None]
    r["pometka"] = (JDET if m == "Гибрид" and per in ("full2026", "full2026s") else "ряда в панели нет") if nul else ""
    return r | dict(podpis=podpis(D, per))


MODELI_35 = ("Гибрид", "LightGBM", "XGBoost", "HAR-J", "LSTM", "GRU", "GJR-GARCH", "HAR-J (точная)", "опора XGBoost", "HAR-C")


def tabl_3_5(D: dict) -> pd.DataFrame:
    """Образец `t35`: тест 2019, М17 (QLIKE), RMSE и MAE ×10⁴ по моделям и горизонтам; GJR-GARCH — рядов в панели нет."""
    return pd.DataFrame([_stroka_modeli(D, "T2019", m) for m in MODELI_35])


def tabl_3_6(D: dict) -> pd.DataFrame:
    """Образец `t36`: М17 full (2017–2025) и по 03.02.2026, с RMSE и MAE ×10⁴; для гибрида отдельной строкой — склейка (если есть), подписанная как не число периода."""
    return pd.DataFrame([_stroka_modeli(D, per, m) for per in periody(D) if per != "T2019" for m in (MODELI_35 if per != "full2026s" else MODELI_35[:1])])


def tabl_3_7(P: pd.DataFrame, *, s_gorizontom: bool = False) -> pd.DataFrame:
    """Образец `t37`: попарные DM гибрида (из POPARNO): Δ М17 (ряд − гибрид; плюс — гибрид лучше); статистика и p одного теста — в соседних столбцах: обычный DM с Ньюи — Уэстом (нормальное;
    основной по У-08) — DM, p односторонний («гибрид лучше»), p двусторонний; затем те же p с поправкой HLN (t, T − 1) — DM (HLN) и его p; Холм по каждому из двух тестов. Для пакетов круга 21 s_gorizontom сохраняет h из POPARNO."""
    h3, hv = "Холм (3 компоненты)", "Холм (все пары горизонта)"
    ren = {"protiv": "гибрид против", "raznost": "Δ М17 (ряд − гибрид)", "dm": "DM (обычный)", "p1": "p одност. (обычный)", "p2": "p двуст. (обычный)", "dm_hln": "DM (HLN)", "p1_hln": "p одност. (HLN)", "p2_hln": "p двуст. (HLN)",
           "p1_holm3": f"p одност. (обычный) {h3}", "p2_holm3": f"p двуст. (обычный) {h3}", "p1_holm": f"p одност. (обычный) {hv}", "p2_holm": f"p двуст. (обычный) {hv}",
           "p1_hln_holm3": f"p одност. (HLN) {h3}", "p2_hln_holm3": f"p двуст. (HLN) {h3}", "p1_hln_holm": f"p одност. (HLN) {hv}", "p2_hln_holm": f"p двуст. (HLN) {hv}"}
    ident = ["period", "h"] if s_gorizontom else ["period"]
    d = P[[*ident, *ren, "T", "pometka"]].copy()
    d["period"] = d["period"].map(IMYA_PERIODA)
    return d.rename(columns=ren)


def tabl_3_8(D: dict) -> pd.DataFrame:
    """Образец `t38`: строки «метрика модель», столбцы h = 1, 5, 22 дня; QLIKE (М17), RMSE и MAE ×10⁴; четыре модели; оба периода."""
    rows = []
    for per in periody(D)[:-1]:
        zm = ZAKR if per != "full2026s" else ZAKR[:1]
        mt = {m: _met(D, per, m) for m in zm}
        for nm, k in (("QLIKE", "qlike"), ("RMSE ×10⁴", "rmse"), ("MAE ×10⁴", "mae")):
            for m in zm:
                rows.append(dict(period=IMYA_PERIODA[per], stroka=f"{nm} {m}") | {f"h = {h} день": (np.nan if mt[m][h][k] is None else mt[m][h][k]) for h in PD.GOR}
                            | dict(pometka=JDET if m == "Гибрид" and per in ("full2026", "full2026s") and mt[m][1]["qlike"] is None else "", podpis=podpis(D, per)))
    return pd.DataFrame(rows)


SREZY_PERIODA = (("2017_2025", (2017, 2025)), ("2017_2026", (2017, 2026)), ("2026_yan_fev", (2026, 2026)))
RYADY_PERIODA = {"gibrid": "f_gib", "harj": "f_harj", "lgbm": "f_lgbm", "xgb": "f_xgb"}  # LightGBM h5 — прогноз `f_lgbm`, как в `krug_7/PERIOD_2026.csv`
def podpis_sreza(pul: str, srez: str, n: int) -> str:
    """Подпись среза `PERIOD_2026` своим именем: число периода — только «2017 – 03.02.2026» на пуле 2026; остальные срезы подписаны тем, что они есть."""
    if pul == "sklejka":
        return "склейка: полный пул 2017–2025 + строки 2026 — не число периода"
    if pul == "polnyj":
        return "полный пул, тест 2019" if srez == "t2019" else "полный пул, 2017–2025"
    return {"2017_2025": "2017–2025 на пуле 2026 года (урезанный пул; для сравнения с полным пулом)", "2017_2026": "2017 – 03.02.2026 на пуле 2026 года на всей ленте — число периода",
            "2026_yan_fev": f"только 05.01–03.02.2026 на пуле 2026 года ({n} строк; одна пара месяцев — не статистика)"}[srez]


def period_2026(D: dict) -> pd.DataFrame:
    """PERIOD_2026: гибрид и три закрытые компоненты по срезам: полный пул 2017–2025; пул 2026 (2017–2025, 2017 – 03.02.2026, 05.01–03.02.2026); склейка 2017 – 03.02.2026; тест 2019. Две цифры «2017 – 03.02.2026» —
    разные числа, каждая с подписью. Те же ключи (h, pul, srez, ryad), что в `krug_7/PERIOD_2026.csv`, — по ним сверка."""
    rows = []
    for h in PD.GOR:
        for pul, per, sr in (("polnyj", "full", SREZY_PERIODA[:1]), ("urezannyj", "full2026", SREZY_PERIODA), ("sklejka", "full2026s", SREZY_PERIODA[1:2]), ("polnyj", "T2019", (("t2019", (2019, 2019)),))):
            if (per, h) not in D:
                continue
            for srez, god in sr:
                Q = D[(per, h)]
                Q = Q[(Q["date"].dt.year >= god[0]) & (Q["date"].dt.year <= god[1])]
                for ryad, col in RYADY_PERIODA.items():
                    rows.append(dict(h=h, pul=pul, srez=srez, ryad=ryad, m17=metr.m17(Q, col, god) if PD.est(Q, col) else np.nan, n_strok=len(Q), podpis=podpis_sreza(pul, srez, len(Q))))
    return pd.DataFrame(rows)
