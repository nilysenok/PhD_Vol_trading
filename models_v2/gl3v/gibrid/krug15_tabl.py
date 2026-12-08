"""Таблицы круга 15 (К18): REZ, SLOI_B (ДКб, Рх), SOCHETANIYA (семь сочетаний, правило С), CEPOCHKA_S, ZNACH, PO_GODAM_S, SRABOTAL, PARAMETRY, KONTROL, VKLAD_GOD_MES, SVERKA_KRUGOV, PERIOD_2026, реестры и ряды Г15п и цепочки С.

Имена рядов в панелях: `G7d`; `G15p` — Г7д с принятыми слоями части Б (алиас); `S` — цепочка С (выбранные сочетания поверх Г15п); `S_g7d` — те же сочетания поверх Г7д; `G15_<слои>` — сочетания и слои отдельно поверх Г7д (`cepochka_s.imya`); `*_k` — контроли.
Статус цепочки С — `cepochka_s.STATUS_S`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import cepochka_s as CS, krug10_tabl as T10, krug14_tabl as T14, krug8_tabl as T8, metr, potolki as POT, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import PLANKI_1, SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_15"
POMETKA, STATUS_S = T8.POMETKA, CS.STATUS_S
EPS, _m = T10.EPS, T10._m
SLOI_B = {"DKb": ("ДКб", "G15_DKb"), "Rh": ("Рх", "G15_Rh")}
SLOI_ALL = SLOI_B | {L: (CS.RUS[L], CS.imya((L,))) for L in CS.PORYADOK}
KONTROL = {L: v + "_k" for L, (_, v) in SLOI_ALL.items()}
KRUGI = {"Lp": ("krug_9", "G9", "G7p"), "Rs": ("krug_11", "G11_Rs", "G7p"), "Og": ("krug_14", "G14_Og", "G7d")}  # слой отдельно: круг, вариант слоя, основа круга


def izmenil_b(Pf: dict) -> dict:
    """Слой части Б отдельно поверх Г7д не пуст на full горизонта: ряд отличается от Г7д больше чем на 1e-12 (относительно); ключ (слой, h)."""
    return {(L, h): bool(np.abs(Pf[h][f"f_{v}"].to_numpy() / Pf[h]["f_G7d"].to_numpy() - 1).max() > EPS) for L, (_, v) in SLOI_B.items() for h in GOR}


def kontrol_vse(rez_df: pd.DataFrame) -> dict:
    """Контроль слоёв (две части Б и три слоя части А) на full по горизонтам, где контроль считался: выигрыш слоя и контроля к Г7д (плюс — ниже Г7д); «исчез» — М17 контроля не ниже М17 Г7д."""
    out = {}
    for L, k in KONTROL.items():
        for h in GOR:
            if ((rez_df["pravilo"] == k) & (rez_df["h"] == h)).any():
                g, a, c = _m(rez_df, "G7d", h, "full"), _m(rez_df, SLOI_ALL[L][1], h, "full"), _m(rez_df, k, h, "full")
                out.setdefault(L, {})[h] = dict(vyigrysh=g - a, vyigrysh_kontrol=g - c, ischez=T14.ischez(g, c))
    return out


def prinyatie_b(rez_df: pd.DataFrame, izm: dict, ctl: dict) -> dict:
    """Правило К17 для слоёв части Б: ниже Г7д на full на всех горизонтах, где слой не пуст, не выше на т2019 (допуск 1e-12), контроль выигрыша не даёт; причина словами."""
    out = {}
    for L, (_, v) in SLOI_B.items():
        hs = [h for h in GOR if izm[(L, h)]]
        full_ne = [h for h in hs if not _m(rez_df, v, h, "full") < _m(rez_df, "G7d", h, "full")]
        t19 = [(h, _m(rez_df, v, h, "T2019") - _m(rez_df, "G7d", h, "T2019")) for h in hs if _m(rez_df, v, h, "T2019") > _m(rez_df, "G7d", h, "T2019") + EPS]
        kon_ne = [h for h in hs if not ctl[L][h]["ischez"]]
        pr = ["слой пуст на всех горизонтах"] if not hs else []
        pr += ["на full не ниже Г7д: h" + ", h".join(map(str, full_ne))] if full_ne else []
        pr += ["на т2019 выше Г7д: " + ", ".join(f"h{h} ({d:+.5f})" for h, d in t19)] if t19 else []
        pr += ["контроль дал выигрыш: h" + ", h".join(map(str, kon_ne))] if kon_ne else []
        out[L] = dict(prinyat=not pr, ne_pust_na=hs, prichina="; ".join(pr) if pr else "ниже на full на горизонтах слоя, т2019 не выше, контроль без выигрыша")
    return out


def baza_g15p(pr: dict) -> tuple:
    """База Г15п: (ДКб, Рх) — 1, если слой принят; имя ряда (`G7d`, если ничего не принято)."""
    b = (int(pr["DKb"]["prinyat"]), int(pr["Rh"]["prinyat"]))
    return b, ("G15_" + "_".join(L for L, x in zip(("DKb", "Rh"), b) if x)) if any(b) else "G7d"


def varianty_h(P: pd.DataFrame) -> tuple:
    """Имена вариантов в панели: `G7d`, `G15_*`, алиасы `G15p`, `S`, `S_g7d` (если есть)."""
    return tuple(c[2:] for c in P if c.startswith("f_G15") or c in ("f_G7d", "f_S", "f_S_g7d"))


def rez_vse(Pf: dict, Pt: dict, komp: dict) -> pd.DataFrame:
    return pd.DataFrame([x for h in GOR for x in T14.rez(h, Pf[h], Pt[h], komp[h], varianty_h(Pf[h]))])


def sloi_b(h, Pf, Pt, komp, pr, izm) -> list:
    """SLOI_B: ДКб и Рх отдельно поверх Г7д (приращение, принятие с причиной, пуст ли на горизонте) и контроль."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G7d", per)
        spec = [(L, s, v, "принят" if pr[L]["prinyat"] else "не принят", pr[L]["prichina"], "нет" if izm[(L, h)] else "да") for L, (s, v) in SLOI_B.items()]
        spec += [(L, f"{s} контроль", KONTROL[L], "—", "—", "—") for L, (s, _) in SLOI_B.items() if f"f_{KONTROL[L]}" in P]  # ДКб на h22 пуст — контроля нет
        for L, sloj, v, prin, prich, pust in spec:
            m = m17_per(P, f"f_{v}", per)
            rows.append(dict(h=h, period=per, sloj=sloj, ryad=v, m17=m, prirashchenie=m - g, ot_g7d_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1), m17_luchshej=b["m17"],
                             ot_luchshej_pct=100 * (m / b["m17"] - 1), prinyat=prin, prichina=prich, pust_na_gorizonte=pust))
    return rows


def sochetaniya(vyb: dict, rez_df: pd.DataFrame) -> pd.DataFrame:
    """SOCHETANIYA: семь сочетаний К18 — М17 на full, без 2022, тесте 2019, приращение к Г7д, годность по правилу С с причиной, выбранное; `vyb` — {h: результат `cepochka_s.vybrat`}."""
    rows = []
    for h in GOR:
        for r in vyb[h]["rows"]:
            m = {per: _m(rez_df, r["imya"], h, per) for per in PERIODY}
            g = {per: _m(rez_df, "G7d", h, per) for per in PERIODY}
            rows.append(dict(h=h, sochetanie=CS.podpis(r["sostav"]), ryad=r["imya"], m17_full=m["full"], m17_bez2022=m["full_bez2022"], m17_t2019=m["T2019"], pr_full=m["full"] - g["full"],
                             pr_bez2022=m["full_bez2022"] - g["full_bez2022"], pr_t2019=m["T2019"] - g["T2019"], godno="да" if r["godno"] else "нет", prichina=r["prichina"], vybrano="да" if vyb[h]["vybrano"] == r["sostav"] else "нет"))
    return pd.DataFrame(rows)


def cepochka_s_tabl(rez_df: pd.DataFrame, vyb: dict, g15p: str) -> pd.DataFrame:
    """CEPOCHKA_S: шесть чисел (и без 2022) цепочки С, Г15п и Г7д: цель, факт, отклонение, к Г7д, к лучшей компоненте, статус; состав цепочки С по горизонтам; подпись статуса."""
    d = rez_df[rez_df["pravilo"].isin(["S", "G15p", "G7d"])].copy()
    d["status_chisla"] = ["взята" if x.m17 <= x.cel else "не взята" if x.cel == x.cel else "цели нет" for x in d.itertuples()]
    d["sostav"] = [CS.podpis(vyb[h]["vybrano"] or ()) if p == "S" else (g15p if p == "G15p" else "основа Г7д") for h, p in zip(d["h"], d["pravilo"])]
    d["status"] = np.where(d["pravilo"] == "S", STATUS_S, np.where(d["pravilo"] == "G15p", "основная цепочка Г15п", "принятая цепочка Г7д"))
    return d.rename(columns={"pravilo": "ryad"})[["h", "period", "ryad", "sostav", "m17", "cel", "ot_celi", "ot_celi_pct", "status_chisla", "m17_g7d", "ot_g7d", "ot_g7d_pct", "luchshaya", "m17_luchshej", "ot_luchshej", "ot_luchshej_pct", "status"]]


def znach(Pf: dict, Pt: dict) -> list:
    """Г7д, Г15п, цепочка С и «цепочка со своим сочетанием на h22» (h1, h5 — как у цепочки С) против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    ryady = {"G7d": {h: "f_G7d" for h in GOR}, "G15p": {h: "f_G15p" for h in GOR}, "S": {h: "f_S" for h in GOR}}
    ryady |= {"S_h22_" + "_".join(s): {1: "f_S", 5: "f_S", 22: f"f_{CS.imya(s)}"} for s in CS.KOMBINACII[22]}
    rows = []
    for imya, cols in ryady.items():
        for h in GOR:
            c = cols[h]
            rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf[h], c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf[h], c, h, bez_2022=True)),
                     dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt[h], c, h, god=(2019, 2019)))]
    return rows


def po_godam(Pf: dict) -> pd.DataFrame:
    """PO_GODAM_S: М17 цепочки С, Г15п и Г7д по годам даты прогноза (2017–2025), три горизонта; разность к Г7д."""
    rows = []
    for h in GOR:
        for god in range(2017, 2026):
            m = {r: metr.m17(Pf[h], f"f_{r}", (god, god)) for r in ("S", "G15p", "G7d")}
            rows.append(dict(h=h, god=god, n_strok=int((Pf[h]["date"].dt.year == god).sum()), m17_S=m["S"], m17_G15p=m["G15p"], m17_G7d=m["G7d"], S_minus_G7d=m["S"] - m["G7d"]))
    return pd.DataFrame(rows)


def srabotal(h, Pf, Pt, vyb_h) -> list:
    """SRABOTAL: доля строк, где ряд отличается от Г7д больше чем на 1e-12, и средний множитель (по сработавшим и по всем) — слои отдельно, цепочка С и вклад каждого слоя выбранного сочетания (`<слой>_v_S`: S поверх Г7д к тому же сочетанию без слоя); по годам даты прогноза (год 0 — весь срез)."""
    rows, sost = [], vyb_h or ()
    pary = [(v, "f_" + v, "f_G7d") for v in varianty_h(Pf) if v.startswith("G15_") and not v.endswith("_k") and v.count("_") == 1] + [("S", "f_S", "f_G7d")]
    pary += [(f"{L}_v_S", "f_S_g7d", "f_" + CS.imya(tuple(x for x in sost if x != L))) for L in sost]
    for per, P in (("full", Pf), ("T2019", Pt[Pt["date"].dt.year == 2019])):
        for imya, num, den in pary:
            r = P[num].to_numpy() / P[den].to_numpy()
            d = pd.DataFrame(dict(god=P["date"].dt.year.to_numpy(), r=r, srab=np.abs(r - 1) > EPS))
            for god, x in [(0, d), *d.groupby("god")]:
                s = x[x["srab"]]
                rows.append(dict(h=h, period=per, ryad=imya, god=int(god), n_strok=len(x), n_srabotalo=len(s), dolya=len(s) / len(x), mnozhitel_srab=float(s["r"].mean()) if len(s) else np.nan, mnozhitel_vse=float(x["r"].mean())))
    return rows


def parametry(h, Pf, tabs: dict) -> list:
    """PARAMETRY (full 2017–2025): γ слоя Рс и Рх, τ и s² Рх на первую дату месяца; по бумагам и месяцам — n_i, ĉ_i, общий c и c_i слоя ДКб (по таблице слоя)."""
    P, rows = Pf[Pf["date"].dt.year.between(2017, 2025)], []
    P = P.assign(mes=P["date"].dt.strftime("%Y-%m"))
    first = P[P["date"] == P.groupby("mes")["date"].transform("min")].drop_duplicates("mes")
    for r in first.itertuples():
        for razdel, imya, val in (("gamma_Rs", "gamma", getattr(r, "rs_g", np.nan)), ("gamma_Rh", "gamma", getattr(r, "rh_g", np.nan)), ("tau_Rh", "tau_s2", getattr(r, "rh_tau", np.nan))):
            if np.isfinite(val):
                rows.append(dict(razdel=razdel, h=h, mesyac=r.mes, bumaga=np.nan, imya=imya, znach=float(val), n=np.nan))
    tk = sorted(Pf["ticker"].unique())
    for r in tabs.get("G15_DKb", pd.DataFrame()).itertuples():
        for imya, val in (("c_hat", r.c_hat), ("c", r.c), ("c_i", r.c_i)):
            if np.isfinite(val):
                rows.append(dict(razdel="DKb", h=h, mesyac=str(r.d0)[:7], bumaga=tk[r.bumaga], imya=imya, znach=float(val), n=int(r.n_i)))
    return rows


def kontrol_tabl(h, Pf, Pt) -> list:
    """KONTROL: М17 Г7д, слоя и контроля по срезам, выигрыши к Г7д, «выигрыша нет» по критерию К18 — все пять слоёв, где контроль считался."""
    rows = []
    for per in PERIODY:
        P = _srez(Pf, Pt, per)
        for L, k in KONTROL.items():
            if f"f_{k}" in P:
                g, a, c = (m17_per(P, f"f_{v}", per) for v in ("G7d", SLOI_ALL[L][1], k))
                rows.append(dict(h=h, period=per, sloj=SLOI_ALL[L][0], m17_g7d=g, m17_sloj=a, m17_kontrol=c, vyigrysh=g - a, vyigrysh_kontrol=g - c, vyigrysh_net="да" if T14.ischez(g, c) else "нет"))
    return rows


def vklad(h, Pf) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год): Г7д, Г15п, цепочка С, слои части Б и слои части А отдельно; разность к Г7д."""
    v = POT.vklad(Pf, ["f_G7d", "f_G15p", "f_S"] + [f"f_{x}" for x in varianty_h(Pf) if x.startswith("G15_") and not x.endswith("_k") and x.count("_") == 1])
    v["ryad"] = v["ryad"].str[2:]
    g = v[v["ryad"] == "G7d"].set_index(["god", "mes"])["vklad"]
    v["razn_k_G7d"] = v["vklad"] - g.reindex(pd.MultiIndex.from_frame(v[["god", "mes"]])).to_numpy()
    return v.assign(h=h)[["h", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok", "razn_k_G7d"]]


def sverka_krugov(rez_df: pd.DataFrame) -> pd.DataFrame:
    """SVERKA_KRUGOV: приращение слоя отдельно поверх Г7д (круг 15) против приращения того же слоя в своём круге (К12 Лп, К14 Рс — поверх Г7п; К17 Ог — поверх Г7д); разность и разность основ (М17 Г7д − М17 основы круга) — объяснение расхождения числом."""
    rows = []
    for L, (krug, v, osnova) in KRUGI.items():
        old = pd.read_csv(puti.REPO / f"docs/plany/gibrid/{krug}/REZ.csv")
        for h in GOR:
            if not ((rez_df["pravilo"] == SLOI_ALL[L][1]) & (rez_df["h"] == h)).any():
                continue
            for per in PERIODY:
                o = old[(old["h"] == h) & (old["period"] == per)].set_index("pravilo")["m17"]
                nov = _m(rez_df, SLOI_ALL[L][1], h, per) - _m(rez_df, "G7d", h, per)
                star = o[v] - o[osnova]
                rows.append(dict(sloj=SLOI_ALL[L][0], h=h, period=per, krug=krug, osnova_kruga=osnova, prirashchenie_k15=nov, prirashchenie_kruga=star, raznost=nov - star, raznost_osnov=_m(rez_df, "G7d", h, per) - o[osnova]))
    return pd.DataFrame(rows)


def ryady(R: dict, y: dict, vyb: dict) -> dict:
    """Ряды Г15п, цепочки С и каждого сочетания h22: full (все строки), T2019 (год 2019), Y2026 (строки 2026 года), `*_pul2026_2017_2025` (2017–2025 на пуле 2026 года) × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for h in GOR:
        nm = {"G15p": "f_G15p", "S": "f_S"} | ({CS.imya(s): f"f_{CS.imya(s)}" for s in CS.KOMBINACII[22]} if h == 22 else {})
        for imya, col in nm.items():
            P = R["full"][h]["P"]
            out[f"{imya}_full_h{h}"] = T8._ryad(P, col)
            out[f"{imya}_T2019_h{h}"] = T8._ryad(R["T2019"][h]["P"][R["T2019"][h]["P"]["date"].dt.year == 2019], col)
            Y = y[h]["P"]
            out[f"{imya}_Y2026_h{h}"] = T8._ryad(Y[Y["date"].dt.year == 2026], col)
            out[f"{imya}_pul2026_2017_2025_h{h}"] = T8._ryad(Y[Y["date"].dt.year <= 2025], col)
    return out


def period_2026(R: dict, y: dict) -> tuple:
    """PERIOD_2026: Г7д, Г15п, цепочка С и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; SOSTAV_2026 — ряды пула."""
    ryady_ = (("G7d", "f_G7d"), ("G15p", "f_G15p"), ("S", "f_S"), ("harj", "f_harj"), ("lgbm", "f_lgbm"), ("xgb", "f_xgb"))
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
    sost = pd.DataFrame([dict(h=h, n_ryadov=len(y[h]["cols"]), ryady=" ".join(c[2:] for c in y[h]["cols"])) for h in GOR])
    return d, sost


POMETKI_K = {"G15_DKb_k": "контроль ДКб: коэффициенты переставлены между бумагами по кругу", "G15_Rh_k": "контроль Рх: ряд s² сдвинут на 250 строк внутри бумаги", "G15_Og_k": "контроль Ог: ряд ln S сдвинут на 250 строк внутри бумаги",
             "G15_Rs_k": "контроль Рс: ряд s² сдвинут на 250 строк внутри бумаги", "G15_Lp_k": "контроль Лп: множитель сдвинут на 250 дат"}


def vid(pravilo: str, h: int) -> str:
    """Вид открытия: «основное» — сочетания К18 на своём горизонте (из них собрана цепочка С) и цепочка С; «контроль»; прочее — «просмотр»."""
    if pravilo.endswith("_k"):
        return "контроль"
    return "основное" if pravilo == "S" or any(pravilo == CS.imya(s) for s in CS.KOMBINACII[h]) else "просмотр"


def pometka(pravilo: str, h: int) -> str:
    if pravilo in POMETKI_K:
        return POMETKI_K[pravilo]
    if pravilo in ("S", "G15p"):
        return STATUS_S if pravilo == "S" else "основная цепочка Г15п (Г7д с принятыми слоями части Б)"
    one = pravilo.count("_") == 1 and pravilo != "G15_DKb" and pravilo != "G15_Rh"
    return POMETKA + ("; слой отдельно — сверка с кругами 9, 11, 14 (не кандидат С)" if one and vid(pravilo, h) == "просмотр" else "")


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
        rows.append(dict(nomer=len(rows) + 1, krug=15, pravilo=r.pravilo, vid=vid(r.pravilo, r.gorizont), period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def popytki_otkrytiya(tab: dict, reg_dir, baza_est: bool) -> tuple:
    """Попытки и открытия листа: варианты REZ (кроме Г7д — число уже в круге 13 — и алиасов: `S_g7d` всегда, `G15p` и `S` — пока их ряды не новые, т. е. без принятых слоёв части Б; если слой принят, они новые), цепочка С и Г15п на пуле 2026 года (если слой принят или сочетание выбрано)."""
    iskl = {"G7d", "S_g7d"} | (set() if baza_est else {"G15p", "S"})
    r = tab["REZ"][~tab["REZ"]["pravilo"].isin(iskl)]
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=[pometka(p, h) for p, h in zip(r["pravilo"], r["h"])]))
    q = tab["PERIOD_2026"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"].isin(["S", "G15p"] if baza_est else ["S"]))]  # Г15п на пуле 2026 года — новые числа, только если слой части Б принят
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 15)
    p.insert(2, "kartochka", "K18")
    return p, otkrytiya(p, reg_dir)


def reshenie(Pf: dict, Pt: dict, komp: dict) -> dict:
    """Решения круга до алиасов: принятие частей Б (Г15п), контроль слоёв, правило С по горизонтам (выбранные составы). Только по full и т2019."""
    rez_df = rez_vse(Pf, Pt, komp)
    izm, ctl = izmenil_b(Pf), kontrol_vse(rez_df)
    pr = prinyatie_b(rez_df, izm, ctl)
    baza, g15p = baza_g15p(pr)

    def M(v, h, per):
        x = rez_df[(rez_df["pravilo"] == v) & (rez_df["h"] == h) & (rez_df["period"] == per)]["m17"]
        return float(x.iloc[0]) if len(x) else float("nan")

    vyb = {h: CS.vybrat(h, M, lambda L, h_: ctl.get(L, {}).get(h_, {}).get("ischez", True)) for h in GOR}
    return dict(izm=izm, ctl=ctl, pr=pr, baza=baza, g15p=g15p, vyb=vyb, sost={h: vyb[h]["vybrano"] or () for h in GOR})


def tablicy_vse(R: dict, y: dict, komp: dict, reg_dir, dec: dict) -> tuple:
    """Таблицы круга 15 по панелям с алиасами (`G15p`, `S`, `S_g7d`) и решениям `reshenie`."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    rez_df = rez_vse(Pf, Pt, komp)
    tabs = {h: R["full"][h]["tab"] for h in GOR}
    tab = {"REZ": rez_df, "SLOI_B": pd.DataFrame([x for h in GOR for x in sloi_b(h, Pf[h], Pt[h], komp[h], dec["pr"], dec["izm"])]), "SOCHETANIYA": sochetaniya(dec["vyb"], rez_df),
           "CEPOCHKA_S": cepochka_s_tabl(rez_df, dec["vyb"], dec["g15p"]), "ZNACH": pd.DataFrame(Z.s_holm(znach(Pf, Pt))), "PO_GODAM_S": po_godam(Pf),
           "SRABOTAL": pd.DataFrame([x for h in GOR for x in srabotal(h, Pf[h], Pt[h], dec["sost"][h])]), "PARAMETRY": pd.DataFrame([x for h in GOR for x in parametry(h, Pf[h], tabs[h])]),
           "KONTROL": pd.DataFrame([x for h in GOR for x in kontrol_tabl(h, Pf[h], Pt[h])]), "VKLAD_GOD_MES": pd.concat([vklad(h, Pf[h]) for h in GOR], ignore_index=True), "SVERKA_KRUGOV": sverka_krugov(rez_df)}
    tab["PERIOD_2026"], tab["SOSTAV_2026"] = period_2026(R, y)
    tab["POPYTKI_k15"], tab["OTKRYTIYA_k15"] = popytki_otkrytiya(tab, reg_dir, any(dec["baza"]))
    return tab, ryady(R, y, dec["vyb"])


def planki(r: pd.DataFrame, z: pd.DataFrame, imya: str) -> dict:
    """Планки 0–3 (Г-001) ряда `imya` из REZ и ZNACH: 0 — на full и т2019 не хуже лучшей компоненты на всех горизонтах; 1 — 0,300 / 0,600 / 0,700 на full; 2 — p < 0,01 (двусторонний; Холм 3); 3 — число взятых целей из шести."""
    g = r[r["pravilo"] == imya]
    f, t = g[g["period"] == "full"].set_index("h"), g[g["period"] == "T2019"].set_index("h")
    p = z[(z["pravilo"] == imya) & (z["period"] == "full")].set_index("h")
    return dict(p0=all(f.loc[h, "ot_luchshej"] <= 0 and t.loc[h, "ot_luchshej"] <= 0 for h in GOR), p1=all(f.loc[h, "m17"] <= PLANKI_1[h] for h in GOR), p2=all(p.loc[h, "p2"] < 0.01 for h in GOR),
                p2_holm3=all(p.loc[h, "p2_holm3"] < 0.01 for h in GOR), p3=int(sum(x["m17"] <= x["cel"] for per in (f, t) for _, x in per.iterrows())))


def shest_chisel(out_t) -> str:
    """Шесть чисел цепочки С, Г15п и Г7д (цель / факт / отклонение / к Г7д / к лучшей / статус), без 2022 и планки 0–3 — из записанных `REZ.csv` и `ZNACH.csv`."""
    r, z, s = pd.read_csv(out_t / "REZ.csv"), pd.read_csv(out_t / "ZNACH.csv"), []
    for imya in ("S", "G15p", "G7d"):
        g = r[r["pravilo"] == imya]
        s += [f"{imya}: Число        Цель   Факт     Откл.   К Г7д    К лучш.  Статус"]
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                cel = f"{x['cel']:.3f}" if x["cel"] == x["cel"] else "  —  "
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {x['ot_celi_pct'] if x['cel'] == x['cel'] else float('nan'):+6.1f} % {x['ot_g7d_pct']:+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
        p = planki(r, z, imya)
        s.append(f"{imya}: планка 0 {'да' if p['p0'] else 'нет'}; 1 {'да' if p['p1'] else 'нет'}; 2 {'да' if p['p2'] else 'нет'} (Холм 3: {'да' if p['p2_holm3'] else 'нет'}); 3: {p['p3']} из 6")
    return "\n".join(s)
