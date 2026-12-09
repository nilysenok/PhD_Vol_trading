"""Таблицы круга 16, часть Б (К19, Z28): REZ_B, SLOI_B (слои отдельно поверх Г7д: приращения, принятие с причиной), KONTROL_B, PO_GODAM_B (приращение по годам; сравнение с Пс круга 12, Ос круга 14, ДКб круга 15), YACHEJKI_B (множители ячеек до и после усечения),
ZNACH_B, PERIOD_2026_B, SOSTAV_2026_B, реестры (`POPYTKI_k16b`, `OTKRYTIYA_k16b`) и ряды Г16б и слоёв.

Имена рядов в панелях: `G7d`; `G16b` — Г7д с принятыми слоями (алиас; нет принятых — копия Г7д); `G16b_<слой>` — слой отдельно поверх Г7д (`Pu`, `Osu`, `DKm`); `*_k` — контроли.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug8_tabl as T8, krug10_tabl as T10, krug14_tabl as T14, krug15_tabl as T15, metr, potolki as POT, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_16"
POMETKA, EPS, _m = T8.POMETKA, T10.EPS, T10._m
PORYADOK = ("Pu", "Osu", "DKm")
RUS = {"Pu": "Пу", "Osu": "Осу", "DKm": "ДКм"}
SLOI = {L: (RUS[L], f"G16b_{L}") for L in PORYADOK}
KONTROL = {L: v + "_k" for L, (_, v) in SLOI.items()}
STARYE = {"Pu": ("krug_12", "G12_Ps", "razn_k_G7p", "Пс (круг 12, поверх Г7п)"), "Osu": ("krug_14", "G14_Os", "razn_k_G7d", "Ос (круг 14, поверх Г7д)"), "DKm": ("krug_15", "G15_DKb", "razn_k_G7d", "ДКб (круг 15, поверх Г7д)")}
POMETKI_K = {"G16b_Pu_k": "контроль Пу: даты скачков бумаг сдвинуты на 250", "G16b_Osu_k": "контроль Осу: даты общих скачков сдвинуты на 250", "G16b_DKm_k": "контроль ДКм: коэффициенты переставлены между бумагами по кругу"}


def varianty_h(P: pd.DataFrame) -> tuple:
    """Имена вариантов в панели: `G7d`, `G16b_*`, алиас `G16b` (если есть)."""
    return tuple(c[2:] for c in P if c.startswith("f_G16b") or c == "f_G7d")


def rez_vse(Pf: dict, Pt: dict, komp: dict) -> pd.DataFrame:
    return pd.DataFrame([x for h in GOR for x in T14.rez(h, Pf[h], Pt[h], komp[h], varianty_h(Pf[h]))])


def izmenil(Pf: dict) -> dict:
    """Слой отдельно поверх Г7д не пуст на full горизонта: ряд отличается от Г7д больше чем на 1e-12 (относительно); ключ (слой, h)."""
    return {(L, h): bool(np.abs(Pf[h][f"f_{v}"].to_numpy() / Pf[h]["f_G7d"].to_numpy() - 1).max() > EPS) for L, (_, v) in SLOI.items() for h in GOR}


def kontrol_vse(rez_df: pd.DataFrame) -> dict:
    """Контроль слоёв на full по горизонтам, где контроль считался: выигрыш слоя и контроля к Г7д (плюс — ниже Г7д); «исчез» — М17 контроля не ниже М17 Г7д."""
    out = {}
    for L, k in KONTROL.items():
        for h in GOR:
            if ((rez_df["pravilo"] == k) & (rez_df["h"] == h)).any():
                g, a, c = _m(rez_df, "G7d", h, "full"), _m(rez_df, SLOI[L][1], h, "full"), _m(rez_df, k, h, "full")
                out.setdefault(L, {})[h] = dict(vyigrysh=g - a, vyigrysh_kontrol=g - c, ischez=T14.ischez(g, c))
    return out


def prinyatie(rez_df: pd.DataFrame, izm: dict, ctl: dict) -> dict:
    """Правило К08–К17 (К19: не смягчено): слой отдельно поверх Г7д ниже на full на всех горизонтах, где не пуст, не выше на т2019 на всех таких горизонтах (допуск 1e-12), контроль выигрыша не даёт; причина словами."""
    out = {}
    for L, (_, v) in SLOI.items():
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


def reshenie(Pf: dict, Pt: dict, komp: dict) -> dict:
    """Решения круга до алиасов: принятие слоёв, контроль; `sost` — принятые слои в порядке цепочки (Пу → Осу → ДКм); `g16b` — имя ряда Г16б (`G7d`, если ничего не принято)."""
    rez_df = rez_vse(Pf, Pt, komp)
    izm, ctl = izmenil(Pf), kontrol_vse(rez_df)
    pr = prinyatie(rez_df, izm, ctl)
    sost = tuple(L for L in PORYADOK if pr[L]["prinyat"])
    return dict(izm=izm, ctl=ctl, pr=pr, sost=sost, g16b="G16b_" + "_".join(sost) if sost else "G7d")


def sloi_b(h, Pf, Pt, komp, pr, izm) -> list:
    """SLOI_B: слои отдельно поверх Г7д (приращение, принятие с причиной, пуст ли на горизонте) и контроли."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G7d", per)
        spec = [(L, s, v, "принят" if pr[L]["prinyat"] else "не принят", pr[L]["prichina"], "нет" if izm[(L, h)] else "да") for L, (s, v) in SLOI.items()]
        spec += [(L, f"{s} контроль", KONTROL[L], "—", "—", "—") for L, (s, _) in SLOI.items() if f"f_{KONTROL[L]}" in P]  # ДКм на h22 пуст — контроля нет
        for L, sloj, v, prin, prich, pust in spec:
            m = m17_per(P, f"f_{v}", per)
            rows.append(dict(h=h, period=per, sloj=sloj, ryad=v, m17=m, prirashchenie=m - g, ot_g7d_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1), m17_luchshej=b["m17"],
                             ot_luchshej_pct=100 * (m / b["m17"] - 1), prinyat=prin, prichina=prich, pust_na_gorizonte=pust))
    return rows


def kontrol_tabl(h, Pf, Pt) -> list:
    """KONTROL_B: М17 Г7д, слоя и контроля по срезам, выигрыши к Г7д, «выигрыша нет» по критерию К19 — слои, где контроль считался."""
    rows = []
    for per in PERIODY:
        P = _srez(Pf, Pt, per)
        for L, k in KONTROL.items():
            if f"f_{k}" in P:
                g, a, c = (m17_per(P, f"f_{v}", per) for v in ("G7d", SLOI[L][1], k))
                rows.append(dict(h=h, period=per, sloj=SLOI[L][0], m17_g7d=g, m17_sloj=a, m17_kontrol=c, vyigrysh=g - a, vyigrysh_kontrol=g - c, vyigrysh_net="да" if T14.ischez(g, c) else "нет"))
    return rows


def znach(Pf: dict, Pt: dict) -> list:
    """Г7д, Г16б и каждый слой против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in ("G7d", "G16b", *[v for _, v in SLOI.values()]):
        for h in GOR:
            c = f"f_{imya}"
            rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf[h], c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf[h], c, h, bez_2022=True)),
                     dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt[h], c, h, god=(2019, 2019)))]
    return rows


def po_godam(h, Pf, reg=None) -> pd.DataFrame:
    """PO_GODAM_B: приращение каждого слоя к Г7д по годам даты прогноза (2017–2025): М17 года, вклад года в М17 full (`razn_vklad`, как `razn_k_*` в VKLAD_GOD_MES кругов) и тот же вклад исходного слоя своего круга (Пс — круг 12 поверх Г7п, Ос — круг 14, ДКб — круг 15)."""
    reg = reg or puti.REPO / "docs/plany/gibrid"
    rez = [f"f_{v}" for _, v in SLOI.values()]
    vk = POT.vklad(Pf, ["f_G7d", *rez])
    vk = vk[vk["mes"] == 0].set_index(["ryad", "god"])["vklad"]
    rows = []
    for L, (s, v) in SLOI.items():
        krug, ryad, col, podpis = STARYE[L]
        old = pd.read_csv(reg / krug / "VKLAD_GOD_MES.csv").query("h == @h and ryad == @ryad and mes == 0").set_index("god")[col]
        for god in range(2017, 2026):
            cp = (Pf["date"].dt.year == god).to_numpy()
            if not cp.any():
                continue
            g, a = metr.m17(Pf, "f_G7d", (god, god)), metr.m17(Pf, f"f_{v}", (god, god))
            rows.append(dict(h=h, god=god, sloj=s, n_strok=int(cp.sum()), m17_g7d=g, m17_sloj=a, prirashchenie_goda=a - g, razn_vklad=vk[(f"f_{v}", god)] - vk[("f_G7d", god)], staryj_sloj=podpis, razn_vklad_staryj=float(old.get(god, np.nan))))
    return pd.DataFrame(rows)


def yachejki(h, Pf) -> list:
    """YACHEJKI_B (full 2017–2025): множитель ячейки до (`mnozhitel_do`, слой В без усечения) и после усечения (`mnozhitel_posle`) по слою, ячейке и году: среднее по месяцам года и значение на декабрь (последний месяц года с ячейкой), число известных строк и квантиль на декабрь."""
    rows = []
    for L in ("pu", "osu"):
        P = Pf[Pf["date"].dt.year.between(2017, 2025) & (Pf[f"{L}_yach"] > 0)]
        P = P.assign(god=P["date"].dt.year, mes=P["date"].dt.month, yach=P[f"{L}_yach"].astype(int))
        m = P.groupby(["god", "mes", "yach"]).agg(posle=(f"{L}_m", "first"), do=(f"{L}_m0", "first"), n=(f"{L}_n", "max"), q=(f"{L}_q", "first"), nm=(f"{L}_m", "nunique")).reset_index()
        if (m["nm"] > 1).any():
            raise ValueError("множитель меняется внутри месяца")
        for (god, ya), x in m.groupby(["god", "yach"]):
            z = x.sort_values("mes").iloc[-1]
            rows.append(dict(h=h, sloj=RUS[L.capitalize()], god=int(god), yach=int(ya), mesyacev=len(x), mnozhitel_do=float(x["do"].mean()), mnozhitel_posle=float(x["posle"].mean()), do_dekabr=float(z["do"]), posle_dekabr=float(z["posle"]), n_izvestnyh_dekabr=int(z["n"]), kvantil_dekabr=float(z["q"])))
    return rows


def ryady(R: dict, y: dict) -> dict:
    """Ряды Г16б и слоёв: full (все строки), T2019 (год 2019), Y2026 (строки 2026 года), `*_pul2026_2017_2025` (2017–2025 на пуле 2026 года) × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya in ("G16b", *[v for _, v in SLOI.values()]):
        col = f"f_{imya}"
        for h in GOR:
            P, Pt, Y = R["full"][h]["P"], R["T2019"][h]["P"], y[h]["P"]
            out[f"{imya}_full_h{h}"] = T8._ryad(P, col)
            out[f"{imya}_T2019_h{h}"] = T8._ryad(Pt[Pt["date"].dt.year == 2019], col)
            out[f"{imya}_Y2026_h{h}"] = T8._ryad(Y[Y["date"].dt.year == 2026], col)
            out[f"{imya}_pul2026_2017_2025_h{h}"] = T8._ryad(Y[Y["date"].dt.year <= 2025], col)
    return out


def period_2026(R: dict, y: dict) -> tuple:
    """PERIOD_2026_B: Г7д, Г16б, слои и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; SOSTAV_2026_B — ряды пула."""
    ryady_ = (("G7d", "f_G7d"), ("G16b", "f_G16b"), *[(v, f"f_{v}") for _, v in SLOI.values()], ("harj", "f_harj"), ("lgbm", "f_lgbm"), ("xgb", "f_xgb"))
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
    """Вид открытия: «основное» — слои К19 и Г16б; «контроль»."""
    return "контроль" if pravilo.endswith("_k") else "основное"


def pometka(pravilo: str) -> str:
    if pravilo in POMETKI_K:
        return POMETKI_K[pravilo]
    return POMETKA + ("; слой выбран после просмотра причины провала Пс и Ос (отбор по full)" if pravilo in ("G16b_Pu", "G16b_Osu") else "")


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
        rows.append(dict(nomer=len(rows) + 1, krug=16, pravilo=r.pravilo, vid=vid(r.pravilo), period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def popytki_otkrytiya(tab: dict, reg_dir, baza_est: bool) -> tuple:
    """Попытки и открытия листа: варианты REZ_B (кроме Г7д — число уже в круге 13 — и алиаса Г16б, пока слой не принят), Г16б на пуле 2026 года (если слой принят); срезы вне full и T2019 в счёте не участвуют."""
    r = tab["REZ_B"][~tab["REZ_B"]["pravilo"].isin({"G7d"} | (set() if baza_est else {"G16b"}))]
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=[pometka(p) for p in r["pravilo"]]))
    q = tab["PERIOD_2026_B"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"] == "G16b")] if baza_est else q.iloc[0:0]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 16)
    p.insert(2, "kartochka", "K19B")
    return p, otkrytiya(p, reg_dir)


def tablicy_vse(R: dict, y: dict, komp: dict, reg_dir, dec: dict) -> tuple:
    """Таблицы круга 16б по панелям с алиасом `G16b` и решениям `reshenie`."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    tab = {"REZ_B": rez_vse(Pf, Pt, komp), "SLOI_B": pd.DataFrame([x for h in GOR for x in sloi_b(h, Pf[h], Pt[h], komp[h], dec["pr"], dec["izm"])]), "KONTROL_B": pd.DataFrame([x for h in GOR for x in kontrol_tabl(h, Pf[h], Pt[h])]),
           "PO_GODAM_B": pd.concat([po_godam(h, Pf[h]) for h in GOR], ignore_index=True), "YACHEJKI_B": pd.DataFrame([x for h in GOR for x in yachejki(h, Pf[h])]), "ZNACH_B": pd.DataFrame(Z.s_holm(znach(Pf, Pt)))}
    tab["PERIOD_2026_B"], tab["SOSTAV_2026_B"] = period_2026(R, y)
    tab["POPYTKI_k16b"], tab["OTKRYTIYA_k16b"] = popytki_otkrytiya(tab, reg_dir, bool(dec["sost"]))
    return tab, ryady(R, y)


def shest_chisel(out_t) -> str:
    """Шесть чисел Г16б, слоёв и Г7д (цель / факт / отклонение / к Г7д / к лучшей / статус), без 2022 и планки 0–3 — из записанных `REZ_B.csv` и `ZNACH_B.csv`."""
    r, z, s = pd.read_csv(out_t / "REZ_B.csv"), pd.read_csv(out_t / "ZNACH_B.csv"), []
    for imya in ("G16b", *[v for _, v in SLOI.values()], "G7d"):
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
