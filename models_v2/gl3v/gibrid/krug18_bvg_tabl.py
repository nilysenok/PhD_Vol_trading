"""Таблицы круга 18, части Б, В, Г (К21, Z37): REZ_BVG (шесть чисел Г17д, слоёв Нк, Зн, Эс, контролей и Г18бвг), SLOI_BVG (приращения слоёв к Г17д, принятие), KONTROL_BVG, PARAMETRY_BVG (β̂ и p по месяцам), PO_GODAM_BVG, ZNACH_BVG,
PERIOD_2026_BVG, USLOVIE_BVG и SDVIG_BVG (условие части В, проверка сдвига), POPYTKI_k18bvg, OTKRYTIYA_k18bvg и ряды.

Имена рядов в панелях: `G17d` — основа (Г7д с Дс); `G18_Nk`, `G18_Zn`, `G18_Es` — слои отдельно поверх Г17д; `G18_*_k` — контроли; `G18bvg` — цепочка принятых слоёв (ничего не принято — Г17д; принят один — он).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug10_tabl as T10, krug14_tabl as T14, krug16_a_tabl as T16, krug8_tabl as T8, metr, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_18"
POMETKA, EPS, _m = T8.POMETKA, T10.EPS, T10._m
SLOI = {"Nk": ("Нк", "G18_Nk", "G18_Nk_k"), "Zn": ("Зн", "G18_Zn", "G18_Zn_k"), "Es": ("Эс", "G18_Es", "G18_Es_k")}
PORYADOK = ("Es", "Nk", "Zn")  # порядок слоёв в цепочке Г18бвг
VARIANTY0 = ("G17d", "G18_Nk", "G18_Nk_k", "G18_Zn", "G18_Zn_k", "G18_Es", "G18_Es_k")
VARIANTY = VARIANTY0 + ("G18bvg",)
CEPI = ("G17d", "G18_Nk", "G18_Zn", "G18_Es", "G18bvg")
KOMP = ("harj", "lgbm", "xgb")
STATUS = "слои Нк, Зн, Эс (К21 Б, В, Г); отбор по full и тесту 2019 на уровне семейств"
PARAMETRY = (("Nk", "nk_beta", "beta"), ("Zn", "zn_beta", "beta"), ("Es", "es_p", "p"))


def rez_vse(Pf: dict, Pt: dict, komp: dict, varianty=VARIANTY) -> pd.DataFrame:
    """Строки REZ: вариант × срез; к цели, к Г17д, к лучшей базовой компоненте среза."""
    rows = []
    for h in GOR:
        best = luchshie(komp[h])
        for per in PERIODY:
            P, b, cel = _srez(Pf[h], Pt[h], per), best[per], CELI.get((per, h), np.nan)
            g = m17_per(P, "f_G17d", per)
            for imya in varianty:
                m = m17_per(P, f"f_{imya}", per)
                rows.append(dict(h=h, period=per, pravilo=imya, m17=m, cel=cel, ot_celi=m - cel, ot_celi_pct=100 * (m / cel - 1), m17_g17d=g, ot_g17d=m - g, ot_g17d_pct=100 * (m / g - 1),
                                 luchshaya=b["komponenta"], m17_luchshej=b["m17"], ot_luchshej=m - b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1)))
    return pd.DataFrame(rows)


def izmenil(Pf: dict) -> dict:
    """Слой отдельно поверх Г17д не пуст на full горизонта: ряд отличается от Г17д больше чем на 1e-12 (относительно); ключ (слой, h)."""
    return {(L, h): bool(np.abs(Pf[h][f"f_{v}"].to_numpy() / Pf[h]["f_G17d"].to_numpy() - 1).max() > EPS) for L, (_, v, _) in SLOI.items() for h in GOR}


def prinyatie(rez_df: pd.DataFrame, izm: dict) -> dict:
    """Правило К21 (У-15, не смягчено): слой ниже Г17д на full на всех непустых горизонтах, не выше на т2019 (допуск 1e-12), контроль выигрыша не даёт (М17 контроля не ниже Г17д на full); причина словами. `sostav` — принятые слои в порядке цепочки."""
    out = {}
    for L, (_, v, k) in SLOI.items():
        hs = [h for h in GOR if izm[(L, h)]]
        full_ne = [h for h in hs if not _m(rez_df, v, h, "full") < _m(rez_df, "G17d", h, "full")]
        t19 = [(h, _m(rez_df, v, h, "T2019") - _m(rez_df, "G17d", h, "T2019")) for h in hs if _m(rez_df, v, h, "T2019") > _m(rez_df, "G17d", h, "T2019") + EPS]
        kon = [h for h in hs if not T14.ischez(_m(rez_df, "G17d", h, "full"), _m(rez_df, k, h, "full"))]
        pr = ["слой пуст на всех горизонтах"] if not hs else []
        pr += ["на full не ниже Г17д: h" + ", h".join(map(str, full_ne))] if full_ne else []
        pr += ["на т2019 выше Г17д: " + ", ".join(f"h{h} ({d:+.5f})" for h, d in t19)] if t19 else []
        pr += ["контроль дал выигрыш: h" + ", h".join(map(str, kon))] if kon else []
        out[L] = dict(prinyat=not pr, ne_pust_na=hs, prichina="; ".join(pr) if pr else "ниже Г17д на full на горизонтах слоя, т2019 не выше, контроль без выигрыша")
    out["sostav"] = tuple(L for L in PORYADOK if out[L]["prinyat"])
    return out


def reshenie(R: dict, komp: dict) -> dict:
    """Решение о принятии по панелям R (full, T2019) без Г18бвг: `prinyatie` по REZ вариантов Г17д, слоёв и контролей."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    return prinyatie(rez_vse(Pf, Pt, komp, VARIANTY0), izmenil(Pf))


def dobavit_g18(R: dict, y: dict, pr: dict, R2: dict | None = None, y2: dict | None = None) -> None:
    """Столбец `f_G18bvg` во всех панелях: нет принятых — Г17д; принят один — его ряд; два и более — ряд пересчёта цепочки принятых слоёв (`R2`, `y2`)."""
    s = pr["sostav"]
    pan = [(R[k][h]["P"], None if R2 is None else R2[k][h]["P"]) for k in ("full", "T2019") for h in GOR] + [(y[h]["P"], None if y2 is None else y2[h]["P"]) for h in GOR]
    for P, P2 in pan:
        P["f_G18bvg"] = P["f_G17d"] if not s else P[f"f_{SLOI[s[0]][1]}"] if len(s) == 1 else P2["f_G18bvg"].to_numpy()


def sloi(h, Pf, Pt, komp, pr, izm) -> list:
    """SLOI: слои, их контроли и Г18бвг против Г17д (приращение М17 на full, без 2022, т2019; к цели и лучшей компоненте); принят ли, причина, пуст ли на горизонте."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b_, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G17d", per)
        lst = [(nm, v, "принят" if pr[L]["prinyat"] else "не принят", pr[L]["prichina"], L) for L, (nm, v, _) in SLOI.items()]
        lst += [(f"{nm} контроль", k, "—", "—", L) for L, (nm, _, k) in SLOI.items()] + [("Г18бвг", "G18bvg", "—", "—", None)]
        for nm, ryad, prin, prich, L in lst:
            m = m17_per(P, f"f_{ryad}", per)
            rows.append(dict(h=h, period=per, sloj=nm, ryad=ryad, osnova="G17d", m17=m, m17_osnovy=g, prirashchenie=m - g, ot_osnovy_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1),
                             m17_luchshej=b_["m17"], ot_luchshej_pct=100 * (m / b_["m17"] - 1), prinyat=prin, prichina=prich, pust_na_gorizonte=("нет" if izm[(L, h)] else "да") if L else "—", status=STATUS))
    return rows


def kontrol_tabl(h, Pf, Pt) -> list:
    """KONTROL: М17 Г17д, слоя и контроля по срезам, выигрыши, «выигрыша нет» (М17 контроля не ниже Г17д)."""
    rows = []
    for L, (nm, v, k) in SLOI.items():
        for per in PERIODY:
            P = _srez(Pf, Pt, per)
            g, a, c = (m17_per(P, f"f_{x}", per) for x in ("G17d", v, k))
            rows.append(dict(h=h, period=per, sloj=nm, osnova="G17d", m17_osnovy=g, m17_sloj=a, m17_kontrol=c, vyigrysh=g - a, vyigrysh_kontrol=g - c, vyigrysh_net="да" if T14.ischez(g, c) else "нет"))
    return rows


def znach(Pf: dict, Pt: dict) -> list:
    """Г17д, слои и Г18бвг против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in CEPI:
        for h in GOR:
            c = f"f_{imya}"
            rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf[h], c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf[h], c, h, bez_2022=True)),
                     dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt[h], c, h, god=(2019, 2019)))]
    return rows


def po_godam(Pf: dict) -> pd.DataFrame:
    """PO_GODAM: М17 Г17д, слоёв и Г18бвг по годам даты прогноза (2017–2025), три горизонта; разности к Г17д."""
    rows = []
    for h in GOR:
        for god in range(2017, 2026):
            m = {r: metr.m17(Pf[h], f"f_{r}", (god, god)) for r in CEPI}
            rows.append(dict(h=h, god=god, n_strok=int((Pf[h]["date"].dt.year == god).sum()), **{f"m17_{r}": m[r] for r in CEPI}, **{f"razn_{r}": m[r] - m["G17d"] for r in CEPI[1:]}))
    return pd.DataFrame(rows)


def parametry(Pf: dict) -> pd.DataFrame:
    """PARAMETRY: β̂ (Нк, Зн) и p (Эс) на первую дату каждого месяца full 2017–2025 по горизонтам (параметр постоянен в месяце — проверено); Нк на h1 пуст."""
    rows = []
    for L, col, par in PARAMETRY:
        for h in GOR:
            if L == "Nk" and h == 1:
                continue
            P = Pf[h][Pf[h]["date"].dt.year.between(2017, 2025)].assign(mes=lambda x: x["date"].dt.strftime("%Y-%m"))
            if (P.groupby("mes")[col].nunique() > 1).any():
                raise ValueError(f"{L} h{h}: параметр меняется внутри месяца")
            first = P[P["date"] == P.groupby("mes")["date"].transform("min")].drop_duplicates("mes")
            rows += [dict(sloj=SLOI[L][0], parametr=par, h=h, mesyac=r.mes, znach=float(getattr(r, col))) for r in first.itertuples()]
    return pd.DataFrame(rows)


def period_2026(R: dict, y: dict) -> pd.DataFrame:
    """PERIOD_2026: Г17д, слои, Г18бвг и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019."""
    ryady_ = tuple((r, f"f_{r}") for r in CEPI) + tuple((k, f"f_{k}") for k in KOMP)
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


def ryady(R: dict, y: dict) -> dict:
    """Ряды Г17д, слоёв и Г18бвг: full, T2019 (год 2019), Y2026 (строки 2026 года), `*_pul2026_2017_2025` × три горизонта: ticker, date, tp, f, rv, loss."""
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


def popytki_otkrytiya(tab: dict, pr: dict, reg_dir) -> tuple:
    """Попытки и открытия листа (карточка K21BVG): слои и контроли на full и т2019 (REZ_BVG; Г17д — число листа А/круга 17; Г18бвг — только при двух и более принятых слоях, иначе то же число, что слой или Г17д), слои на пуле 2026 года справочно."""
    names = [v for _, v, _ in SLOI.values()] + [k for _, _, k in SLOI.values()] + (["G18bvg"] if len(pr["sostav"]) >= 2 else [])
    r = tab["REZ_BVG"]
    r = r[r["pravilo"].isin(names) & r["period"].isin(["full", "T2019"])]
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(),
                          pometka=[POMETKA + "; контроль: сдвиг на 250" if p.endswith("_k") else STATUS for p in r["pravilo"]]))
    q = tab["PERIOD_2026_BVG"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"].isin([v for _, v, _ in SLOI.values()]))]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 18)
    p.insert(2, "kartochka", "K21BVG")
    return p, T16.otkrytiya(p, reg_dir).assign(krug=18)


def tablicy_vse(R: dict, y: dict, komp: dict, reg_dir, pr: dict, dop: dict) -> tuple:
    """Таблицы круга 18 б, в, г по панелям R (full, T2019) и y (Y2026) с готовым решением `pr` и столбцом `f_G18bvg`; `dop` — USLOVIE_BVG и SDVIG_BVG (считаются отдельно)."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    izm = izmenil(Pf)
    tab = {"REZ_BVG": rez_vse(Pf, Pt, komp), "SLOI_BVG": pd.DataFrame([x for h in GOR for x in sloi(h, Pf[h], Pt[h], komp[h], pr, izm)]),
           "KONTROL_BVG": pd.DataFrame([x for h in GOR for x in kontrol_tabl(h, Pf[h], Pt[h])]), "PARAMETRY_BVG": parametry(Pf), "PO_GODAM_BVG": po_godam(Pf),
           "ZNACH_BVG": pd.DataFrame(Z.s_holm(znach(Pf, Pt))), "PERIOD_2026_BVG": period_2026(R, y), "USLOVIE_BVG": dop["uslovie"], "SDVIG_BVG": dop["sdvig"]}
    tab["POPYTKI_k18bvg"], tab["OTKRYTIYA_k18bvg"] = popytki_otkrytiya(tab, pr, reg_dir)
    return tab, ryady(R, y)


def shest_chisel(out_t) -> str:
    """Шесть чисел Г17д, слоёв и Г18бвг (цель / факт / отклонение / к Г17д / к лучшей / статус) и без 2022 — из записанного `REZ_BVG.csv`."""
    r, s = pd.read_csv(out_t / "REZ_BVG.csv"), []
    for imya in CEPI:
        g = r[r["pravilo"] == imya]
        s.append(f"{imya}: Число        Цель   Факт     Откл.   К Г17д   К лучш.  Статус")
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                o = r[(r["pravilo"] == "G17d") & (r["h"] == h) & (r["period"] == per)].iloc[0]["m17"]
                cel = f"{x['cel']:.3f}" if x["cel"] == x["cel"] else "  —  "
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {x['ot_celi_pct'] if x['cel'] == x['cel'] else float('nan'):+6.1f} % {100 * (x['m17'] / o - 1):+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
    return "\n".join(s)
