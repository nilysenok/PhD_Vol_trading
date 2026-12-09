"""Таблицы круга 17, часть В (К20, Z32): REZ_V (шесть чисел Г7д, Г16д, слоя Об, Г17в, контроля), SLOI_V (приращения слоя к Г16д, принятие), KONTROL_V, YACHEJKI_V (доля строк ячейки и множитель по годам),
PO_GODAM_V, ZNACH_V, PERIOD_2026_V, SOSTAV_2026_V, POPYTKI_k17v, OTKRYTIYA_k17v и ряды.

Имена рядов в панелях: `G7d`; `G16d` — основа (Г7д с Дс); `G17v_sloj` — Г16д со слоем Об; `G17v_k` — контроль (признак сдвинут на 250 дат); `G17v` — слой, если принят, иначе Г16д.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug10_tabl as T10, krug14_tabl as T14, krug16_a_tabl as T16, krug8_tabl as T8, metr, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_17"
POMETKA, EPS, _m = T8.POMETKA, T10.EPS, T10._m
VARIANTY0 = ("G7d", "G16d", "G17v_sloj", "G17v_k")
VARIANTY = ("G7d", "G16d", "G17v_sloj", "G17v", "G17v_k")
CEPI = ("G16d", "G17v_sloj", "G17v")
IMENA = {"G7d": "Г7д", "G16d": "Г16д", "G17v_sloj": "Об поверх Г16д", "G17v": "Г17в", "G17v_k": "контроль Об"}
STATUS = "слой Об (К20 В): состояние «всплеск объёма торгов»; отбор по full и тесту 2019 на уровне семейств"
KOMP = ("harj", "lgbm", "xgb")


def rez_vse(Pf: dict, Pt: dict, komp: dict, varianty=VARIANTY) -> pd.DataFrame:
    return pd.DataFrame([x for h in GOR for x in T14.rez(h, Pf[h], Pt[h], komp[h], varianty)])


def izmenil(Pf: dict) -> dict:
    """Слой не пуст на full горизонта: ряд отличается от Г16д больше чем на 1e-12 (относительно)."""
    return {h: bool(np.abs(Pf[h]["f_G17v_sloj"].to_numpy() / Pf[h]["f_G16d"].to_numpy() - 1).max() > EPS) for h in GOR}


def prinyatie(rez_df: pd.DataFrame, izm: dict) -> dict:
    """Правило К20 (У-15, не смягчено): слой ниже Г16д на full на всех непустых горизонтах, не выше на т2019 (допуск 1e-12), контроль выигрыша не даёт (М17 контроля не ниже Г16д на full); причина словами."""
    hs = [h for h in GOR if izm[h]]
    full_ne = [h for h in hs if not _m(rez_df, "G17v_sloj", h, "full") < _m(rez_df, "G16d", h, "full")]
    t19 = [(h, _m(rez_df, "G17v_sloj", h, "T2019") - _m(rez_df, "G16d", h, "T2019")) for h in hs if _m(rez_df, "G17v_sloj", h, "T2019") > _m(rez_df, "G16d", h, "T2019") + EPS]
    kon = [h for h in hs if not T14.ischez(_m(rez_df, "G16d", h, "full"), _m(rez_df, "G17v_k", h, "full"))]
    pr = ["слой пуст на всех горизонтах"] if not hs else []
    pr += ["на full не ниже Г16д: h" + ", h".join(map(str, full_ne))] if full_ne else []
    pr += ["на т2019 выше Г16д: " + ", ".join(f"h{h} ({d:+.5f})" for h, d in t19)] if t19 else []
    pr += ["контроль дал выигрыш: h" + ", h".join(map(str, kon))] if kon else []
    return dict(prinyat=not pr, ne_pust_na=hs, prichina="; ".join(pr) if pr else "ниже Г16д на full на горизонтах слоя, т2019 не выше, контроль без выигрыша")


def sloi_v(h, Pf, Pt, komp, pr, izm) -> list:
    """SLOI_V: слой Об, контроль и Г17в против Г16д (приращение М17 на full, без 2022, т2019; к цели и лучшей компоненте); принят ли, причина, пуст ли на горизонте."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b_, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G16d", per)
        for sl, ryad, prin in (("Об", "G17v_sloj", "принят" if pr["prinyat"] else "не принят"), ("Об контроль", "G17v_k", "—"), ("Г17в", "G17v", "—")):
            m = m17_per(P, f"f_{ryad}", per)
            rows.append(dict(h=h, period=per, sloj=sl, ryad=ryad, osnova="G16d", m17=m, m17_osnovy=g, prirashchenie=m - g, ot_osnovy_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1),
                             m17_luchshej=b_["m17"], ot_luchshej_pct=100 * (m / b_["m17"] - 1), prinyat=prin, prichina=pr["prichina"] if prin != "—" else "—", pust_na_gorizonte="нет" if izm[h] else "да", status=STATUS))
    return rows


def kontrol_tabl(h, Pf, Pt) -> list:
    """KONTROL_V: М17 Г16д, слоя и контроля по срезам, выигрыши, «выигрыша нет» (М17 контроля не ниже Г16д)."""
    rows = []
    for per in PERIODY:
        P = _srez(Pf, Pt, per)
        g, a, c = (m17_per(P, f"f_{x}", per) for x in ("G16d", "G17v_sloj", "G17v_k"))
        rows.append(dict(h=h, period=per, sloj="Об", osnova="G16d", m17_osnovy=g, m17_sloj=a, m17_kontrol=c, vyigrysh=g - a, vyigrysh_kontrol=g - c, vyigrysh_net="да" if T14.ischez(g, c) else "нет"))
    return rows


def znach(Pf: dict, Pt: dict) -> list:
    """Г16д, слой и Г17в против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in CEPI:
        for h in GOR:
            c = f"f_{imya}"
            rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf[h], c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf[h], c, h, bez_2022=True)),
                     dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt[h], c, h, god=(2019, 2019)))]
    return rows


def po_godam(Pf: dict) -> pd.DataFrame:
    """PO_GODAM_V: М17 Г16д, слоя и Г17в по годам даты прогноза (2017–2025), три горизонта; разности слой − Г16д и Г17в − Г16д."""
    rows = []
    for h in GOR:
        for god in range(2017, 2026):
            m = {r: metr.m17(Pf[h], f"f_{r}", (god, god)) for r in CEPI}
            rows.append(dict(h=h, god=god, n_strok=int((Pf[h]["date"].dt.year == god).sum()), **{f"m17_{r}": m[r] for r in CEPI}, Ob=m["G17v_sloj"] - m["G16d"], G17v=m["G17v"] - m["G16d"]))
    return pd.DataFrame(rows)


def yachejki(Pf: dict, y: dict) -> pd.DataFrame:
    """YACHEJKI_V: по горизонту и году (0 — 2017–2025; 2026 — строки 05.01–03.02.2026 пула 2026 года) — число строк, доля строк с признаком «всплеск» (до исключений), доля строк ячейки слоя (после исключения гэпа и выходных сессий), множитель ячейки (среднее, минимум, максимум по строкам ячейки), среднее число известных строк."""
    rows = []
    for h in GOR:
        P26 = y[h]["P"]
        for god, P in [(0, Pf[h]), *[(g, Pf[h][Pf[h]["date"].dt.year == g]) for g in range(2017, 2026)], (2026, P26[P26["date"].dt.year == 2026])]:
            Q = P[P["ob_yach"] > 0]
            rows.append(dict(h=h, god=god, n_strok=len(P), n_vsplesk=int((P["ob_vsplesk"] == 1).sum()), dolya_vsplesk=float((P["ob_vsplesk"] == 1).mean()) if len(P) else np.nan, n_yachejki=len(Q), dolya_yachejki=len(Q) / len(P) if len(P) else np.nan,
                             mnozhitel_sred=float(Q["ob_m"].mean()) if len(Q) else np.nan, mnozhitel_min=float(Q["ob_m"].min()) if len(Q) else np.nan, mnozhitel_max=float(Q["ob_m"].max()) if len(Q) else np.nan, n_izv_sred=float(Q["ob_n"].mean()) if len(Q) else np.nan))
    return pd.DataFrame(rows)


def period_2026(R: dict, y: dict) -> tuple:
    """PERIOD_2026_V: Г16д, слой, Г17в и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; SOSTAV_2026_V — ряды пула."""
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
    d["ot_polnogo_pct"] = [100 * (r.m17 / pol[(r.h, r.ryad)] - 1) if (r.pul == "urezannyj" and r.srez == "2017_2025") else np.nan for r in d.itertuples()]
    return d, pd.DataFrame([dict(h=h, n_ryadov=len(y[h]["cols"]), ryady=" ".join(c[2:] for c in y[h]["cols"])) for h in GOR])


def ryady(R: dict, y: dict) -> dict:
    """Ряды Г16д, слоя и Г17в: full, T2019 (год 2019), Y2026 (строки 2026 года), `*_pul2026_2017_2025` (2017–2025 на пуле 2026 года) × три горизонта: ticker, date, tp, f, rv, loss."""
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


def popytki_otkrytiya(tab: dict, reg_dir) -> tuple:
    """Попытки и открытия листа (карточка K20V): слой и контроль на full и т2019 (REZ_V; Г7д и Г16д — числа прежних листов, Г17в — то же число, что слой или Г16д), слой на пуле 2026 года справочно."""
    r = tab["REZ_V"]
    r = r[r["pravilo"].isin(["G17v_sloj", "G17v_k"]) & r["period"].isin(["full", "T2019"])]
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=[POMETKA + "; контроль Об: признак сдвинут на 250 дат" if p.endswith("_k") else STATUS for p in r["pravilo"]]))
    q = tab["PERIOD_2026_V"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"] == "G17v_sloj")]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 17)
    p.insert(2, "kartochka", "K20V")
    return p, T16.otkrytiya(p, reg_dir).assign(krug=17)


def tablicy_vse(R: dict, y: dict, komp: dict, reg_dir) -> tuple:
    """Таблицы круга 17в по панелям R (full, T2019) и y (Y2026): решение о принятии по REZ без Г17в, затем столбец `f_G17v` во всех панелях и полные таблицы."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    izm = izmenil(Pf)
    pr = prinyatie(rez_vse(Pf, Pt, komp, VARIANTY0), izm)
    for P in [*Pf.values(), *Pt.values(), *(y[h]["P"] for h in GOR)]:
        P["f_G17v"] = P["f_G17v_sloj"] if pr["prinyat"] else P["f_G16d"]
    tab = {"REZ_V": rez_vse(Pf, Pt, komp), "SLOI_V": pd.DataFrame([x for h in GOR for x in sloi_v(h, Pf[h], Pt[h], komp[h], pr, izm)]), "KONTROL_V": pd.DataFrame([x for h in GOR for x in kontrol_tabl(h, Pf[h], Pt[h])]),
           "YACHEJKI_V": yachejki(Pf, y), "PO_GODAM_V": po_godam(Pf), "ZNACH_V": pd.DataFrame(Z.s_holm(znach(Pf, Pt)))}
    tab["PERIOD_2026_V"], tab["SOSTAV_2026_V"] = period_2026(R, y)
    tab["POPYTKI_k17v"], tab["OTKRYTIYA_k17v"] = popytki_otkrytiya(tab, reg_dir)
    return tab, ryady(R, y), pr


def shest_chisel(out_t) -> str:
    """Шесть чисел Г16д, слоя Об и Г17в (цель / факт / отклонение / к Г16д / к лучшей / статус) и без 2022 — из записанного `REZ_V.csv`."""
    r, s = pd.read_csv(out_t / "REZ_V.csv"), []
    for imya in ("G16d", "G17v_sloj", "G17v"):
        g = r[r["pravilo"] == imya]
        s.append(f"{imya}: Число        Цель   Факт     Откл.   К Г16д   К лучш.  Статус")
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                o = r[(r["pravilo"] == "G16d") & (r["h"] == h) & (r["period"] == per)].iloc[0]["m17"]
                cel = f"{x['cel']:.3f}" if x["cel"] == x["cel"] else "  —  "
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {x['ot_celi_pct'] if x['cel'] == x['cel'] else float('nan'):+6.1f} % {100 * (x['m17'] / o - 1):+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
    return "\n".join(s)
