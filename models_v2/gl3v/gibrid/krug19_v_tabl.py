"""Таблицы круга 19, часть В (К22, Z40): REZ_V (шесть чисел Г18д, слоёв Псо, Осо, Обо, Г19в, контролей), SLOI_V (приращения слоёв к Г18д, принятие), KONTROL_V, YACHEJKI_V (множители ячеек по годам: относительный против исходного слоя на той же основе),
PO_GODAM_V, ZNACH_V, PERIOD_2026_V, SOSTAV_2026_V, POPYTKI_k19v, OTKRYTIYA_k19v и ряды.

Имена рядов в панелях: `G7d`; `G18d` — основа; `G19v_pso`, `G19v_oso`, `G19v_obo` — слои отдельно поверх Г18д; `*_k` — контроли (состояние сдвинуто на 250); `G19v` — Г18д с принятыми слоями (принят никто — Г18д).
Правило принятия (К22, У-15, не смягчено): слой ниже Г18д на full на всех непустых горизонтах, не выше на т2019 (допуск 1e-12), контроль выигрыша не даёт (М17 контроля не ниже Г18д на full).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug10_tabl as T10, krug14_tabl as T14, krug16_a_tabl as T16, krug18_a_tabl as T18, krug8_tabl as T8, metr, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie
from .krug7_tabl import SREZY_2026, _srez, _status

OUT_T = puti.REPO / "docs/plany/gibrid/krug_19"
REG_DIR = puti.REPO / "docs/plany/gibrid"
POMETKA, EPS, _m = T8.POMETKA, T10.EPS, T10._m
PORYADOK = ("Pso", "Oso", "Obo")
IMENA = {"Pso": "Псо", "Oso": "Осо", "Obo": "Обо"}
ISHODNYE = {"Pso": ("Пс", "круг 12, основа Г7п", "G12_Ps", "G7p"), "Oso": ("Ос", "круг 14, основа Г7д", "G14_Os", "G7d"), "Obo": ("Об", "круг 17, основа Г16д", "G17v_sloj", "G16d")}
KOMP = ("harj", "lgbm", "xgb")
STATUS = "слой К22 В: относительный множитель состояния (окно 504 известные даты, стягивание n/(n + 30)); отбор по full и тесту 2019 на уровне семейств"


def nm(L: str, k: bool = False) -> str:
    return f"G19v_{L.lower()}" + ("_k" if k else "")


VARIANTY0 = ("G7d", "G18d", *[nm(L) for L in PORYADOK], *[nm(L, True) for L in PORYADOK])
VARIANTY = VARIANTY0[:5] + ("G19v",) + VARIANTY0[5:]
CEPI = ("G18d", *[nm(L) for L in PORYADOK], "G19v")


def rez_vse(Pf: dict, Pt: dict, komp: dict, varianty=VARIANTY) -> pd.DataFrame:
    return pd.DataFrame([x for h in GOR for x in T14.rez(h, Pf[h], Pt[h], komp[h], varianty)])


def izmenil(Pf: dict) -> dict:
    """Слой не пуст на full горизонта: ряд отличается от Г18д больше чем на 1e-12 (относительно); ключ (слой, h)."""
    return {(L, h): bool(np.abs(Pf[h][f"f_{nm(L)}"].to_numpy() / Pf[h]["f_G18d"].to_numpy() - 1).max() > EPS) for L in PORYADOK for h in GOR}


def prinyatie(rez_df: pd.DataFrame, izm: dict, L: str) -> dict:
    """Правило К22 слоя `L` (У-15, не смягчено); причина словами."""
    hs = [h for h in GOR if izm[(L, h)]]
    a, k = nm(L), nm(L, True)
    full_ne = [h for h in hs if not _m(rez_df, a, h, "full") < _m(rez_df, "G18d", h, "full")]
    t19 = [(h, _m(rez_df, a, h, "T2019") - _m(rez_df, "G18d", h, "T2019")) for h in hs if _m(rez_df, a, h, "T2019") > _m(rez_df, "G18d", h, "T2019") + EPS]
    kon = [h for h in hs if not T14.ischez(_m(rez_df, "G18d", h, "full"), _m(rez_df, k, h, "full"))]
    pr = ["слой пуст на всех горизонтах"] if not hs else []
    pr += ["на full не ниже Г18д: h" + ", h".join(map(str, full_ne))] if full_ne else []
    pr += ["на т2019 выше Г18д: " + ", ".join(f"h{h} ({d:+.5f})" for h, d in t19)] if t19 else []
    pr += ["контроль дал выигрыш: h" + ", h".join(map(str, kon))] if kon else []
    return dict(prinyat=not pr, ne_pust_na=hs, prichina="; ".join(pr) if pr else "ниже Г18д на full на горизонтах слоя, т2019 не выше, контроль без выигрыша")


def reshenie(Pf: dict, Pt: dict, komp: dict) -> dict:
    """Решение о принятии по REZ без Г19в: {sost — принятые слои в порядке цепочки, pr — по слоям, izm, g19v — словами}."""
    izm = izmenil(Pf)
    rz = rez_vse(Pf, Pt, komp, VARIANTY0)
    pr = {L: prinyatie(rz, izm, L) for L in PORYADOK}
    sost = tuple(L for L in PORYADOK if pr[L]["prinyat"])
    return dict(sost=sost, pr=pr, izm=izm, g19v="Г18д + " + ", ".join(IMENA[L] for L in sost) if sost else "Г19в = Г18д (ни один слой не принят)")


def sloi_v(h, Pf, Pt, komp, dec) -> list:
    """SLOI_V: слои, контроли и Г19в против Г18д (приращение М17 на full, без 2022, т2019; к цели и лучшей компоненте); принят ли, причина, пуст ли на горизонте."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b_, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G18d", per)
        for L in PORYADOK:
            for ryad, sl, prin in ((nm(L), IMENA[L], "принят" if dec["pr"][L]["prinyat"] else "не принят"), (nm(L, True), IMENA[L] + " контроль", "—")):
                m = m17_per(P, f"f_{ryad}", per)
                rows.append(dict(h=h, period=per, sloj=sl, ryad=ryad, osnova="G18d", m17=m, m17_osnovy=g, prirashchenie=m - g, ot_osnovy_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1), m17_luchshej=b_["m17"],
                                 ot_luchshej_pct=100 * (m / b_["m17"] - 1), prinyat=prin, prichina=dec["pr"][L]["prichina"] if prin != "—" else "—", pust_na_gorizonte="нет" if dec["izm"][(L, h)] else "да", status=STATUS))
        m = m17_per(P, "f_G19v", per)
        rows.append(dict(h=h, period=per, sloj="Г19в", ryad="G19v", osnova="G18d", m17=m, m17_osnovy=g, prirashchenie=m - g, ot_osnovy_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1), m17_luchshej=b_["m17"],
                         ot_luchshej_pct=100 * (m / b_["m17"] - 1), prinyat="—", prichina=dec["g19v"], pust_na_gorizonte="—", status=STATUS))
    return rows


def kontrol_tabl(h, Pf, Pt) -> list:
    """KONTROL_V: М17 Г18д, слоя и контроля по срезам, выигрыши, «выигрыша нет» (М17 контроля не ниже Г18д)."""
    rows = []
    for L in PORYADOK:
        for per in PERIODY:
            P = _srez(Pf, Pt, per)
            g, a, c = (m17_per(P, f"f_{x}", per) for x in ("G18d", nm(L), nm(L, True)))
            rows.append(dict(h=h, period=per, sloj=IMENA[L], osnova="G18d", m17_osnovy=g, m17_sloj=a, m17_kontrol=c, vyigrysh=g - a, vyigrysh_kontrol=g - c, vyigrysh_net="да" if T14.ischez(g, c) else "нет"))
    return rows


def znach(Pf: dict, Pt: dict) -> list:
    """Г18д, слои и Г19в против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in CEPI:
        for h in GOR:
            c = f"f_{imya}"
            rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf[h], c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf[h], c, h, bez_2022=True)),
                     dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt[h], c, h, god=(2019, 2019)))]
    return rows


def ish_po_godam(L: str, h: int) -> dict:
    """Приращения исходного слоя по годам из таблиц кругов 12, 14, 17: Пс, Ос — годовые суммы `razn_k_*` таблицы `VKLAD_GOD_MES` (вклад в М17 full), приведённые к шкале М17 по приращению на full из `REZ.csv`; Об — столбец `Ob` `krug_17/PO_GODAM_V.csv` (М17 года, основа Г16д)."""
    reg = puti.REPO / "docs/plany/gibrid"
    if L == "Obo":
        o = pd.read_csv(reg / "krug_17/PO_GODAM_V.csv").query("h == @h").set_index("god")["Ob"]
        return dict(vklad={}, god=o.to_dict())
    kr, ryad, osn = ("krug_12", "G12_Ps", "G7p") if L == "Pso" else ("krug_14", "G14_Os", "G7d")
    v = pd.read_csv(reg / kr / "VKLAD_GOD_MES.csv").query("h == @h and ryad == @ryad").groupby("god")["razn_k_" + osn].sum()
    rz = pd.read_csv(reg / kr / "REZ.csv").query("h == @h and period == 'full'").set_index("pravilo")["m17"]
    mash = (rz[ryad] - rz[osn]) / v.sum()  # шкала вклада → М17 (проверяется: сумма по годам = приращение full)
    return dict(vklad=(v * mash).to_dict(), god={})


def po_godam(Pf: dict) -> pd.DataFrame:
    """PO_GODAM_V: М17 Г18д, слоёв и Г19в по годам даты прогноза (2017–2025), три горизонта; приращение каждого слоя к Г18д (М17 года), вклад слоя в М17 full по году (сумма по годам = приращение full) и рядом приращение исходного слоя (`ish_*`, другая основа)."""
    rows = []
    for h in GOR:
        isl = {L: ish_po_godam(L, h) for L in PORYADOK}
        vk = {L: T18.vklad_strok(Pf[h], "G18d", nm(L), (2017, 2025)) for L in PORYADOK}
        for god in range(2017, 2026):
            m = {r: metr.m17(Pf[h], f"f_{r}", (god, god)) for r in CEPI}
            row = dict(h=h, god=god, n_strok=int((Pf[h]["date"].dt.year == god).sum()), **{f"m17_{r}": m[r] for r in CEPI})
            for L in PORYADOK:
                mk, v = vk[L]
                row |= {f"prir_{L.lower()}": m[nm(L)] - m["G18d"], f"vklad_full_{L.lower()}": float(v[(Pf[h]["date"].dt.year == god).to_numpy()[mk.to_numpy()]].sum()),
                        f"ish_{L.lower()}_vklad_full": isl[L]["vklad"].get(god, np.nan), f"ish_{L.lower()}_prir_goda": isl[L]["god"].get(god, np.nan)}
            rows.append(row | dict(prir_g19v=m["G19v"] - m["G18d"]))
    return pd.DataFrame(rows)


def yachejki(Pf: dict, y: dict) -> pd.DataFrame:
    """YACHEJKI_V: по горизонту, слою, году (0 — 2017–2025; 2026 — строки 05.01–03.02.2026 пула 2026 года) и ячейке (0 — все ячейки слоя) — число строк ячейки (после исключения гэпа и выходных сессий), множитель относительный (среднее, мин., макс., доля ниже 1)
    рядом с множителем исходного слоя, пересчитанным на той же основе Г18д (`*_m_ish`; М17 исходных слоёв поверх Г18д не считался), число строк ячейки в окне, среднее ячейки и среднее по горизонту (числитель и знаменатель)."""
    rows = []
    for h in GOR:
        P26 = y[h]["P"]
        for L in PORYADOK:
            l = L.lower()
            for god, P in [(0, Pf[h]), *[(g, Pf[h][Pf[h]["date"].dt.year == g]) for g in range(2017, 2026)], (2026, P26[P26["date"].dt.year == 2026])]:
                for c in (0, 1, 2, 3):
                    Q = P[(P[f"{l}_yach"] > 0) if c == 0 else (P[f"{l}_yach"] == c)]
                    if c > 1 and L == "Obo":
                        continue
                    a, b = Q[f"{l}_m"], Q[f"{l}_m_ish"]
                    f = lambda s, fn: float(fn(s)) if len(s) else np.nan
                    rows.append(dict(h=h, sloj=IMENA[L], god=god, yach=c, n_strok=len(P), n_yachejki=len(Q), dolya_yachejki=len(Q) / len(P) if len(P) else np.nan,
                                     m_otn_sred=f(a, np.mean), m_otn_min=f(a, np.min), m_otn_max=f(a, np.max), dolya_otn_nizhe_1=f(a, lambda s: (s < 1).mean()),
                                     m_ish_sred=f(b, np.mean), m_ish_min=f(b, np.min), m_ish_max=f(b, np.max), dolya_ish_nizhe_1=f(b, lambda s: (s < 1).mean()),
                                     n_okno_sred=f(Q[f"{l}_n"], np.mean), chisl_sred=f(Q[f"{l}_chisl"], np.nanmean) if len(Q) and Q[f"{l}_chisl"].notna().any() else np.nan,
                                     znam_sred=f(Q[f"{l}_znam"], np.nanmean) if len(Q) and Q[f"{l}_znam"].notna().any() else np.nan))
    return pd.DataFrame(rows)


def period_2026(R: dict, y: dict) -> tuple:
    """PERIOD_2026_V: Г18д, слои, Г19в и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019; SOSTAV_2026_V — ряды пула."""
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
    """Ряды Г18д, слоёв и Г19в: full, T2019 (год 2019), Y2026 (строки 2026 года), `*_pul2026_2017_2025` (2017–2025 на пуле 2026 года) × три горизонта: ticker, date, tp, f, rv, loss."""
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


def popytki_otkrytiya(tab: dict) -> tuple:
    """Попытки и открытия листа (карточка K22V): слои и контроли на full и т2019 (REZ_V; Г18д — число круга 18, Г19в — то же число, что слой или Г18д), слои на пуле 2026 года справочно."""
    r = tab["REZ_V"]
    r = r[r["pravilo"].isin([nm(L, k) for L in PORYADOK for k in (False, True)]) & r["period"].isin(["full", "T2019"])]
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(),
                          pometka=[POMETKA + "; контроль: состояние сдвинуто на 250 дат" if p.endswith("_k") else STATUS for p in r["pravilo"]]))
    q = tab["PERIOD_2026_V"]
    q = q[(q["pul"] == "urezannyj") & (q["ryad"].isin([nm(L) for L in PORYADOK]))]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(), pometka="справочно; пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 19)
    p.insert(2, "kartochka", "K22V")
    return p, T16.otkrytiya(p, REG_DIR).assign(krug=19)


def tablicy_vse(R: dict, y: dict, komp: dict, reg_dir, dec: dict) -> tuple:
    """Таблицы круга 19в по панелям R (full, T2019) и y (Y2026) с решением `dec` (`reshenie`): столбец `f_G19v` уже во всех панелях."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    tab = {"REZ_V": rez_vse(Pf, Pt, komp), "SLOI_V": pd.DataFrame([x for h in GOR for x in sloi_v(h, Pf[h], Pt[h], komp[h], dec)]), "KONTROL_V": pd.DataFrame([x for h in GOR for x in kontrol_tabl(h, Pf[h], Pt[h])]),
           "YACHEJKI_V": yachejki(Pf, y), "PO_GODAM_V": po_godam(Pf), "ZNACH_V": pd.DataFrame(Z.s_holm(znach(Pf, Pt)))}
    tab["PERIOD_2026_V"], tab["SOSTAV_2026_V"] = period_2026(R, y)
    tab["POPYTKI_k19v"], tab["OTKRYTIYA_k19v"] = popytki_otkrytiya(tab)
    return tab, ryady(R, y), dec


def shest_chisel(out_t) -> str:
    """Шесть чисел Г18д, слоёв и Г19в (цель / факт / отклонение / к Г18д / к лучшей / статус) и без 2022 — из записанного `REZ_V.csv`."""
    r, s = pd.read_csv(out_t / "REZ_V.csv"), []
    for imya in CEPI:
        g = r[r["pravilo"] == imya]
        s.append(f"{imya}: Число        Цель   Факт     Откл.   К Г18д   К лучш.  Статус")
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                o = r[(r["pravilo"] == "G18d") & (r["h"] == h) & (r["period"] == per)].iloc[0]["m17"]
                cel = f"{x['cel']:.3f}" if x["cel"] == x["cel"] else "  —  "
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {x['ot_celi_pct'] if x['cel'] == x['cel'] else float('nan'):+6.1f} % {100 * (x['m17'] / o - 1):+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
    return "\n".join(s)
