"""RG (Ж-305; `docs/otchety/harj_struct/DRE/RG/STAT_PLAN.md`, разд. 2–8, 11): таблицы оценки пилота RG по массивам дневных потерь — чистые функции, ничего не читают и не пишут.
Статус: разведочный пилот на изученной истории, правило выбрано после просмотра Ж-304; не подтверждение. Путь выпуска (`drg_rule`, `drg_syn*`) не импортируется. Формулы не копируются:
`w15_eval.row / years_rows / bound_rows`, `w15_bound.boot_adds`, `a_eval_stat` (Холм, DM, бутстрап), `dre_hist_t._sub` (интервалы подвыборок).
Публичное API (ls — потери по рядам, F — прогнозы, tp — t⁺, N — из ключа `S.RG.registered`):
- `main_rows(ls, tp, N)`: R1–R8 (знак Δ = Q_h − Q_b; минус — h лучше); колонки `row` без verdict / confirmed_*; `p_holm8` (Холм внутри 8 строк), `p_N` (N программы), `verdict_rg` (только R1; α 0,05 / 0,10 / 0,01).
- `bound_rows(ls, F, tp, N)`: добавки к преимуществу W9 над K2, K3, интервалы, границы, A^sw_b — для RG-e и W15-DRe, на 2198 и 2197 датах.
- `regime(ls, F, lab, rv, tp)`: «режим RV дня выпуска × знак поправки DRe»; тождества — отказ.
- `years(ls, F, tp)`: годы, 24.02.2022, без 22 и 110 лучших, интервалы R1 и R2 по срезам.
- `ties(ls, F)`: Q каждого ряда и число дат, где ряды различаются (справочно, без p)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import dre_hist_t as H
from models_v2.s18 import w15_bound as B
from models_v2.s18 import w15_eval as E

RGE, RGR, RGS, DRE, DRR, W9 = "RG-e", "RG-r", "RG-s", H.DRE, H.DRR, B.W9
SERIES = (RGE, RGR, RGS, DRE, DRR, W9, "K1", "K2", "K3")
ROWS = (("H-RG:DRe", RGE, DRE, "6а", "главная"), ("RG-e:W9", RGE, W9, "6б", "справочная"), ("RG-e:K1", RGE, "K1", "6б", "справочная"), ("RG-e:K2", RGE, "K2", "6б", "справочная"),
        ("RG-e:K3", RGE, "K3", "6б", "справочная"), ("RG-r:DRr", RGR, DRR, "6б", "контроль"), ("RG-e:RG-r", RGE, RGR, "6б", "контроль"), ("RG-e:RG-s", RGE, RGS, "6б", "контроль"))
PHRASE = "правило выбрано после просмотра этих дат (Ж-304); разведочно, не подтверждение"
FAM_A = "Холм внутри 8 строк пилота RG"
FAM_B = "N программы из ключа S.RG.registered (n = %d), min(1, N·p)"
REGIMES = ("RV_d низ", "RV_d сред", "RV_d верх", "мало истории", "нет RV_d")
SIGNS = ("повышение, верхний квинтиль |a|", "повышение, остальные", "снижение, верхний квинтиль |a|", "снижение, остальные", "неактивно (a = 0)")
ALL, TOL_REG = "все", 1e-12
DROP = ("verdict", "confirmed_05", "confirmed_10", "confirmed_01")


def verdict_r1(delta: float, p_dm: float, p_n: float, p_spa: float, alpha: float, N: int) -> str:
    """Словарь R1 (STAT_PLAN разд. 5); слов «подтверждено» нет; каждый вердикт заканчивается фразой о просмотре."""
    if not delta < 0:
        v = "переключение пользы не показало"
    elif not p_dm < alpha:
        v = "численно лучше постоянной DRe, номинально не значимо"
    elif not (p_n < alpha and p_spa < alpha):
        v = "номинально значимо, после поправки на поиск (N %d) не значимо" % N
    else:
        v = "значимо и после поправки на поиск (N %d)" % N
    return "%s; %s" % (v, PHRASE)


def main_rows(ls: dict, tp, N: int) -> pd.DataFrame:
    rows = [E.row("RG", blk, "пилот RG, " + plc, hid, h, b, ls, tp, N, spa=(blk == "6а")) for hid, h, b, blk, plc in ROWS]
    df = pd.DataFrame(rows)
    p = df["p_dm"].to_numpy(float)
    df = df.drop(columns=[c for c in df.columns if c in DROP or c.startswith("nominal_")])
    if not np.array_equal(df["p_adj"].to_numpy(float), np.minimum(1.0, N * p)):
        raise SystemExit("p по N программы ≠ min(1, N·p) — запись отказана")
    df = df.rename(columns={"p_adj": "p_N", "p_adj_method": "method_N"})
    df["p_holm8"], df["family_a"], df["family_b"] = S.holm_n(p, len(p)), FAM_A, FAM_B % N
    r1 = df.iloc[0]
    for a, s in ((0.05, ""), (0.10, "_10"), (0.01, "_01")):
        df["verdict_rg" + s] = ""
        df.loc[0, "verdict_rg" + s] = verdict_r1(r1["delta_pct"], r1["p_dm"], r1["p_N"], r1["p_spa_c"], a, N)
    return df


def _pcts(a: np.ndarray) -> tuple:
    return float(np.percentile(a, 5)), float(np.percentile(a, 95))


def _boot_cols(ls: dict, tp_n: int, keep, m: str, sw: bool, suf: str) -> dict:
    sub = {k: np.asarray(v, float)[keep] for k, v in ls.items() if k in (W9, m, DRE, RGE, "K2", "K3")}
    idx = S.idx_for(tp_n)
    ab, o = B.boot_adds(sub, m, idx), {}
    for j, b in enumerate(B.BENCH):
        o["A_%s_lo90%s" % (b, suf)], o["A_%s_hi90%s" % (b, suf)] = _pcts(ab[:, j])
    for b in B.BENCH:
        pt = 100.0 * (sub[DRE].mean() - sub[RGE].mean()) / sub[b].mean() if sw else np.nan
        lo = hi = np.nan
        if sw:
            bm = {k: sub[k][idx].mean(axis=1) for k in (DRE, RGE, b)}
            lo, hi = _pcts(100.0 * (bm[DRE] - bm[RGE]) / bm[b])
        o["Asw_%s%s" % (b, suf)], o["Asw_%s_lo90%s" % (b, suf)], o["Asw_%s_hi90%s" % (b, suf)] = float(pt), lo, hi
    return o


def bound_rows(ls: dict, F: dict, tp, N: int) -> pd.DataFrame:
    """Строки RG-e и W15-DRe (STAT_PLAN разд. 6); `*_2197` — без 24.02.2022 (диагностика). A^sw — у RG-e: 100·(Q_DRe − Q_RGe)/Q_b прямо из потерь."""
    tp, rows = pd.DatetimeIndex(tp), []
    keep = np.asarray(tp != E.DAY)
    for m in (RGE, DRE):
        o = E.bound_rows("RG", dict(ls=ls, tp=tp, N=N, main=m, F=F))
        o.update(_boot_cols(ls, len(tp), np.ones(len(tp), bool), m, m == RGE, ""))
        o.update(_boot_cols(ls, int(keep.sum()), keep, m, m == RGE, "_2197"))
        o["note_asw"] = "A^sw_b = 100·(Q_DRe − Q_RGe)/Q_b, п.п.; 90 %% перцентильный интервал тем же бутстрапом (индивидуальный)" if m == RGE else "у постоянной DRe добавки переключателя нет"
        rows.append(o)
    return pd.DataFrame(rows)


def _classes(F: dict) -> np.ndarray:
    fe, f0 = np.asarray(F[DRE], float), np.asarray(F[W9], float)
    sg, absa = np.sign(fe - f0).astype(int), 100.0 * np.abs(np.exp(np.log(fe / f0)) - 1.0)
    act = sg != 0
    top = act & (absa > np.quantile(absa[act], 0.8))              # как `dre_dx_tab.t2`: верхний квинтиль |a| среди активных дат DRe, порог по всей выборке (описание)
    out = np.full(len(fe), SIGNS[4], object)
    out[(sg > 0) & top], out[(sg > 0) & ~top] = SIGNS[0], SIGNS[1]
    out[(sg < 0) & top], out[(sg < 0) & ~top] = SIGNS[2], SIGNS[3]
    return out


def _cell(ls: dict, F: dict, m: np.ndarray, regime: str, sign: str) -> dict:
    n, lw, le, lr = len(m), ls[W9], ls[DRE], ls[RGE]
    qw, qe = float(lw.mean()), float(le.mean())
    return dict(regime=regime, sign_class=sign, n=int(m.sum()), n_active_dre=int((F[DRE] != F[W9])[m].sum()), n_rge_eq_dre=int((F[RGE] == F[DRE])[m].sum()),
                c_dre_pp_w9=100.0 * float((le - lw)[m].sum()) / (n * qw), c_rge_pp_w9=100.0 * float((lr - lw)[m].sum()) / (n * qw), c_sw_pp_dre=100.0 * float((lr - le)[m].sum()) / (n * qe),
                qc_w9=float(lw[m].sum()) / n, qc_dre=float(le[m].sum()) / n, qc_rge=float(lr[m].sum()) / n)


def regime(ls: dict, F: dict, lab, rv, tp) -> pd.DataFrame:
    """Клетки «режим × знак» (STAT_PLAN разд. 7). Тождества (1e-12): Σ клеток = Δ % к W9 (DRe, RG-e), = Δ % RG-e к DRe, = Q ряда; вне «верх» c_RGe = 0; в «верх» c_RGe = c_DRe."""
    lab, n = np.asarray(lab, object), len(tp)
    if not (len(lab) == len(rv) == n and set(lab) <= set(REGIMES)):
        raise SystemExit("режим: метки не из %s или длина ≠ %d — таблица отказана" % (REGIMES, n))
    for k in (RGE, DRE, W9):
        r = np.asarray(rv, float) / np.asarray(F[k], float)
        if not np.array_equal(ls[k], r - np.log(r) - 1.0):
            raise SystemExit("режим: потери %s ≠ QLIKE(rv, F) — таблица отказана" % k)
    cls = _classes(F)
    cells = [_cell(ls, F, (lab == g) & (cls == s), g, s) for g in REGIMES for s in SIGNS]
    sub = [_cell(ls, F, lab == g, g, ALL) for g in REGIMES]
    tot = _cell(ls, F, np.ones(n, bool), ALL, ALL)
    df = pd.DataFrame(cells + sub + [tot])
    _identities(df, ls)
    return df


def _identities(df: pd.DataFrame, ls: dict) -> None:
    c, qw, qe, qr = df[(df.regime != ALL) & (df.sign_class != ALL)], *(float(ls[k].mean()) for k in (W9, DRE, RGE))
    t = df[(df.regime == ALL) & (df.sign_class == ALL)].iloc[0]
    want = dict(c_dre_pp_w9=100.0 * (qe / qw - 1.0), c_rge_pp_w9=100.0 * (qr / qw - 1.0), c_sw_pp_dre=100.0 * (qr / qe - 1.0), qc_w9=qw, qc_dre=qe, qc_rge=qr)
    bad = ["Σ клеток %s = %.15g ≠ %.15g" % (k, c[k].sum(), v) for k, v in want.items() if abs(c[k].sum() - v) > TOL_REG or abs(t[k] - v) > TOL_REG]
    if int(c["n"].sum()) != len(ls[W9]):
        bad.append("Σ n клеток ≠ числу дат")
    for g in REGIMES:
        s = df[(df.regime == g) & (df.sign_class != ALL)]
        r = df[(df.regime == g) & (df.sign_class == ALL)].iloc[0]
        if abs(s["c_dre_pp_w9"].sum() - r["c_dre_pp_w9"]) > TOL_REG or int(s["n"].sum()) != int(r["n"]):
            bad.append("Σ клеток режима %s ≠ строке режима" % g)
        want_c = s["c_dre_pp_w9"] if g == "RV_d верх" else s["c_dre_pp_w9"] * 0.0         # в «верх» RG-e = DRe копией; вне «верх» RG-e = W9 копией
        if (s["c_rge_pp_w9"] - want_c).abs().max() > TOL_REG:
            bad.append("c_RGe режима %s ≠ %s" % (g, "c_DRe" if g == "RV_d верх" else "0"))
    if bad:
        raise SystemExit("таблица «режим × знак»: тождества нарушены: %s" % "; ".join(bad))


def _ci_rows(ls: dict, F: dict, tp) -> list:
    n, day, rows = len(tp), np.asarray(tp == E.DAY), []
    for b in (DRE, W9):
        lh, lb = ls[RGE], ls[b]
        top = np.zeros(n, bool)
        top[np.argsort(-(lb - lh), kind="stable")[:H.TOPK]] = True
        for item, key, keep, note in (("ci_all", str(n), np.ones(n, bool), "все даты D_M"), ("ci_no_day", "2022-02-24", ~day, "без 24.02.2022"),
                                       ("ci_no_top%d" % H.TOPK, str(n - H.TOPK), ~top, "без %d лучших для RG-e дат; описание после ранжирования, не тест" % H.TOPK)):
            r = H._sub(lh, lb, keep, np.ones(n, bool))
            rows.append(dict(team="RG", series=RGE, base=b, item=item, key=key, n=r["n"], delta_pct=r["delta_pct"], contrib_pct=np.nan, value=np.nan, p_dm=r["p_dm"], lo90_pct=r["lo90_pct"], hi90_pct=r["hi90_pct"],
                             active_w9=int((F[RGE] != F[W9])[keep].sum()), active_dre=int((F[RGE] != F[DRE])[keep].sum()), note=note))
    return rows


def years(ls: dict, F: dict, tp) -> pd.DataFrame:
    tp = pd.DatetimeIndex(tp)
    base = pd.DataFrame(E.years_rows("RG", dict(ls=ls, tp=tp, F=F, main=RGE, ctl=DRE)))
    return pd.concat([base, pd.DataFrame(_ci_rows(ls, F, tp))], ignore_index=True)


def ties(ls: dict, F: dict) -> pd.DataFrame:
    rows = [dict(item="qlike", series=k, base="", value=float(np.mean(ls[k]))) for k in SERIES]
    for h, b in ((RGE, W9), (RGE, DRE), (RGE, RGR), (RGE, RGS), (RGR, W9), (RGR, DRR), (RGS, W9)):
        rows.append(dict(item="n_differ", series=h, base=b, value=float(np.sum(np.asarray(F[h]) != np.asarray(F[b])))))
    return pd.DataFrame(rows)
