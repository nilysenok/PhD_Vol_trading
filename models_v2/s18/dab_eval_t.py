"""AB (Ж-308; `docs/otchety/harj_struct/DRE/AB/STAT_PLAN.md` разд. 2–8, 11): таблицы оценки пилота AB по массивам дневных потерь — чистые функции, ничего не читают и не пишут.
Статус: разведочный пилот на изученной истории; гипотеза возникла после результата UE (Ж-307), RG выбран после просмотра Ж-304; не подтверждение. Путь выпуска (`dab_rule`) — только константы (`IDS`).
Формулы не копируются: `w15_eval.row / bound_rows / years_rows`, `w15_bound.boot_adds`, `a_eval_stat` (DM, бутстрап, Холм), `dre_hist_t._sub`, `due_eval_t` (`_one`, `_same_row`, `_ue_cols`, `_add`).
Публичное API (ls — потери рядов, F — прогнозы, tp — t⁺, top — метка I = «верх» RG, S — маска строк выпуска AB, N — из ключа `S.AB.registered`):
- `main_rows(ls, tp, N)`: R1–R12 (Δ = Q_h − Q_b, минус — h лучше); `p_holm12` (семейство а), `p_N` (семейство б), `verdict_ab` (только R1; α 0,05 / 0,10 / 0,01); совпадающие ряды — NaN «ряды совпадают», в Холме p = 1.
- `bound_rows(ls, F, tp, N)`: добавка к преимуществу W9 над K2, K3 (AB-j, AB-a, AB-b, AB-c, RG-e), прирост сверх RG A^ab_b из потерь, «до +3 п.п.».
- `act(ls, F, top, S, tp)`: Q рядов, повышения / понижения, полезные / ошибочные / ничьи, G⁺, L⁻, тождество, разложение AB-j; `mult(F, top, S)`: средний множитель на I = 1 и I = 0.
- `coef(parts)`: помесячно â, b̂, ĉ, ω, старт, f_opt, KKT, предел; итоги (kind = summary); parts = dict id → DataFrame ряда.
- `years(ls, F, tp)`; `answers(main, coef)` — два прямых ответа по правилу STAT_PLAN разд. 5."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import dab_rule as DR
from models_v2.s18 import dre_hist_t as H
from models_v2.s18 import due_eval_t as UT
from models_v2.s18 import w15_bound as B
from models_v2.s18 import w15_eval as E

XJ, XA, XB, XC = DR.IDS
RGE, DRE, W9 = "RG-e", "W15-DRe", B.W9
AB = DR.IDS
SERIES = (XJ, XA, XB, XC, RGE, DRE, W9, "K1", "K2", "K3")
ROWS = (("R1", "H-AB:RG", XJ, RGE, "6а", "главная"), ("R2", "AB-j:AB-a", XJ, XA, "6б", "контроль"), ("R3", "AB-j:AB-b", XJ, XB, "6б", "контроль"), ("R4", "AB-j:AB-c", XJ, XC, "6б", "контроль"),
        ("R5", "AB-j:DRe", XJ, DRE, "6б", "справочная"), ("R6", "AB-j:W9", XJ, W9, "6б", "справочная"), ("R7", "AB-j:K1", XJ, "K1", "6б", "справочная"), ("R8", "AB-j:K2", XJ, "K2", "6б", "справочная"),
        ("R9", "AB-j:K3", XJ, "K3", "6б", "справочная"), ("R10", "AB-a:RG", XA, RGE, "6б", "контроль"), ("R11", "AB-b:RG", XB, RGE, "6б", "контроль"), ("R12", "AB-c:RG", XC, RGE, "6б", "контроль"))
PHRASE = "гипотеза возникла после результата UE (Ж-307); разведочно на изученной истории, не подтверждение"
FAM_A = "Холм внутри 12 строк пилота AB (строка с совпадающими рядами получает p = 1)"
FAM_B = "N программы из ключа S.AB.registered (n = {}), min(1, N·p)"
ALPHA, ALPHAS, GOAL_PP, TOL_ID = 0.05, UT.ALPHAS, UT.GOAL_PP, UT.TOL_ID
DROP = UT.DROP
NAN, SAME, fnum, fp = UT.NAN, UT.SAME, UT.fnum, UT.fp
LIM = dict(a=1.0, b=1.0, c=0.5)                                           # пределы CARD разд. 4 п. 4 (= `dab_core.BOUND`); «на пределе» — |x| ≥ предел − 1e-9
USED = {XJ: ("a", "b"), XA: ("a",), XB: ("b",), XC: ("c",)}
GROUPS = (("все даты", None), ("I = 1", True), ("I = 0", False))
KINDS = (("повышения", 1), ("понижения", -1), ("все изменения", 0))


def verdict_r1(delta: float, p_dm: float, p_n: float, p_spa: float, alpha: float, N: int) -> str:
    """Словарь R1 (STAT_PLAN разд. 5); слова «подтверждено» нет; каждый вердикт заканчивается фразой о просмотре."""
    if not delta < 0:
        v = "совместное согласование пользы не показало"
    elif not p_dm < alpha:
        v = "численно лучше RG-e, номинально не значимо"
    elif not (p_n < alpha and p_spa < alpha):
        v = "номинально значимо, после поправки на поиск (N {}) не значимо".format(N)
    else:
        v = "значимо и после поправки на поиск (N {})".format(N)
    return v + "; " + PHRASE


def main_rows(ls: dict, tp, N: int) -> pd.DataFrame:
    tp, rows = pd.DatetimeIndex(tp), []
    for rid, hid, h, b, blk, plc in ROWS:
        same = bool(np.array_equal(ls[h], ls[b]))
        if same:
            o = UT._same_row(blk, plc, hid, h, b, ls, tp, N)
            o.update(team="AB", table="пилот AB, " + plc)
        else:
            o = E.row("AB", blk, "пилот AB, " + plc, hid, h, b, ls, tp, N, spa=(blk == "6а"))
        o["rid"], o["coincide"] = rid, same
        rows.append(o)
    df = pd.DataFrame(rows)
    p = df["p_dm"].to_numpy(float)
    df = df.drop(columns=[c for c in df.columns if c in DROP or c.startswith("nominal_")])
    if not np.array_equal(df["p_adj"].to_numpy(float), np.minimum(1.0, N * p), equal_nan=True):
        raise SystemExit("p по N программы ≠ min(1, N·p) — запись отказана")
    df = df.rename(columns={"p_adj": "p_N", "p_adj_method": "method_N"})
    df["p_holm12"] = S.holm_n(np.where(np.isfinite(p), p, 1.0), len(p))
    df["family_a"], df["family_b"] = FAM_A, FAM_B.format(N)
    r1 = df.iloc[0]
    for a, s in ALPHAS:
        df["verdict_ab" + s] = ""
        df.loc[0, "verdict_ab" + s] = verdict_r1(r1["delta_pct"], r1["p_dm"], r1["p_N"], r1["p_spa_c"], a, N)
    return df[["rid"] + [c for c in df.columns if c != "rid"]]


def bound_rows(ls: dict, F: dict, tp, N: int) -> pd.DataFrame:
    """STAT_PLAN разд. 6; `*_2197` — без 24.02.2022 (диагностика). У RG-e A^ab не определена (опора)."""
    tp, rows = pd.DatetimeIndex(tp), []
    keep = np.asarray(tp != E.DAY)
    for m in (XJ, XA, XB, XC, RGE):
        o = E.bound_rows("AB", dict(ls=ls, tp=tp, N=N, main=m, F=F))
        for suf, k in (("", np.ones(len(tp), bool)), ("_2197", keep)):
            o.update({c.replace("Aue_", "Aab_"): v for c, v in UT._ue_cols(ls, k, m, suf).items()})
        o["to3_pp"], o["to3_pp_2197"] = GOAL_PP - o["A_min"], GOAL_PP - o["A_min_2197"]
        o["note_ab"] = ("A^ab_b = 100·(Q_RG − Q_ряда)/Q_b, п.п., прямо из потерь; 90-процентный перцентильный интервал тем же бутстрапом (индивидуальный)" if m != RGE else "RG-e — опора, добавки сверх себя нет")
        rows.append(o)
    return pd.DataFrame(rows)


def _split(F: dict, s: str, top, S_: np.ndarray, sign: int, grp) -> np.ndarray:
    d = np.sign(np.asarray(F[s], float) - np.asarray(F[RGE], float))
    m = (d != 0) if sign == 0 else (d == sign)
    return m & (np.ones(len(d), bool) if grp is None else (top == grp))


def _good_false(rows: list, ls: dict, F: dict, s: str, top, n: int, qr: float) -> None:
    dl = ls[RGE] - ls[s]                                               # dl > 0 — полезное изменение: потеря ряда меньше потери RG; знак — по разности потерь, не по знаку изменения F
    gap = qr - float(ls[s].mean())
    for gname, grp in GROUPS:
        for kname, sign in KINDS:
            m = _split(F, s, top, None, sign, grp)
            good, bad, tie = m & (dl > 0), m & (dl < 0), m & (dl == 0)
            gp, lm = float(dl[good].sum()) / n, float(-dl[bad].sum()) / n
            key = gname + ", " + kname
            for k, v in (("n_changes", m.sum()), ("n_good", good.sum()), ("n_false", bad.sum()), ("n_tie", tie.sum())):
                UT._add(rows, "good_false", s, key + ": " + k, n, v)
            for k, v in (("G+", gp), ("L-", lm), ("G+ - L-", gp - lm)):
                UT._add(rows, "good_false", s, key + ": " + k, n, v, 100.0 * v / qr, "в QLIKE и в п.п. Q_RG")
            if gname == "все даты" and sign == 0 and abs(gp - lm - gap) > TOL_ID:
                raise SystemExit("%s: G⁺ − L⁻ ≠ Q_RG − Q_ряда (%.3g) — таблица отказана" % (s, gp - lm - gap))
    UT._add(rows, "good_false", s, "Q_RG - Q_s", n, gap, 100.0 * gap / qr, "в QLIKE и в п.п. Q_RG")


def act(ls: dict, F: dict, top, S_, tp) -> pd.DataFrame:
    tp, top, S_, rows = pd.DatetimeIndex(tp), np.asarray(top, bool), np.asarray(S_, bool), []
    n, qr = len(tp), float(ls[RGE].mean())
    for k in SERIES:
        UT._add(rows, "qlike", k, "", n, ls[k].mean())
    for h, b in ((XJ, RGE), (XA, RGE), (XB, RGE), (XC, RGE), (XJ, XA), (XJ, XB)):
        UT._add(rows, "n_differ", h, b, n, np.sum(np.asarray(F[h]) != np.asarray(F[b])))
    UT._add(rows, "rows_S", "S", "n", n, S_.sum(), note="строки выпуска AB (активные месяцы вне маски); I = 1 в S: %d" % int((S_ & top).sum()))
    for s in AB:
        out = (np.asarray(F[s]) != np.asarray(F[RGE])) & ~S_
        if out.any():
            raise SystemExit("%s: ряд ≠ RG-e на %d датах вне S — таблица отказана" % (s, int(out.sum())))
        _good_false(rows, ls, F, s, top, n, qr)
    g = {i: qr - float(ls[i].mean()) for i in (XJ, XA, XB)}
    inter = float(ls[XA].mean() + ls[XB].mean() - qr - ls[XJ].mean())
    if abs(inter - (g[XJ] - g[XA] - g[XB])) > TOL_ID:
        raise SystemExit("разложение AB-j: взаимодействие не сходится с потерями — таблица отказана")
    for k, v in (("Q_RG - Q_ABj", g[XJ]), ("Q_RG - Q_ABa", g[XA]), ("Q_RG - Q_ABb", g[XB]), ("interaction", inter)):
        UT._add(rows, "decomp", XJ, k, n, v, note="взаимодействие = Q_ABa + Q_ABb − Q_RG − Q_ABj; описание, проценты не складываются")
    return pd.DataFrame(rows)


def mult(F: dict, top, S_) -> pd.DataFrame:
    """Средний множитель на строках S с I = 1 и I = 0 (STAT_PLAN разд. 7): F_h/F_RG, ln(F_h/F_RG), F_h/F_W9."""
    top, S_, rows = np.asarray(top, bool), np.asarray(S_, bool), []
    note = "нормировки N_W, N_D держат средний множитель слоя по T = 1, но на подмножестве I = 1 средний множитель ≠ 1 — это уровень RG"
    for s in (XJ, XA, XB, XC, RGE):
        for gname, grp in GROUPS[1:]:
            m = S_ & (top == grp)
            f, r, w = (np.asarray(F[k], float)[m] for k in (s, RGE, W9))
            for k, v in (("F/RG", f / r), ("ln(F/RG)", np.log(f / r)), ("F/W9", f / w)):
                UT._add(rows, "mult", s, gname + ": среднее " + k, int(m.sum()), v.mean() if m.any() else NAN, note=note)
    return pd.DataFrame(rows)


def coef(parts: dict) -> pd.DataFrame:
    """По активным месяцам каждого ряда (kind = month) и итоги (kind = summary, stat ≠ ""): среднее, медиана, доли > 0 / < 0 / = 0 / на пределе по месяцам."""
    rows = []
    for s in AB:
        f = parts[s].reset_index(drop=True)
        for D, g in f[f["active"].to_numpy(bool)].groupby("refit", sort=True):
            r = g.iloc[0]
            bd = any(abs(float(r[c + "_hat"])) >= LIM[c] - 1e-9 for c in USED[s])
            rows.append(dict(kind="month", stat="", series=s, refit=str(pd.Timestamp(D).date()), n_pool=int(r["n_pool"]), n_inf=int(r["n_inf"]), n_rows=len(g), n_top=int(g["top"].sum()), n_ab=int((g["src"] == "AB").sum()),
                             omega_a=float(r["omega_a"]), omega_b=float(r["omega_b"]), omega_c=float(r["omega_c"]), a_hat=float(r["a_hat"]), b_hat=float(r["b_hat"]), c_hat=float(r["c_hat"]),
                             start=int(r["start"]), f_opt=float(r["f_opt"]), kkt=str(r["kkt"]), on_bound=bd))
    df = pd.DataFrame(rows)
    for s in AB:
        mo = df[(df["kind"] == "month") & (df["series"] == s)]
        for stat, fn in (("mean", lambda v: v.mean()), ("median", lambda v: v.median()), ("share_pos", lambda v: (v > 0).mean()), ("share_neg", lambda v: (v < 0).mean()), ("share_zero", lambda v: (v == 0).mean()),
                         ("share_bound", lambda v: np.nan)):
            o = dict(kind="summary", stat=stat, series=s, refit="", n_rows=len(mo))
            for c in "abc":
                if c in USED[s] and len(mo):
                    o[c + "_hat"] = float(mo["on_bound"].mean()) if stat == "share_bound" else float(fn(mo[c + "_hat"]))
            df = pd.concat([df, pd.DataFrame([o])], ignore_index=True)
    return df


def _ci_rows(ls: dict, F: dict, tp) -> list:
    n, day, rows = len(tp), np.asarray(tp == E.DAY), []
    trg = np.asarray(F[XJ]) != np.asarray(F[RGE])
    for rid, b in (("R1", RGE), ("R2", XA), ("R3", XB), ("R4", XC)):
        lh, lb = ls[XJ], ls[b]
        top = np.zeros(n, bool)
        top[np.argsort(-(lb - lh), kind="stable")[:H.TOPK]] = True    # СВОИ лучшие даты AB-j: наибольшее l_b − l_AB-j для базы своей строки
        differ = np.asarray(F[XJ]) != np.asarray(F[b])
        for item, key, keep, note in (("ci_all", str(n), np.ones(n, bool), "все даты D_M"), ("ci_no_day", "2022-02-24", ~day, "без 24.02.2022"),
                                       ("ci_no_top%d" % H.TOPK, str(n - H.TOPK), ~top, "без %d лучших для AB-j дат; даты ранжируются по l_b − l_AB-j базы своей строки; описание после ранжирования, не тест" % H.TOPK)):
            if differ[keep].any():
                r = H._sub(lh, lb, keep, trg)
            else:
                r = dict(n=int(keep.sum()), delta_pct=0.0, lo90_pct=0.0, hi90_pct=0.0, p_dm=NAN)
            rows.append(dict(team="AB", series=XJ, base=b, rid=rid, item=item, key=key, n=r["n"], delta_pct=r["delta_pct"], contrib_pct=NAN, value=NAN, p_dm=r["p_dm"], lo90_pct=r["lo90_pct"], hi90_pct=r["hi90_pct"],
                             n_trig=int(trg[keep].sum()), n_differ=int(differ[keep].sum()), note=note + ("; " + SAME if not differ[keep].any() else "")))
    return rows


def years(ls: dict, F: dict, tp) -> pd.DataFrame:
    tp = pd.DatetimeIndex(tp)
    base = pd.DataFrame(E.years_rows("AB", dict(ls=ls, tp=tp, F=F, main=XJ, ctl=RGE)))
    return pd.concat([base, pd.DataFrame(_ci_rows(ls, F, tp))], ignore_index=True)


def _sm(c: pd.DataFrame, series: str, stat: str, col: str) -> float:
    return float(UT._one(c, kind="summary", series=series, stat=stat)[col])


def _dir(c: pd.DataFrame, series: str, col: str) -> tuple:
    m = _sm(c, series, "mean", col)
    w = "усиление" if m > 0 else "ослабление" if m < 0 else "без изменения"
    pc = lambda s: fnum(100.0 * _sm(c, series, s, col), 1) + " %"      # noqa: E731
    return w, dict(mean=m, share_pos=_sm(c, series, "share_pos", col), share_neg=_sm(c, series, "share_neg", col), share_zero=_sm(c, series, "share_zero", col), share_bound=_sm(c, series, "share_bound", col)), (
        "направление по AB_COEF.csv: %s (среднее %s; месяцев > 0: %s, < 0: %s, = 0: %s, на пределе: %s)" % (w, fnum(m, 4), pc("share_pos"), pc("share_neg"), pc("share_zero"), pc("share_bound")))


def _a1(r: dict, c: pd.DataFrame, N: int) -> tuple:
    a = ALPHA
    dl = {i: float(r[i]["delta_pct"]) for i in ("R1", "R2", "R3", "R4")}
    pd_ = {i: float(r[i]["p_dm"]) for i in dl}
    ph = {i: float(r[i]["p_holm12"]) for i in dl}
    mj = c[(c["kind"] == "month") & (c["series"] == XJ)]
    if (mj["a_hat"] == 0).all() and (mj["b_hat"] == 0).all():
        return "1а", "нет: оценка ни в одном месяце не отошла от RG, выпуск совпадает с RG"
    if not dl["R1"] < 0:
        return "1б", "нет: AB-j не лучше RG-e"
    if dl["R2"] >= 0 or dl["R3"] >= 0:
        who = [nm for nm, i in (("AB-a", "R2"), ("AB-b", "R3")) if dl[i] >= 0]
        return "1в", "нет: AB-j лучше RG-e, но не лучше однокомпонентного контроля (%s) — выигрыш даёт один вклад, а не согласование" % ", ".join(who)
    if dl["R4"] >= 0:
        return "1г", "нет: AB-j не лучше поправки уровня AB-c — выигрыш объясняется уровнем"
    if any(not pd_[i] < a for i in dl):
        return "1д", "численно да, номинально не значимо"
    if not (float(r["R1"]["p_N"]) < a and float(r["R1"]["p_spa_c"]) < a and all(ph[i] < a for i in dl)):
        return "1е", "номинально да, после поправок не значимо"
    return "1ж", "да, значимо и после поправок (N %d, Холм 12)" % N


def _lvl(p_a: float, p_b: float, h_a: float, h_b: float) -> str:
    if not (p_a < ALPHA and p_b < ALPHA):
        return "численно, номинально не значимо"
    return "после поправок" if h_a < ALPHA and h_b < ALPHA else "номинально"


def answers(main: pd.DataFrame, coef: pd.DataFrame) -> pd.DataFrame:
    """Два прямых ответа (STAT_PLAN разд. 5): правило объявлено до счёта; каждый ответ — ветка, числа и фраза о просмотре."""
    r = {i: UT._one(main, rid=i) for i in ("R1", "R2", "R3", "R4", "R10", "R11")}
    N = int(r["R1"]["n_holm"])
    br, tx = _a1(r, coef, N)
    nm = {k: float(r[i][c]) for i in ("R1", "R2", "R3", "R4") for k, c in (("delta_" + i, "delta_pct"), ("p_" + i, "p_dm"), ("p_holm12_" + i, "p_holm12"))}
    nm.update(p_N_R1=float(r["R1"]["p_N"]), p_spa_R1=float(r["R1"]["p_spa_c"]))
    tx += " (" + "; ".join("%s: Δ %s %%, p DM %s, p Холма-12 %s" % (i, fnum(nm["delta_" + i]), fp(nm["p_" + i]), fp(nm["p_holm12_" + i])) for i in ("R1", "R2", "R3", "R4")) + "; R1: p по N %s, p SPA %s)" % (fp(nm["p_N_R1"]), fp(nm["p_spa_R1"]))
    rows = [dict(q=1, question="Помогает ли совместное согласование двух уже работающих поправок?", branch=br, text=tx, numbers=json.dumps(nm, ensure_ascii=False, sort_keys=True))]
    d = {i: float(r[i]["delta_pct"]) for i in ("R2", "R3", "R10", "R11")}
    p = {i: float(r[i]["p_dm"]) for i in d}
    h = {i: float(r[i]["p_holm12"]) for i in d}
    need = (d["R10"] < 0 and d["R3"] < 0, d["R11"] < 0 and d["R2"] < 0)             # (a — сила z1, b — сила DRe)
    br2 = "2" + {(False, False): "а", (True, False): "б", (False, True): "в", (True, True): "г"}[need]
    nm2, parts = {"delta_" + i: v for i, v in d.items()}, []
    nm2.update({"p_" + i: v for i, v in p.items()})
    for ok, nmx, ser, col, ra, rb in ((need[0], "сила неожиданности z1", XA, "a_hat", "R10", "R3"), (need[1], "сила диапазона DRe", XB, "b_hat", "R11", "R2")):
        if ok:
            w, num, s = _dir(coef, ser, col)
            nm2.update({"%s_%s" % (col, k): v for k, v in num.items()})
            parts.append("%s: %s; %s" % (nmx, _lvl(p[ra], p[rb], h[ra], h[rb]), s))
    tx2 = ("ни один вклад не потребовал изменения (требование: вклад z1 — Δ R10 < 0 и Δ R3 < 0; вклад DRe — Δ R11 < 0 и Δ R2 < 0)" if not parts else "требовал изменения численно — " + " | ".join(parts))
    tx2 += " (R10: Δ %s %%, p DM %s; R3: Δ %s %%, p DM %s; R11: Δ %s %%, p DM %s; R2: Δ %s %%, p DM %s)" % tuple(x for i in ("R10", "R3", "R11", "R2") for x in (fnum(d[i]), fp(p[i])))
    rows.append(dict(q=2, question="Какой из вкладов действительно требовал изменения?", branch=br2, text=tx2, numbers=json.dumps(nm2, ensure_ascii=False, sort_keys=True)))
    df = pd.DataFrame(rows)
    df["text"] = df["text"] + "; " + PHRASE
    return df
