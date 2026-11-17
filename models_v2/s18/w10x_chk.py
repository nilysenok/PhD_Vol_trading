"""W10, роль M: самопроверки `w10x --write | --check` (разд. 8 плана: обязательные мутации). Каждая — известный ответ и подложенная ошибка, которую она обязана поймать; провал — SystemExit.
Только чтение; временные файлы — в системном временном каталоге."""
from __future__ import annotations

import copy
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import w10x as X
from models_v2.s18 import w10x_diag as DG
from models_v2.s18 import w10x_doc as DOC
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w6dx_out as IO


def fail(msg: str):
    raise SystemExit("самопроверка: " + msg + " — отказ")


def c_sign(D, m) -> str:
    """Δ = 100·(Q_h − Q_b)/Q_b, минус — лучше; ряды против базы, не наоборот; обратная строка даёт обратный знак, а 1 − p обратной не равно p бутстрапа (№ 125, 140, 193)."""
    q = 100.0 * (m["qlike_h"] - m["qlike_b"]) / m["qlike_b"]
    if not (np.abs(q - m["delta_pct"]).max() < 1e-10 and (np.sign(m["delta_pct"]) == np.sign(m["qlike_h"] - m["qlike_b"])).all()):
        fail("знак или формула Δ")
    r0 = m.iloc[0]
    fw = AT._row("main", "M", "", r0["series"], r0["base"], D["ls"], D["tp"], np.ones(len(D["tp"]), bool))
    rv = AT._row("main", "M", "", r0["base"], r0["series"], D["ls"], D["tp"], np.ones(len(D["tp"]), bool))
    if not (np.sign(rv["delta_pct"]) == -np.sign(fw["delta_pct"]) and 1.0 - rv["p_boot"] != fw["p_boot"] and fw["p_dm"] == r0["p_dm"]):
        fail("обратная строка / 1 − p обратной не отличимы")
    return "G-sign ok: Δ = формуле во всех %d строках; обратная строка — обратный знак, «1 − p обратной» ≠ p бутстрапа (%.5g против %.5g)" % (len(m), 1.0 - rv["p_boot"], fw["p_boot"])


def c_n(D, m) -> str:
    """N Холма — из своего ключа: ни число строк, ни максимум по ключам (№ 103, 178); построчный Холм = min(1, N·p)."""
    cp = C.read_cp(D["ps"].ckpt)
    own = C.registered(cp, "Y", "W10")["n"]
    big = copy.deepcopy(cp)
    big["S.W99.Z.registered"] = dict(n=own + 7)
    mx = max(v["n"] for k, v in big.items() if k.endswith(".registered") and isinstance(v, dict) and "n" in v)
    main = m[m["block"] == "main"]
    ok = (m["n_holm"] == own).all() and own == D["N"] and own != len(m) and mx != own and C.registered(big, "Y", "W10")["n"] == own
    ok = ok and np.allclose(main["p_adj"], np.minimum(1.0, own * main["p_dm"]), rtol=0, atol=1e-15)
    if not ok:
        fail("N Холма")
    return "G-N ok: N = %d из S.W10.Y.registered (строк %d; максимум по ключам при подложенном ключе %d отличим); p Холма основного блока = min(1, N·p)" % (own, len(m), mx)


def c_ident(D, m) -> str:
    """Строка основного блока равна справочной строке оценщика; подложенное расхождение 1e-6 в p — отказ."""
    st = D["st"].set_index("hypothesis")
    r = AT._row("main", "M", "", X.Y1, "W9-U1n", D["ls"], D["tp"], np.ones(len(D["tp"]), bool))
    X.ident(r, st.loc["ref|W10-Y1|W9-U1n"], "ref")
    try:
        X.ident(dict(r, p_dm=r["p_dm"] + 1e-6), st.loc["ref|W10-Y1|W9-U1n"], "ref")
    except SystemExit:
        return "G-ident ok: строки 4а = справочным строкам оценщика (12 цифр); подложенное p + 1e-6 даёт отказ"
    fail("подложенное расхождение со справочной строкой не поймано")


def c_sums(D, m, y) -> str:
    """Σ c_p = Δ и Σ c_g = Δ (1e-10); выброшенная дата ломает обе суммы; n = 2198, 24.02.2022 на месте."""
    tp, ls = D["tp"], D["ls"]
    if not (len(tp) == 2198 and (m["n"] == 2198).all() and (tp == DG.DAY).sum() == 1):
        fail("состав основной выборки (n ≠ 2198 или нет 24.02.2022)")
    if not (y["sum_gap"].max() <= DG.TOL):
        fail("Σ вкладов ≠ Δ (%.3g)" % y["sum_gap"].max())
    r = m.iloc[0]
    k = 1000
    keep = np.delete(np.arange(len(tp)), k)
    ym = pd.DataFrame(DG.year_rows(tp[keep], {r["series"]: ls[r["series"]][keep], r["base"]: ls[r["base"]][keep]}, "", r["series"], r["base"]))
    g_p = abs(ym[ym["kind"] == "period"]["contrib_pct"].sum() - r["delta_pct"])
    gr = np.delete(DG.groups(D["rv"], *DG.thresholds(D["rv"], tp, D["d"])), k)
    g_g = abs(sum(x["contrib_pct"] for x in DG.price_rows(ls[r["series"]][keep], ls[r["base"]][keep], gr, "", "", "", r["delta_pct"])) - r["delta_pct"])
    if not (g_p > DG.TOL and g_g > DG.TOL):
        fail("выброшенная дата не ломает Σ вкладов")
    return "G-sums ok: n = 2198 (24.02.2022 в выборке); max Σ c − Δ = %.2e ≤ 1e-10; выброшенная дата: годы %.2e, группы %.2e (отличимы)" % (y["sum_gap"].max(), g_p, g_g)


def c_conc() -> str:
    """Известный ответ концентрации: 22 выигрыша a в трёх месяцах, 5 проигрышей 2a → доли = 22a/(22a − 10a); мутанты «по |g|» и «валовой выигрыш» отличимы; G ≤ 0 — доли пусты."""
    n, a = 2198, 0.01
    tp = pd.bdate_range("2018-01-04", periods=n)
    lb = np.full(n, 0.2)
    lh = lb.copy()
    lh[np.flatnonzero((tp >= "2019-01-01") & (tp < "2019-04-01"))[::3][:22]] -= a
    ls_i = np.flatnonzero(tp.year == 2021)[:5]
    lh[ls_i] += 2 * a
    k, want = DG.conc(lh, lb, tp), 22 * a / (22 * a - 10 * a)
    g = lb - lh
    m_abs = float(g[np.argsort(-np.abs(g), kind="stable")[:22]].sum()) / float(g.sum())
    m_gross = float(g[np.argsort(-g, kind="stable")[:22]].sum()) / float(np.maximum(g, 0).sum())
    kn = DG.conc(lb.copy() + np.where(np.isin(np.arange(n), ls_i), 2 * a, 0.0), lb, tp)
    ok = all(abs(k[s] - want) < 1e-12 for s in ("share_top1", "share_top5", "share_top3m")) and k["months_top3"] == "2019-01|2019-02|2019-03" and (k["k1"], k["k5"]) == (22, 110)
    if not (ok and abs(m_abs - want) > 1e-6 and abs(m_gross - want) > 1e-6 and all(math.isnan(kn[s]) for s in ("share_top1", "share_top5", "share_top3m")) and k["delta_wo_top1"] > 0):
        fail("концентрация на известном ответе")
    return "G-conc ok: доли %.6f = ожидаемому, k1 22, k5 110, месяцы 2019-01…03; мутанты «по |g|» %.4f и «валовой» %.4f отличимы; G ≤ 0 — доли пусты" % (k["share_top1"], m_abs, m_gross)


def c_pit(D) -> str:
    """PIT-пороги цены ошибок: порча RV после даты i0 не меняет пороги ≤ i0; пороги «по всей выборке» и «с самой датой» дают другие группы."""
    rv, tp, d, i0 = D["rv"], D["tp"], D["d"], 1500
    q = DG.thresholds(rv, tp, d)
    bad = rv.copy()
    bad[i0 + 1:] *= 3.0
    qb = DG.thresholds(bad, tp, d)
    g = DG.groups(rv, *q)
    n_all, n_self = (int((DG.groups(rv, *DG.thresholds(rv, tp, d, md)) != g).sum()) for md in ("all", "self"))
    if not (np.array_equal(q[0][:i0 + 1], qb[0][:i0 + 1], equal_nan=True) and np.array_equal(q[1][:i0 + 1], qb[1][:i0 + 1], equal_nan=True) and n_all > 0 and n_self > 0):
        fail("PIT-пороги цены ошибок")
    return "G-pit ok: порча RV после даты %d не меняет пороги ≤ этой даты; «по всей выборке» меняет группу у %d дат, «с самой датой» — у %d" % (i0, n_all, n_self)


def c_misc(D, m, y, rep: str) -> str:
    """Подменённое число в отчёте; запись в `--check`; направление H-Y:Q-L; техническая строка не в таблице; «подтверждено» при p Холма ≥ 0,05."""
    mm = m.copy()
    mm.loc[0, "delta_pct"] = mm.loc[0, "delta_pct"] + 0.01
    if DOC.render(mm, y, dict(status="x", N=D["N"], nw=0, note="", notes=[])) == DOC.render(m, y, dict(status="x", N=D["N"], nw=0, note="", notes=[])):
        fail("подменённое число не меняет отчёт")
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "a.csv").write_text("x")
        b0 = X.sha_tree(Path(td))
        (Path(td) / "a.csv").write_text("y")
        if X.sha_tree(Path(td)) == b0:
            fail("запись в каталог выходов не поймана")
    q = m[m["hypothesis"] == "H-Y:Q-L"].iloc[0]
    if not (q["series"] == "W9-U1n" and q["base"] == "W10-Y1l" and not m["hypothesis"].str.contains("W10-Y1e|", regex=False).any() and (m["base"] != "W10-Y1").all()):
        fail("направление H-Y:Q-L или техническая строка")
    ok = lambda *a: X.verdict(*a).startswith("подтверждено")  # noqa: E731
    if ok(-1.0, 0.01, 0.06, 0.01) or ok(-1.0, 0.01, 0.01, 0.06) or not ok(-1.0, 0.01, 0.01, 0.01) or ok(0.1, 0.0, 0.0, 0.0):
        fail("правило «подтверждено»")
    return "G-misc ok: подменённое число меняет отчёт; запись в каталог меняет sha; H-Y:Q-L = W9-U1n против W10-Y1l, технической строки нет; «подтверждено» — только при p Холма и p SPA < 0,05 и Δ < 0"


def run(D, m, y) -> list:
    rep = DOC.render(m, y, dict(status=X.status(D), N=D["N"], nw=D["key"]["n_wide"], note=X.NOTE, notes=[]))
    return [c_sign(D, m), c_n(D, m), c_ident(D, m), c_sums(D, m, y), c_conc(), c_pit(D), c_misc(D, m, y, rep)]
