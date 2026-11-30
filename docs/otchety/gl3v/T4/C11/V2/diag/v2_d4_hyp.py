"""В2, d4: потолки гипотез угла В2 над HS22 (dev, PIT, просмотр до регистрации — первая цифра потолок).

Все ступени вложены: параметр 0 ⇒ ln F ≡ ln HS22 побитно. Параметры — PIT помесячно: для месяца D пул — пары с t⁺ < начала D
(эмбарго 22 сессии по построению: у строки прогноза d ≥ начала D > t⁺ любой пары пула), ≥ 252 дат t⁺, иначе параметр 0;
критерий — М17-свёртка QLIKE на пуле; ничья — меньший |параметр| (первый в сетке, сетка упорядочена от 0).
Режим рынка дня d (общий для 17 бумаг, только данные ≤ d): терциль mdev = mf22 − mfL по прошлым датам (< d, ≥ 252);
«спад» — mf5 ≤ mf22. Долгий уровень бумаги ℓ_m = ln RV^m (m = 66, 126, 252 сессий ≤ d; арифметическое среднее RV).

H1 CR22  ln F = ln HS22 + ρ_s·(ℓ252 − ln HS22): возврат к долгому уровню бумаги с силой по режиму s (3 терциля).
H1a      то же, ρ общий (без режима) — контроль «режим не нужен»;  H1p — режим даты d − 252 (плацебо режима);
H1L      ℓ дня d − 252 (плацебо уровня: тот же разброс, не та дата).
H2 AM22  ln F = ln HS22 + ρ_s·(ℓ_{m_s} − ln HS22): память уровня m_s ∈ {66, 126, 252} и ρ_s по режиму (адаптивная память).
H3 MI22  ln F = ln HS22 − ρ_M·(mf22 − mfL) − ρ_I·((ln HS22 − ℓ252) − (mf22 − mfL)): разная сила возврата рыночной
         и собственной частей отклонения (рыночный фактор в ядре возврата). H3p — рыночная часть даты d − 252.
H4 QM22  ln F = ln HS22 + c_s, c_s = ln mean_pool,s(y/F) с обрезкой Q0,99 (множитель QLIKE по режиму рынка) — L22s на режимах
         рынка; H4a — общий c (уровень без режима).
H5 HF22  ln F = ln HS22 + ρ_s·(ℓ252 − ln HS22), режим 2 состояний: «высокий и спад» против остальных.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C11/V2/diag/v2_d4_hyp.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import v2_common as V

L = V.Log("d4_hyp.txt")
k = V.frame()
y = k["y"].to_numpy()
tk = k["ticker"].to_numpy()
tp = k["tp"].to_numpy()
per = k["date"].dt.to_period("M").to_numpy()
HS = k["HS22"].to_numpy()
M22 = k["M22"].to_numpy()

# режим рынка по датам (PIT)
p = V.panel_state()
ms = V.market_state(p).sort_values("date").reset_index(drop=True)
ms["mdev"] = ms["mf22"] - ms["mfL"]
ms["fall"] = (ms["mf5"] <= ms["mf22"]).astype(int)
mv = ms["mdev"].to_numpy()
reg = np.ones(len(ms), int)
for j in range(len(ms)):
    past = mv[:j][np.isfinite(mv[:j])]
    if len(past) >= 252 and np.isfinite(mv[j]):
        q1, q2 = np.quantile(past, [1 / 3, 2 / 3])
        reg[j] = 0 if mv[j] <= q1 else (2 if mv[j] > q2 else 1)
ms["reg"] = reg
ms["reg_p"] = ms["reg"].shift(252)  # плацебо: режим даты d − 252 сессий рынка
ms["mdev_p"] = ms["mdev"].shift(252)
k = k.merge(ms[["date", "reg", "reg_p", "fall", "mdev", "mdev_p"]], on="date", how="left", validate="many_to_one")
R3 = k["reg"].to_numpy()
R3p = k["reg_p"].fillna(1).astype(int).to_numpy()
RHF = ((R3 == 2) & (k["fall"].to_numpy() == 1)).astype(int)
ONE = np.zeros(len(k), int)
ell = {m: np.log(k[f"rv{m}"].to_numpy()) for m in (66, 252)}
p126 = p.groupby("ticker", sort=False)["rvx"].transform(lambda s: s.rolling(126, min_periods=126).mean())
ell[126] = np.log(k[["date", "ticker"]].merge(p[["date", "ticker"]].assign(v=p126), on=["date", "ticker"], how="left",
                                              validate="one_to_one")["v"].to_numpy())
ell252_p = V.C.shift_sessions(k, ell[252], 252, fill=ell[252])  # плацебо уровня: ℓ на 252 строки бумаги раньше (первые 252 — без сдвига)
GRID = np.array([0.0, 0.05, -0.05, 0.1, -0.1, 0.15, -0.15, 0.2, -0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6])


def m17p(q, m):
    return float(pd.Series(q[m]).groupby(tk[m]).mean().mean())


def pit_rho(direction, states, grid=GRID, min_n=1500):
    """ρ_s помесячно: ln F = HS + ρ_s·direction. Возвращает ln F и средние ρ по годам."""
    out = HS.copy()
    rho = np.zeros(len(HS))
    for P in sorted(set(per)):
        pool = tp < np.datetime64(P.start_time)
        if len(np.unique(tp[pool])) < 252:
            continue
        rows = per == P
        best_all = min(grid, key=lambda g: m17p(V.C.qlike(y, HS + g * direction), pool))
        for s in np.unique(states):
            ms_ = pool & (states == s)
            g = best_all if ms_.sum() < min_n else min(grid, key=lambda g: m17p(V.C.qlike(y, HS + g * direction), ms_))
            rho[rows & (states == s)] = g
    out = HS + rho * direction
    return out, rho


def pit_mem(states, mems=(66, 126, 252), grid=GRID, min_n=1500):
    rho = np.zeros(len(HS))
    lev = np.zeros(len(HS))
    for P in sorted(set(per)):
        pool = tp < np.datetime64(P.start_time)
        if len(np.unique(tp[pool])) < 252:
            continue
        rows = per == P
        for s in np.unique(states):
            ms_ = pool & (states == s)
            if ms_.sum() < min_n:
                ms_ = pool
            best = min(((m17p(V.C.qlike(y, HS + g * (ell[m] - HS)), ms_), abs(g), g, m) for m in mems for g in grid))
            sel = rows & (states == s)
            rho[sel] = best[2]
            lev[sel] = best[3]
    lf = HS.copy()
    for m in mems:
        sel = lev == m
        lf[sel] = HS[sel] + rho[sel] * (ell[m][sel] - HS[sel])
    return lf, rho, lev


def pit_two(dm, di, grid=np.array([0.0, 0.1, -0.1, 0.2, -0.2, 0.3, 0.4, 0.5])):
    a = np.zeros(len(HS))
    b = np.zeros(len(HS))
    for P in sorted(set(per)):
        pool = tp < np.datetime64(P.start_time)
        if len(np.unique(tp[pool])) < 252:
            continue
        rows = per == P
        best = min(((m17p(V.C.qlike(y, HS - g1 * dm - g2 * di), pool), abs(g1) + abs(g2), g1, g2) for g1 in grid for g2 in grid))
        a[rows], b[rows] = best[2], best[3]
    return HS - a * dm - b * di, a, b


def pit_mult(states, min_n=1500):
    c = np.zeros(len(HS))
    r = y / np.exp(HS)
    for P in sorted(set(per)):
        pool = tp < np.datetime64(P.start_time)
        if len(np.unique(tp[pool])) < 252:
            continue
        rows = per == P

        def cm(m):
            rr = r[m]
            rr = np.minimum(rr, np.quantile(rr, 0.99))
            w = 1.0 / pd.Series(tk[m]).map(pd.Series(tk[m]).value_counts()).to_numpy()
            return float(np.log(np.sum(w * rr) / w.sum()))

        ca = cm(pool)
        for s in np.unique(states):
            ms_ = pool & (states == s)
            c[rows & (states == s)] = cm(ms_) if ms_.sum() >= min_n else ca
    return HS + c, c


yrs = k["date"].dt.year.to_numpy()
res = {}
res["H1 CR22 (ρ по 3 режимам)"], rho1 = pit_rho(ell[252] - HS, R3)
res["H1a (ρ общий)"], rho1a = pit_rho(ell[252] - HS, ONE)
res["H1p (режим d−252)"], _ = pit_rho(ell[252] - HS, R3p)
res["H1L (ℓ d−252, режим d)"], _ = pit_rho(ell252_p - HS, R3)
res["H2 AM22 (память и ρ по режиму)"], rho2, lev2 = pit_mem(R3)
res["H2a (память и ρ общие)"], _, lev2a = pit_mem(ONE)
dmk = k["mdev"].to_numpy()
dmk_p = np.nan_to_num(k["mdev_p"].to_numpy())
di = (HS - ell[252]) - dmk
res["H3 MI22 (ρ_M, ρ_I)"], a3, b3 = pit_two(dmk, di)
res["H3p (рыночная часть d−252)"], _, _ = pit_two(dmk_p, (HS - ell[252]) - dmk_p)
res["H4 QM22 (c по режиму)"], c4 = pit_mult(R3)
res["H4a (c общий)"], c4a = pit_mult(ONE)
res["H5 HF22 (ρ: выс.+спад / прочее)"], rho5 = pit_rho(ell[252] - HS, RHF)
res["H5a (ρ общий, = H1a)"] = res["H1a (ρ общий)"]

act = np.zeros(len(HS), bool)
for P in sorted(set(per)):
    if len(np.unique(tp[tp < np.datetime64(P.start_time)])) >= 252:
        act[per == P] = True
L(f"активных строк (пул ≥ 252 дат): {act.sum()} из {len(HS)}, с {k.loc[act, 'date'].min().date()}")
L(V.C.HEAD)
for nm, lf in res.items():
    L(V.C.fmt(V.C.row(k, y, HS, lf, 22, nm, "HS22")))
L("")
L("против своих контролей:")
pairs = [("H1 CR22 (ρ по 3 режимам)", "H1a (ρ общий)"), ("H1 CR22 (ρ по 3 режимам)", "H1p (режим d−252)"),
         ("H1 CR22 (ρ по 3 режимам)", "H1L (ℓ d−252, режим d)"), ("H1a (ρ общий)", "H1L (ℓ d−252, режим d)"),
         ("H2 AM22 (память и ρ по режиму)", "H2a (память и ρ общие)"), ("H2 AM22 (память и ρ по режиму)", "H1 CR22 (ρ по 3 режимам)"),
         ("H3 MI22 (ρ_M, ρ_I)", "H3p (рыночная часть d−252)"), ("H3 MI22 (ρ_M, ρ_I)", "H1a (ρ общий)"),
         ("H4 QM22 (c по режиму)", "H4a (c общий)"), ("H5 HF22 (ρ: выс.+спад / прочее)", "H1a (ρ общий)")]
for a, b in pairs:
    L(V.C.fmt(V.C.row(k, y, res[b], res[a], 22, a, b)))
L("")
L("против M22 (B0 цикла C8):")
for nm in ("H1 CR22 (ρ по 3 режимам)", "H1a (ρ общий)", "H2 AM22 (память и ρ по режиму)", "H3 MI22 (ρ_M, ρ_I)"):
    L(V.C.fmt(V.C.row(k, y, M22, res[nm], 22, nm, "M22")))
L(V.C.fmt(V.C.row(k, y, M22, HS, 22, "HS22", "M22")))
L("")
L("ρ по годам и режимам (H1):", {int(Y): [round(float(rho1[(yrs == Y) & (R3 == s)].mean()), 3) for s in (0, 1, 2)] for Y in (2018, 2019, 2020, 2021)})
L("ρ общий по годам (H1a):", {int(Y): round(float(rho1a[yrs == Y].mean()), 3) for Y in (2018, 2019, 2020, 2021)})
L("H2 память по режимам (доля 66/126/252):", {s: pd.Series(lev2[act & (R3 == s)]).value_counts(normalize=True).round(2).to_dict() for s in (0, 1, 2)})
L("H3 ρ_M, ρ_I по годам:", {int(Y): (round(float(a3[yrs == Y].mean()), 3), round(float(b3[yrs == Y].mean()), 3)) for Y in (2018, 2019, 2020, 2021)})
L("H4 c по режимам (среднее):", {s: round(float(c4[act & (R3 == s)].mean()), 3) for s in (0, 1, 2)}, "общий", round(float(c4a[act].mean()), 3))
L("H5 ρ (выс.+спад / прочее) по годам:", {int(Y): [round(float(rho5[(yrs == Y) & (RHF == s)].mean()), 3) for s in (0, 1)] for Y in (2018, 2019, 2020, 2021)})
L("доли режимов (строк, активные):", pd.Series(R3[act]).value_counts(normalize=True).round(3).to_dict(), "; выс.+спад", round(float(RHF[act].mean()), 3))
L.save()
