"""В2, d5: асимметричный возврат к долгому уровню (страховка QLIKE от недопрогноза) и где сосредоточена потеря HS22.

Довод: QLIKE штрафует недопрогноз линейно по r = y/F, перепрогноз — логарифмически; d4 показал, что симметричный возврат к
долгому уровню, выученный в спокойные 2017–2019, разрушает 2020 (недопрогноз перед шоком). Поэтому проверяется только подъём
снизу: прогноз ниже долгого уровня поднимается к нему, выше — не трогается.

(а) Потеря HS22 по месяцам даты d (М17 месяца × доля строк) — где сосредоточена ошибка dev.
H6  AU22  ln F = ln HS22 + ρ⁺·max(ℓ252 − ln HS22, 0) + ρ⁻·min(ℓ252 − ln HS22, 0), (ρ⁺, ρ⁻) PIT помесячно (сетка 0…0,6).
H6u       только ρ⁺ (ρ⁻ ≡ 0) — «пол долгого уровня».
H6m       рыночный пол: ln F = ln HS22 + ρ⁺·max(mfL − mf22, 0) — подъём всех бумаг, когда рынок спокойнее своего года.
H6um      бумажный пол уровнем ℓ_i = ln RV252_i и рыночный вместе (ρ⁺_I, ρ⁺_M).
Контроли: H6uL — ℓ дня d − 252 строк бумаги (плацебо уровня); H6mp — рыночная часть даты d − 252; H6u0 — пол к PIT-среднему
ln HS22 бумаги за 252 прошлые строки (тот же механизм «пола», уровень без RV — контроль того, что важен уровень RV).
PIT, эмбарго и критерий — как d4. Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C11/V2/diag/v2_d5_asym.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import v2_common as V

L = V.Log("d5_asym.txt")
k = V.frame()
y = k["y"].to_numpy()
tk = k["ticker"].to_numpy()
tp = k["tp"].to_numpy()
per = k["date"].dt.to_period("M").to_numpy()
HS = k["HS22"].to_numpy()
M22 = k["M22"].to_numpy()
yrs = k["date"].dt.year.to_numpy()
p = V.panel_state()
ms = V.market_state(p).sort_values("date").reset_index(drop=True)
ms["mdev"] = ms["mf22"] - ms["mfL"]
ms["mdev_p"] = ms["mdev"].shift(252)
k = k.merge(ms[["date", "mdev", "mdev_p"]], on="date", how="left", validate="many_to_one")
ell = np.log(k["rv252"].to_numpy())
ell_p = V.C.shift_sessions(k, ell, 252, fill=ell)
hs_bar = pd.Series(HS).groupby(tk).transform(lambda s: s.shift(1).rolling(252, min_periods=60).mean()).fillna(pd.Series(HS)).to_numpy()
q = V.C.qlike(y, HS)

L("## (а) потеря HS22 по месяцам d: доля суммы М17-вкладов (строки × QLIKE / n бумаги), топ-12")
nt = pd.Series(tk).map(pd.Series(tk).value_counts()).to_numpy()
contrib = pd.Series(q / nt / 17).groupby(k["date"].dt.to_period("M").astype(str).to_numpy()).sum()
tot = contrib.sum()
top = contrib.sort_values(ascending=False).head(12)
L({m: round(float(v / tot), 3) for m, v in top.items()})
L("доля 2020-02…2020-04:", round(float(contrib[[m for m in contrib.index if m in ("2020-02", "2020-03", "2020-04")]].sum() / tot), 3),
  "; 2021-10…2021-11:", round(float(contrib[[m for m in contrib.index if m in ("2021-10", "2021-11")]].sum() / tot), 3))
up = np.log(y) > HS
L("доля потери от недопрогноза (y > F):", round(float((q * up / nt).sum() / (q / nt).sum()), 3))

G = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6])


def m17p(qq, m):
    return float(pd.Series(qq[m]).groupby(tk[m]).mean().mean())


def pit(dirs, grid=G):
    """ln F = HS + Σ_j ρ_j·dirs[j]; ρ — PIT помесячно по сетке (декартово произведение), ничья — меньшая Σ|ρ|."""
    from itertools import product
    nd = len(dirs)
    rho = np.zeros((len(HS), nd))
    combos = list(product(grid, repeat=nd))
    for P in sorted(set(per)):
        pool = tp < np.datetime64(P.start_time)
        if len(np.unique(tp[pool])) < 252:
            continue
        best = min(((m17p(V.C.qlike(y, HS + sum(c[j] * dirs[j] for j in range(nd))), pool), sum(c), c) for c in combos))
        rho[per == P] = best[2]
    return HS + sum(rho[:, j] * dirs[j] for j in range(nd)), rho


pos = np.maximum(ell - HS, 0)
neg = np.minimum(ell - HS, 0)
mpos = np.maximum(-k["mdev"].to_numpy(), 0)
mpos_p = np.maximum(-np.nan_to_num(k["mdev_p"].to_numpy()), 0)
res, rh = {}, {}
res["H6 AU22 (ρ⁺, ρ⁻)"], rh["H6"] = pit([pos, neg])
res["H6u (пол ℓ252, ρ⁺)"], rh["H6u"] = pit([pos])
res["H6uL (пол ℓ d−252)"], _ = pit([np.maximum(ell_p - HS, 0)])
res["H6u0 (пол к среднему ln HS22)"], _ = pit([np.maximum(hs_bar - HS, 0)])
res["H6m (рыночный пол)"], rh["H6m"] = pit([mpos])
res["H6mp (рыночный пол d−252)"], _ = pit([mpos_p])
res["H6um (пол бумаги + рынка)"], rh["H6um"] = pit([pos, mpos])
L(f"## (б) потолки, dev, PIT (активно с {k.loc[rh['H6u'][:, 0] != 0, 'date'].min().date() if (rh['H6u'][:, 0] != 0).any() else '—'})")
L(V.C.HEAD)
for nm, lf in res.items():
    L(V.C.fmt(V.C.row(k, y, HS, lf, 22, nm, "HS22")))
L("против контролей:")
for a, b in (("H6u (пол ℓ252, ρ⁺)", "H6uL (пол ℓ d−252)"), ("H6u (пол ℓ252, ρ⁺)", "H6u0 (пол к среднему ln HS22)"),
             ("H6m (рыночный пол)", "H6mp (рыночный пол d−252)"), ("H6 AU22 (ρ⁺, ρ⁻)", "H6u (пол ℓ252, ρ⁺)"),
             ("H6um (пол бумаги + рынка)", "H6u (пол ℓ252, ρ⁺)")):
    L(V.C.fmt(V.C.row(k, y, res[b], res[a], 22, a, b)))
L("против M22:")
for nm in res:
    L(V.C.fmt(V.C.row(k, y, M22, res[nm], 22, nm, "M22")))
for nm, r in rh.items():
    L(f"{nm}: ρ по годам", {int(Y): [round(float(r[yrs == Y, j].mean()), 3) for j in range(r.shape[1])] for Y in (2018, 2019, 2020, 2021)})
L("доля строк с подъёмом (ℓ252 > ln HS22):", round(float((pos > 0).mean()), 3), "; средний подъём при ρ⁺ = 0,3:", round(float(0.3 * pos[pos > 0].mean()), 3))
L.save()
