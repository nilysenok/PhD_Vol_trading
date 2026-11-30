"""В2, d1: проверка сдвига (Д1, `dannye.md`) рыночных рядов панели dev, которые входят в гипотезы В2.

c(s) = corr(x_d, z_{d+s}), s = −2…+1, z — величина, известная в день d+s по данным 17 бумаг:
- ln rv_IMOEX, ln rv_RVI, ln rv_MOEXFN — с mf1 (среднее по бумагам ln RV дня) → максимум должен быть при s = 0;
- Δ ln close_RVI (уровень RVI) — с доходностью IMOEX (ln close) дня d+s → минимум (отрицательная связь) при s = 0;
  для ряда с плоским профилем — вторая проверка через связанную величину: Δ ln close_RVI с Δ mf1.
Ряд с экстремумом не при s = 0 в гипотезы не входит (или входит со сдвигом, объявленным в карточке).
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C11/V2/diag/v2_d1_shift.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import v2_common as V

L = V.Log("d1_shift.txt")
p = V.panel_state()
m = V.market_state(p).sort_values("date").reset_index(drop=True)
m["dmf1"] = m["mf1"].diff()
m["r_imoex"] = np.log(m["close_IMOEX"]).diff()
m["drvi"] = np.log(m["close_RVI"]).diff()


def c(x, z, s):
    zz = m[z].shift(-s)
    ok = m[x].notna() & zz.notna() & np.isfinite(m[x]) & np.isfinite(zz)
    return float(np.corrcoef(m.loc[ok, x], zz[ok])[0, 1])


for col in ("rv_IMOEX", "rv_RVI", "rv_MOEXFN", "rv_MOEXOG"):
    m["l_" + col] = np.log(m[col].where(m[col] > 0))
    m["d_" + col] = m["l_" + col].diff()
    lv = {s: round(c("l_" + col, "mf1", s), 3) for s in (-2, -1, 0, 1)}
    dv = {s: round(c("d_" + col, "dmf1", s), 3) for s in (-2, -1, 0, 1)}
    best = max(dv, key=lambda s: dv[s])
    L(f"сдвиг {col}: уровни corr(ln x_d, mf1_(d+s)) {lv}; приращения {dv}; максимум приращений при s = {best}",
      "— OK" if best == 0 else "— НЕ ПОСЛЕДНИЙ ДЕНЬ")
rv = {s: round(c("drvi", "r_imoex", s), 3) for s in (-2, -1, 0, 1)}
best = min(rv, key=lambda s: rv[s])
L(f"сдвиг close_RVI: corr(Δln RVI_d, r_IMOEX_(d+s)) {rv}; минимум при s = {best}", "— OK" if best == 0 else "— НЕ ПОСЛЕДНИЙ ДЕНЬ")
rv2 = {s: round(c("drvi", "dmf1", s), 3) for s in (-2, -1, 0, 1)}
best2 = max(rv2, key=lambda s: rv2[s])
L(f"сдвиг close_RVI (связанная величина): corr(Δln RVI_d, Δmf1_(d+s)) {rv2}; максимум при s = {best2}",
  "— OK" if best2 == 0 else "— НЕ ПОСЛЕДНИЙ ДЕНЬ")
# контроль самой процедуры: mf1 против себя со сдвигом (известный ответ — максимум 1 при s = 0)
L("контроль процедуры: corr(Δmf1_d, Δmf1_(d+s))", {s: round(c("dmf1", "dmf1", s), 3) for s in (-2, -1, 0, 1)})
# доля дат, где RVI не изменился (плоский профиль, Д4 — подстановка)
flat = float((m["drvi"] == 0).mean())
L("доля дат с Δ ln RVI = 0:", round(flat, 4), "; длиннейший отрезок константы:",
  int(m["close_RVI"].groupby((m["close_RVI"] != m["close_RVI"].shift()).cumsum()).size().max()))
L.save()
