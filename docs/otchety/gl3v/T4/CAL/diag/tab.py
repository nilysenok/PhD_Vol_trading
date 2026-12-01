"""Р8c-CAL: печать markdown-таблиц из `MECH_CAL.csv` и `ROB_CAL.csv` для отчётов (только чтение, stdout).
Запуск: python3 -W ignore docs/otchety/gl3v/T4/CAL/diag/tab.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]


def f(v, d=2, sign=True):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


mc = pd.read_csv(OUT / "MECH_CAL.csv")
rb = pd.read_csv(OUT / "ROB_CAL.csv")
for h in (1, 5, 22):
    print(f"\n**h{h}** (М17 базы {f(mc[mc.h == h].m17_base.iloc[0], 5, False)}; MDE 0,5 / 0,8 — {f(mc[mc.h == h].mde50_card.iloc[0], 2, False)} / {f(mc[mc.h == h].mde80_card.iloc[0], 2, False)} %)\n")
    print("| механизм | строк | доля М17 (= ORy), % | ln(y/F) событие / прочие | ORc, % | PIT, % | p DM | MDE пары 0,5 | без 2020-02…04: ORc / PIT, % |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in mc[mc.h == h].itertuples(index=False):
        s = rb[(rb.h == h) & (rb.row == r.mech) & (rb.cut == "без t⁺ 2020-02…04")]
        st = f"{f(s.orc_pct.iloc[0])} / {f(s.pit_pct.iloc[0])}" if len(s) else "—"
        lnu = f"{f(r.mean_lnu_ev, 3)} / {f(r.mean_lnu_rest, 3)}" if np.isfinite(r.mean_lnu_ev) else "—"
        n = int(r.n) if np.isfinite(r.n) else 0
        nn = f" ({int(r.n_nopit)} без PIT)" if np.isfinite(r.n_nopit) and r.n_nopit != r.n else ""
        print(f"| {r.mech} | {n}{nn} | {f(r.share_m17_pct, 2, False)} | {lnu} | {f(r.orc_pct)} | {f(r.pit_pct)} | {f(r.p_dm, 3, False)} | {f(r.mde50_pct, 2, False)} | {st} |")
    print("\nРешения (карточка):\n")
    for r in mc[mc.h == h].itertuples(index=False):
        pit = r.pit_pct if np.isfinite(r.pit_pct) else 0.0
        yb = int(r.years_better) if np.isfinite(r.years_better) else 0
        wy = r.worst_year_pct if np.isfinite(r.worst_year_pct) else 0.0
        ok = pit >= r.mde50_card and r.n > 0 and yb >= 3 and wy >= -5
        why = "" if ok else ("PIT < MDE" if pit < r.mde50_card else f"R1 (б): лет лучше {yb} из 5")
        print(f"| {r.mech} | {h} | {f(r.orc_pct)} | {f(r.pit_pct)} | {f(r.mde50_card, 2, False)} | {yb} | {r.pit_years if isinstance(r.pit_years, str) else '—'} | {'ступень' if ok else 'потолок: ' + why} |")
