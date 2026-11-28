"""T1 цикл 7: отчёт C7_DEV.md (+ C7_FULL.md, если full считался) из таблиц; `--write` пишет, `--check` сверяет и ничего не пишет."""
from __future__ import annotations

import json
import sys

import pandas as pd

from . import c7_spec as S

NOTE = "Ограниченный МНК (Σ наклонов ln RV = s); база B0 = FINAL (КЛ0). Разработка 2018–2021 (t⁺ ≤ 31.12.2021), шкала О; до аудита не применимо — после аудита."


def _f(x) -> str:
    return "—" if pd.isna(x) else f"{x:.4f}"


def dev_text() -> str:
    d = S.DOCS
    v, dr, co = (pd.read_csv(d / n) for n in ("dev_variants.csv", "dev_draws.csv", "dev_coef.csv"))
    dec = json.loads((d / "decision.json").read_text(encoding="utf-8"))
    L = [f"# C7_DEV — T1 цикл 7, h = 22 (dev)", "", NOTE, "",
         f"Решение: выбран **{dec['selected'] or 'ничего'}**; принятые: {dec['accepted'] or 'нет'}; seed {dec['seed']}, сеточных дат {dec['n_dates_grid']}.", "",
         "| вариант | s | М17 dev | М17 B0 | Δ % | лет лучше | p DM | M17 CL | контроль CU мин/мед/макс | p перм. | принят |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in v.iterrows():
        if r["variant"] == "CL":
            L.append(f"| CL | — | {_f(r['M17'])} | {_f(r['M17_KL0'])} | {_f(-r['rel_pct'])} | — | — | — | — | — | — |")
            continue
        L.append(f"| {r['variant']} | {r['s']} | {_f(r['M17'])} | {_f(r['M17_KL0'])} | {_f(-r['rel_pct'])} | {r.get('years_better', '—')} | {_f(r.get('dm_p1'))} | "
                 f"{_f(r['M17_CL'])} | {_f(r['ctrl_min'])}/{_f(r['ctrl_median'])}/{_f(r['ctrl_max'])} | {_f(r['p_perm'])} | {'да' if r['accepted'] else 'нет'} |")
    L += ["", "Δ % — рост М17 против B0 (положительное — хуже). Суммы наклонов по шагам (B0 — свободная оценка):", "",
          "| вариант | " + " | ".join(str(y) for y in sorted(co["step"].unique())) + " |", "|---|" + "---|" * co["step"].nunique()]
    for name, g in co.groupby("variant", sort=False):
        L.append(f"| {name} | " + " | ".join(f"{x:.3f}" for x in g.sort_values("step")["sum"]) + " |")
    L += ["", f"Реализаций контроля CU на вариант: {dr.groupby('variant').size().iloc[0]}. Full не считается, если ни один вариант не принят (решение — по dev, цель 0,900 не участвует).", ""]
    return "\n".join(L)


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    t, f = dev_text(), S.DOCS / "C7_DEV.md"
    if argv == ["--write"]:
        f.write_text(t, encoding="utf-8")
        return 0
    ok = f.exists() and f.read_text(encoding="utf-8") == t
    print("OK" if ok else "РАСХОЖДЕНИЕ C7_DEV.md с таблицами")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
