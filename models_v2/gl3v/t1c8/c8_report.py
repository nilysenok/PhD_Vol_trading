"""T1 цикл 8: отчёты C8_DEV.md (+ C8_FULL.md, если full считался) из таблиц; `--write` пишет, `--check` сверяет и ничего не пишет, реестр не читает.

python3 -W ignore -m models_v2.gl3v.t1c8.c8_report --write | --check"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.kal import render
from . import c8_spec as S

f4, f2 = render._f, (lambda x: render._f(x, 2))
STAGE = {"A1": "(а) exp(σ̂²/2), окно 252", "A2": "(а) exp(m̂ + σ̂²/2), окно 252", "V1": "(в) + ln RV за 66", "B1": "(б) + расстояние до пика за 126",
         "V2": "(в) + ln RV за 66 и 126", "G1": "(г) V2 + окно обучения 4 года"}
NOTE = ("Статус: **исследовательский результат, разработка (dev, t⁺ ≤ 31.12.2021, шкала О, М17)**; окно 2022–2025 в циклах 1–7 просмотрено (толкование (70)). "
        "Карточка `C8_CARD.md` sha {c}, код sha {k}. База B0 = FINAL (КЛ0). Снижение — положительное, если вариант лучше B0. До аудита не применимо — после аудита.")


def _read(*names) -> list:
    return [pd.read_csv(S.DOCS / n) for n in names]


def _slopes(co: pd.DataFrame) -> list:
    """Сумма наклонов ln RV (d + w + m и добавленные) по шагам для каждого варианта и наклон добавленного столбца."""
    cols = [c for c in co.columns if c.startswith("b")]
    co = co.assign(total=co[cols].sum(axis=1))
    steps = sorted(co["step"].unique())
    out = ["| вариант | " + " | ".join(str(y) for y in steps) + " |", "|---|" + "---|" * len(steps)]
    for name, g in co.groupby("variant", sort=False):
        out.append(f"| {name} | " + " | ".join(f4(x, 3) for x in g.sort_values("step")["total"]) + " |")
    return out


def fails(r) -> str:
    """Какие условия правила не выполнены (по номерам разд. 3 карточки)."""
    bad = [n for n, ok in (("(1а) снижение ≥ 0,5 %", r["rel_pct"] >= 0.5), ("(1б) лет лучше ≥ 3", r["years_better"] >= 3), ("(1в) p DM < 0,10", r["dm_p1"] < 0.10),
                           ("(2) лучше CL", r["M17"] < r["M17_CL"]), ("(3) p перм. < 0,10", r["p_perm"] < 0.10), ("(4) лучше V2", bool(r["abl_ok"]))) if not ok]
    return "; ".join(bad) or "—"


def dev_text() -> str:
    v, dr, co, yr = _read("dev_variants.csv", "dev_draws.csv", "dev_coef.csv", "dev_years.csv")
    dec = json.loads((S.DOCS / "decision.json").read_text(encoding="utf-8"))
    L = ["# C8_DEV — T1 цикл 8, h = 22 (dev)", "", NOTE.format(c=S.card_sha()[:12], k=S.code_sha()[:12]), "",
         f"Решение: выбран **{dec['selected'] or 'ничего'}**; принятые: {dec['accepted'] or 'нет'}; seed {dec['seed']}, сеточных дат {dec['n_dates_grid']}.", "",
         "| вариант | ступень | М17 dev | М17 B0 | снижение % | лет лучше | p DM | М17 CL | контроль CU мин/мед/макс | p перм. | абляция | принят |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in v.iterrows():
        if r["variant"] == "CL":
            L.append(f"| CL | уровень без механизма (КЛ3) | {f4(r['M17'])} | {f4(r['M17_KL0'])} | {f2(r['rel_pct'])} | — | — | — | — | — | — | — |")
            continue
        L.append(f"| {r['variant']} | {STAGE[r['variant']]} | {f4(r['M17'])} | {f4(r['M17_KL0'])} | {f2(r['rel_pct'])} | {r['years_better']} | {f4(r['dm_p1'])} | "
                 f"{f4(r['M17_CL'])} | {f4(r['ctrl_min'])}/{f4(r['ctrl_median'])}/{f4(r['ctrl_max'])} | {f4(r['p_perm'])} | {'да' if r['abl_ok'] else 'нет'} | {'да' if r['accepted'] else 'нет'} |")
    L += ["", "Не выполнено по вариантам (разд. 3 карточки):", ""] + [f"- {r['variant']}: {fails(r)}" for _, r in v[v["variant"] != "CL"].iterrows()]
    y = yr.pivot(index="variant", columns="year", values="M17").reindex(list(v["variant"]))
    L += ["", "Правило: (24) против B0 (≥ 0,5 %, ≥ 3 лет из 5, p < 0,10) + лучше CL + p по перестановкам < 0,10 + для G1 лучше V2. М17 dev по годам даты прогноза (B0 — первая строка):", "",
          "| вариант | " + " | ".join(str(c) for c in y.columns) + " |", "|---|" + "---|" * len(y.columns),
          "| B0 | " + " | ".join(f4(x) for x in yr[yr["variant"] == "CL"].sort_values("year")["M17_B0"]) + " |"]
    L += [f"| {n} | " + " | ".join(f4(x) for x in row) + " |" for n, row in y.iterrows()]
    L += ["", "Сумма наклонов регрессии по шагам (B0 — свободная оценка; для A1, A2, CL регрессия B0):", ""] + _slopes(co)
    L += ["", f"Реализаций контроля CU на вариант: {dr.groupby('variant').size().iloc[0]}. Full — только для принятых; цель 0,900 в выборе не участвует.", ""]
    return "\n".join(L)


def full_text() -> str:
    v, yr, tk = _read("full_variants.csv", "full_years.csv", "full_tick.csv")
    cl = v[v["variant"] == "CL"].iloc[0]
    L = ["# C8_FULL — T1 цикл 8, h = 22 (full, просмотр принятых на dev)", "", NOTE.format(c=S.card_sha()[:12], k=S.code_sha()[:12]).replace("dev, t⁺ ≤ 31.12.2021", "full 2017–2025"), "",
         f"Full — оценка принятых вариантов, не функция выбора (толкования (70), (71)); число — «просмотр». Цель М17 full ≤ {S.GOAL:.3f}, FINAL (КЛ0) {S.FINAL_FULL:.4f}.", "",
         "| вариант | М17 full | против FINAL, % | против цели 0,900 | вклад уровня (B0 → CL), % | вклад модели (CL → вариант), % | М17 без 2022 | B0 без 2022 | бумаг лучше B0 |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in v[v["variant"] != "CL"].iterrows():
        better = int((tk[tk["variant"] == r["variant"]]["qlike"] < tk[tk["variant"] == r["variant"]]["qlike_B0"]).sum())
        L.append(f"| {r['variant']} | {f4(r['M17'])} | {f2(r['rel_pct'])} | {'достигнута' if r['M17'] <= S.GOAL else 'не достигнута'} ({f4(r['M17'] - S.GOAL)}) | "
                 f"{f2((1 - cl['M17'] / r['M17_KL0']) * 100)} | {f2((1 - r['M17'] / cl['M17']) * 100)} | {f4(r['M17_no2022'])} | {f4(r['M17_B0_no2022'])} | {better} из 17 |")
    L += ["", f"CL (только уровень, КЛ3): М17 full {f4(cl['M17'])}; B0 {f4(cl['M17_KL0'])}. «Цель достигнута» засчитывается только по толкованию (29) (независимая проверка).", "",
          "М17 full по годам (по году даты прогноза):", ""]
    y = yr.pivot(index="variant", columns="year", values="M17")
    L += ["| вариант | " + " | ".join(str(c) for c in y.columns) + " |", "|---|" + "---|" * len(y.columns),
          "| B0 | " + " | ".join(f4(x) for x in yr[yr["variant"] == "CL"].sort_values("year")["M17_B0"]) + " |"]
    L += [f"| {n} | " + " | ".join(f4(x) for x in row) + " |" for n, row in y.iterrows()] + [""]
    return "\n".join(L)


def outputs() -> dict:
    out = {S.DOCS / "C8_DEV.md": dev_text()}
    if (S.DOCS / "full_variants.csv").exists():
        out[S.DOCS / "C8_FULL.md"] = full_text()
    return out


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    out = outputs()
    if argv == ["--write"]:
        for f, t in out.items():
            f.write_text(t, encoding="utf-8")
        return 0
    ok = all(f.exists() and f.read_text(encoding="utf-8") == t for f, t in out.items())
    print("OK" if ok else "РАСХОЖДЕНИЕ отчёта C8 с таблицами")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
