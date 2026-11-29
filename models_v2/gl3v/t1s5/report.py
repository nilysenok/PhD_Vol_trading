"""Генератор отчётов листа T1S5 из таблиц каталога (`--write`; `--check` — сверка с файлами, ничего не пишет; живых данных реестра, FIX и кода не читает: входы — `inputs.json`,
`decision.json`, `spec_refs.json`, csv). python3 -W ignore -m models_v2.gl3v.t1s5.report --write | --check. Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.kal import render
from . import spec as S, specdoc as SD

f4, f2 = render._f, (lambda x: render._f(x, 2))
YN = lambda b: "да" if b else "нет"  # noqa: E731
EXHAUSTED = "HAR-J h1: упрощение исчерпано на версии Cj-R1 (6 параметров)"
CLOSED = [("дневной член (Ad / Dd)", "5,32 / 6,12", "7,42 / 8,11", "нужен", "S3"), ("недельный член (Aw / S3)", "2,55 / 2,85", "3,51 / 3,79", "нужен", "S3"),
          ("месячный член (Am / F1)", "0,61 / 1,05–1,07", "1,37 / 1,97–2,00", "нужен", "S3, S4"), ("калибровка → КЛ0 (C1)", "8,26–8,31", "10,97–11,03", "нужна", "S3, S4"),
          ("переобучение раз в 4 года (R2)", "0,52–0,53", "1,69–1,70", "не проходит (б)", "S4"), ("17 свободных членов → один (Bp)", "0,24", "0,90", "принято, уже в Cj", "S3"),
          ("блок из пяти скачков → ln J_t", "0,27", "0,90", "принято, уже в Cj", "S3"), ("скачок целиком", "—", "—", "запрещено: HAR-RV — только контроль (Ж-317 п. 2)", "(101)")]
OUTS = ("S5_DEV.md", "S5_FULL.md", "SPEC_MIN.md")


def load() -> dict:
    rd = lambda n: json.loads((S.DOCS / n).read_text(encoding="utf-8"))  # noqa: E731
    full = (S.DOCS / "s5_full_rows.csv").exists()
    csv = lambda n: pd.read_csv(S.DOCS / n)  # noqa: E731
    return {"dec": rd("decision.json"), "inp": rd("inputs.json"), "var": csv("s5_dev_variants.csv"), "dy": csv("s5_dev_years.csv"), "dt": csv("s5_dev_ticks.csv"),
            "fr": csv("s5_full_rows.csv") if full else pd.DataFrame(columns=["cand"]), "fy": csv("s5_full_years.csv") if full else None, "ft": csv("s5_full_ticks.csv") if full else None}


def what(name: str) -> str:
    if name in S.WHAT:
        return S.WHAT[name]
    return "сочетание: " + "; ".join(S.WHAT[c] for c in S.comps_of(name))


def spec_of(name: str) -> S.Spec:
    return S.BASE if name == "R1" else S.build(S.comps_of(name))


def kl(x: str) -> str:
    return x.replace("KL", "КЛ")


def verdict(D: dict) -> list:
    rec = D["recommended"]
    steps = {s["cand"]: s for s in D["steps"]}
    if rec["exhausted"]:
        out = [f"**{EXHAUSTED}.** Доводы по каждому проверенному элементу:", ""]
        out += [f"- {s['cand']} ({what(s['cand'])}): потеря {f2(s['loss_pct'])} %, граница {f2(s['upper90_pct'])} %, (а) {YN(s['cond_a'])}, (б) {YN(s['cond_b'])} — не принято." for s in D["steps"] if s["cand"] != "R1"]
        return out + ["- Закрытые ранее элементы (S3, S4) — таблица в разд. 6; скачок убирать нельзя (Ж-317 п. 2).", ""]
    r1 = steps["R1"]
    out = [f"- Рекомендована **{rec['id']}** ({what(rec['cand'])}): {rec['params']} параметров, признаков {rec['slopes']}, компонентов {rec['components']}, переобучений {rec['refits']}; "
           f"потеря {f2(rec['loss_pct'])} %, граница {f2(rec['upper90_pct'])} % против точной (FINAL + КЛ1); R1 (S4): {f2(r1['loss_pct'])} % / {f2(r1['upper90_pct'])} %.",
           "- Принятые по (42): " + ", ".join(f"{s['cand']} ({f2(s['loss_pct'])} / {f2(s['upper90_pct'])})" for s in D["steps"] if s["passed"] and s["cand"] != "R1") + "; не приняты: "
           + (", ".join(f"{s['cand']} ({f2(s['loss_pct'])} / {f2(s['upper90_pct'])})" for s in D["steps"] if not s["passed"]) or "нет") + ".",
           f"- Почему не проще: следующие шаги вниз проверены и закрыты (разд. 6; R3 — {f2(steps['R3']['loss_pct'])} / {f2(steps['R3']['upper90_pct'])}). Почему не сложнее: R1 + КЛ1 и отдельные K1, E1 проходят, но "
           f"рекомендованная имеет меньше параметров ({rec['params']} против {r1['params']}) и компонентов ({rec['components']} против {r1['components']}) при потере {f2(rec['loss_pct'])} % (порог 0,5 %) и границе {f2(rec['upper90_pct'])} % (порог 1,0 %). "
           "Запас до границы мал; выбор между R1 и рекомендованной — по простоте описания (43), решение о выпуске — интегратор.", ""]
    return out


def dev_table(D: dict, ex: dict) -> list:
    out = [f"Точная (FINAL + КЛ1): 26 параметров, 8 признаков; М17 dev {f4(ex['m17_dev'])}, full {f4(ex['m17_full'])}; цель {ex['goal']:.3f}. Все версии содержат скачок $\\ln J_{{i,t}}$.", "",
           "| версия | что | скачок | признаков | параметров | компонентов | переобучений | КЛ (24) | М17 dev | потеря, % | граница, % | (а) ≤ 0,5 % | (б) ≤ 1,0 % | принята | лет лучше из 5 | бумаг лучше из 17 | против R1: потеря / граница, % |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {s['id']} | {what(s['cand'])} | да | {s['slopes']} | {s['params']} | {s['components']} | {s['refits']} | {kl(s['selected_kl'])} | {f4(s['m17_simple'])} | {f2(s['loss_pct'])} | {f2(s['upper90_pct'])} | "
            f"{YN(s['cond_a'])} | {YN(s['cond_b'])} | {YN(s['passed'])} | {s['years_ok']} | {s['tickers_ok']} | {f2(s['r1_loss_pct'])} / {f2(s['r1_upper90_pct'])} |" for s in D["steps"]]
    return out + [""]


def formulas(D: dict) -> list:
    out = []
    for s in D["steps"]:
        sp = spec_of(s["cand"])
        out += [f"### {s['id']}", "", SD.equation(sp), "", SD.forecast(sp, s["selected_kl"]), "",
                f"Признаков {S.n_slopes(sp)} (+ скачок входит), параметров {s['params']}: {S.n_slopes(sp)} наклонов + 1 свободный член" + (" + σ̂²" if sp.sig else "") + (" + 1 калибровка" if s["selected_kl"] != "KL0" else "")
                + f"; переобучение {SD.refit_text(sp.k)}.", ""]
    return out


def dev_md(T: dict) -> str:
    D, inp = T["dec"]["h1"], T["inp"]
    out = ["# T1S5: упрощение HAR-J h = 1 сверх S4 — dev", "",
           f"Статус: **исследовательский результат, разработка (dev, t⁺ ≤ 31.12.2021, шкала О, М17); окно 2022–2025 просмотрено в прежних циклах (70)**. Карточка `RAZBOR_9/LIST_HJ1.md` sha {inp['card_sha'][:12]}, B = 2000, seed 2811. "
           "Числа — из `decision.json`, `s5_dev_*.csv`, `inputs.json`. Ряд R1 — из S4 (читается, не пересчитывался).", "", "## 0. Итог", ""]
    out += verdict(D)
    out += ["## 1. Версии: решение (42) на dev против точной (FINAL + КЛ1)", ""] + dev_table(D, inp["exact_h1"])
    out += ["## 2. Математическая запись версий (для диссертации)", ""] + formulas(D)
    out += ["## 3. Контроли и положение K1", "", "| ряд | М17 dev | потеря против точной, % | граница, % |", "|---|---|---|---|"]
    out += [f"| {p['cand']} | {f4(p['m17_simple'])} | {f2(p['loss_pct'])} | {f2(p['upper90_pct'])} |" for p in D["positions"]]
    out += [f"| {c['cand']} — **контроль, не замена**: HAR-RV (без скачка), {c['params']} параметров | {f4(c['m17_simple'])} | {f2(c['loss_pct'])} | {f2(c['upper90_pct'])} |" for c in D["controls"]]
    out += ["", "Положение K1 показывается без порога: K1 лежит между R1 + КЛ0 и R1 + КЛ1. "
            f"Справочно: выбор КЛ по (24) поверх K1 даёт {kl(D['k1_diag'][0])}, М17 dev {f4(D['k1_diag'][1])} — внешний слой не нужен.", "", "## 4. Устойчивость: годы dev и бумаги", "",
            "М17 по годам dev (точная — FINAL + КЛ1):", "", "| год | точная | " + " | ".join(s["cand"] for s in D["steps"] if s["cand"] != "R1") + " |", "|---|---|" + "---|" * (len(D["steps"]) - 1)]
    p = T["dy"].pivot(index="year", columns="cand", values="m17")
    ex = T["dy"].drop_duplicates("year").set_index("year")["m17_exact"]
    out += [f"| {y} | {f4(ex[y])} | " + " | ".join(f4(p.loc[y, s["cand"]]) for s in D["steps"] if s["cand"] != "R1") + " |" for y in p.index]
    out += ["", "QLIKE по бумагам dev (точная — FINAL + КЛ1):", "", "| бумага | точная | " + " | ".join(s["cand"] for s in D["steps"] if s["cand"] != "R1") + " |", "|---|---|" + "---|" * (len(D["steps"]) - 1)]
    p = T["dt"].pivot(index="ticker", columns="cand", values="qlike")
    ex = T["dt"].drop_duplicates("ticker").set_index("ticker")["qlike_exact"]
    out += [f"| {t} | {f4(ex[t])} | " + " | ".join(f4(p.loc[t, s["cand"]]) for s in D["steps"] if s["cand"] != "R1") + " |" for t in p.index]
    out += ["", "## 5. Выбор калибровки на своём ряде (правило (24), (37)); K1-diag — справочно", "", "| кандидат | КЛ | М17 dev | М17 dev КЛ0 | снижение, % | лет лучше из 5 | DM p | принята по (24) | выбрана |", "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r.cand} | {kl(r.variant)} | {f4(r.M17)} | {f4(r.M17_KL0)} | {f2(r.rel_pct)} | {r.years_better} | {f4(r.dm_p1, 3)} | {YN(r.accepted)} | {YN(r.selected)} |" for r in T["var"].itertuples()]
    out += ["", "## 6. Что уже проверено и закрыто (из `LIST_HJ1.md` разд. 0; источники — S2, S3, S4)", "", "| элемент | потеря, % | граница, % | итог | где |", "|---|---|---|---|---|"]
    out += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in CLOSED]
    return "\n".join(out + ["", "## 7. Оговорки", "",
            "- Решение по (б) зависит от seed бутстрапа (2811, объявлен до счёта); порогов после просмотра не добавлялось. «Лет лучше» и «бумаг лучше» — описание устойчивости, не критерий.",
            "- Число компонентов — по карточке: модель + слой КЛ (в S4 считалось иначе, с учётом членов модели). Запаса до цели допустимой потерей не считали (Ж-316 п. 4).",
            "- Время обучения и прогноза не мерилось. Независимая проверка не проводилась. В FIX ничего не выпускалось.", ""])


def full_md(T: dict) -> str:
    fr, inp, D = T["fr"], T["inp"], T["dec"]["h1"]
    r1 = inp["r1_full"]
    out = ["# T1S5: упрощение HAR-J h = 1 — full принятых", "", "Статус: **просмотр (потолок), на выбор не влияет (70); в диссертацию без решения владельца не идёт; независимая проверка не проводилась.** Числа — из `s5_full_*.csv`, `inputs.json`.", "",
           "| версия | что | КЛ | М17 full | точная | разность, % (> 0 — версия лучше) | цель | DM p (односторонний) | лет не хуже точной | бумаг не хуже |", "|---|---|---|---|---|---|---|---|---|---|",
           f"| T1S4.h1.R1 | {S.WHAT['R1']} | КЛ1 | {f4(r1['m17_full'])} | {f4(r1['m17_exact_full'])} | {f2(r1['rel_pct'])} | {'достигнута' if r1['goal_met'] else 'не достигнута'} | {f4(r1['dm_p1'], 3)} | {int(r1['years_ok'])} из {int(r1['n_years'])} | {int(r1['tickers_ok'])} из {int(r1['n_tickers'])} |"]
    out += [f"| {S.series_id(r.cand)} | {what(r.cand)} | {kl(r.kl)} | {f4(r.m17_full)} | {f4(r.m17_exact_full)} | {f2(r.rel_pct)} | {'достигнута' if r.goal_met else 'не достигнута'} | {f4(r.dm_p1, 3)} | "
            f"{int(r.years_ok)} из {int(r.n_years)} | {int(r.tickers_ok)} из {int(r.n_tickers)} |" for r in fr.itertuples()]
    for tag, f, key, col in (("годам (М17)", T["fy"], "year", "m17"), ("бумагам (QLIKE)", T["ft"], "ticker", "qlike")):
        p = f.pivot(index=key, columns="cand", values=col)
        ex = f.drop_duplicates(key).set_index(key)[f"{col}_exact"]
        out += ["", f"### по {tag}", "", f"| {key} | точная | " + " | ".join(p.columns) + " |", "|---|---|" + "---|" * len(p.columns)]
        out += [f"| {i} | {f4(ex[i])} | " + " | ".join(f4(p.loc[i, c]) for c in p.columns) + " |" for i in p.index]
    return "\n".join(out + ["", f"Принятые на dev: {', '.join(s['cand'] for s in D['steps'] if s['passed'] and s['cand'] != 'R1') or 'нет'}.", ""])


def build() -> dict:
    T = load()
    out = {"S5_DEV.md": dev_md(T), "SPEC_MIN.md": SD.spec_md(T)}
    if len(T["fr"]):
        out["S5_FULL.md"] = full_md(T)
    return out


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("usage: report --write | --check", file=sys.stderr)
        return 2
    if argv[0] == "--write":
        SD.write_refs()
    T = build()
    if argv[0] == "--write":
        for n, t in T.items():
            (S.DOCS / n).write_text(t, encoding="utf-8")
        print("записано:", *T)
        return 0
    bad = [n for n in OUTS if (n in T) != (S.DOCS / n).exists() or (n in T and (S.DOCS / n).read_text(encoding="utf-8") != T[n])]
    print("OK: отчёты совпадают с пересчётом" if not bad else f"ОТКАЗ: расходятся {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
