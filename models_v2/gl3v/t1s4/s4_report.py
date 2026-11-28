"""Генератор отчётов листа T1S4 из таблиц каталога (`--write`; `--check` — сверка с файлами, ничего не пишет; живых реестра, FIX и кода не читает: входы — `inputs.json`, `decision.json`,
`spec_refs.json`, csv). python3 -W ignore -m models_v2.gl3v.t1s4.s4_report --write | --check. Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.kal import render
from . import s4_spec as S, s4_specdoc as SD

f4, f2 = render._f, (lambda x: render._f(x, 2))
YN = lambda b: "да" if b else "нет"  # noqa: E731
OUTS = ("S4_DEV.md", "S4_FULL.md", "SPEC_MIN.md")
BASE_WHAT = {1: "база (классическая HAR-J, ABD 2007): d, w, m, ln J_t, общий свободный член", 5: "база: d, w, m, ln J_t, свой свободный член бумаги («FINAL с одним скачком вместо пяти»)"}


def load() -> dict:
    rd = lambda n: json.loads((S.DOCS / n).read_text(encoding="utf-8"))  # noqa: E731
    return {"dec": rd("decision.json"), "inp": rd("inputs.json"), "var": pd.read_csv(S.DOCS / "s4_dev_variants.csv"), "fr": pd.read_csv(S.DOCS / "s4_full_rows.csv"),
            "fy": pd.read_csv(S.DOCS / "s4_full_years.csv"), "ft": pd.read_csv(S.DOCS / "s4_full_ticks.csv")}


def what(h: int, name: str) -> str:
    if name == S.BASE_NAME[h]:
        return BASE_WHAT[h]
    if name in S.WHAT:
        return S.WHAT[name]
    return "сочетание: " + "; ".join(S.WHAT[c] for c in S.comps_of(h, name))


def kl(x: str) -> str:
    return x.replace("KL", "КЛ")


def dev_table(h: int, D: dict, ex: dict) -> list:
    out = [f"### h = {h}", "", f"Точная (FINAL + КЛ1): 26 параметров, 8 признаков, скачки: да; М17 dev {f4(ex['m17_dev'])}, full {f4(ex['m17_full'])}; цель {ex['goal']:.3f}.", "",
           "| версия | что | скачки | параметров | признаков | свободный член | переобучений | КЛ (24) | М17 dev | потеря, % | граница, % | (а) ≤ 0,5 % | (б) ≤ 1,0 % | принята | лет лучше из 5 | бумаг лучше из 17 | потеря против HAR-RV, % |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {s['cand']} | {what(h, s['cand'])} | {YN(s['jump'])} | {s['params']} | {s['slopes']} | {'свой' if s['het'] == 'fe' else 'общий'} | {s['refits']} | {kl(s['selected_kl'])} | {f4(s['m17_simple'])} | "
            f"{f2(s['loss_pct'])} | {f2(s['upper90_pct'])} | {YN(s['cond_a'])} | {YN(s['cond_b'])} | {YN(s['passed'])} | {s['years_ok']} | {s['tickers_ok']} | {f2(s['loss_vs_harrv_pct'])} |" for s in D["steps"]]
    out += [f"| {c['cand']} | **контроль, не замена**: HAR-RV (без скачков) | нет | {c['params']} | 3 | {'свой' if c['params'] == 21 else 'общий'} | — | КЛ1 | {f4(c['m17_simple'])} | "
            f"{f2(c['loss_pct'])} | {f2(c['upper90_pct'])} | {YN(c['cond_a'])} | {YN(c['cond_b'])} | {YN(c['passed'])} | — | — | — |" for c in D["controls"]]
    return out + [""]


def dev_md(T: dict) -> str:
    inp, out = T["inp"], ["# T1S4: простая HAR-J со скачками, h = 1 и h = 5 — dev", "",
                          f"Статус: **исследовательский результат, разработка (dev, t⁺ ≤ 31.12.2021, шкала О, М17); окно 2022–2025 просмотрено в прежних циклах (70)**. Карточка `S4_CARD.md` sha {S.card_sha()[:12]}, B = 2000, seed 2811. "
                          "Числа — из `decision.json`, `s4_dev_variants.csv`, `inputs.json`. Ряд Cj на h1 — из S3 (не пересчитывался).", "", "## 0. Итог", ""]
    for h in S.HS:
        D = T["dec"][f"h{h}"]
        rec, c = D["recommended"], next(c for c in D["controls"] if c["cand"] == S.CONTROL_MAIN[h])
        if rec.get("exact"):
            out.append(f"- h = {h}: ни одна версия со скачками не прошла (42); остаётся точная `{rec['cand']}`.")
            continue
        out.append(f"- h = {h}: рекомендована (простая и рекомендованная HAR-J со скачками) **{rec['cand']}**, {rec['params']} параметров, скачки: да, переобучений {rec['refits']}; "
                   f"потеря {f2(rec['loss_pct'])} %, граница {f2(rec['upper90_pct'])} % против точной; HAR-RV (контроль, `{c['cand']}`) — потеря {f2(c['loss_pct'])} %, граница {f2(c['upper90_pct'])} %.")
    out += ["- Вклад скачка: потеря версии со скачком против HAR-RV (последняя графа таблиц) близка к нулю; HAR-RV остаётся только строкой «контроль, не замена».", "",
            "## 1. Версии: решение (42) на dev против точной (FINAL + КЛ1)", ""]
    for h in S.HS:
        out += dev_table(h, T["dec"][f"h{h}"], inp[f"exact_h{h}"])
    out += ["## 2. Выбор калибровки на кандидате (правило (24), собственный ряд, (37))", "", "| h | кандидат | КЛ | М17 dev | М17 dev КЛ0 | снижение, % | лет лучше из 5 | DM p | принята по (24) | выбрана |", "|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r.h} | {r.cand} | {kl(r.variant)} | {f4(r.M17)} | {f4(r.M17_KL0)} | {f2(r.rel_pct)} | {r.years_better} | {f4(r.dm_p1, 3)} | {YN(r.accepted)} | {YN(r.selected)} |" for r in T["var"].itertuples()]
    out += ["", "## 3. Роли HAR-J в FIX h22", "", "Счёта нет: все роли HAR-J на h22 — `T1-FULL-FINAL` (блок скачков из 5 столбцов).", "", "| версия | роли | скачки |", "|---|---|---|"]
    out += [f"| {r['series_id']} | {', '.join(r['roles'])} | {YN(r['jump'])} |" for r in inp["h22_roles"]]
    return "\n".join(out + ["", "## 4. Оговорки", "",
            "- Решение по (б) зависит от seed бутстрапа (2811, объявлен до счёта); порогов после просмотра не добавлялось. «Лет лучше» и «бумаг лучше» — описание устойчивости, не критерий.",
            "- Один скачок — ln J_t (как в Cj); остальные четыре столбца блока не проверялись отдельно на h5 (карточка, разд. 0 п. 4); на h1 они по отдельности не нужны (S3).",
            "- Графа «потеря против HAR-RV» — против `T1S.S1` на h1 (общий свободный член, переобучение раз в год) и `T1-U5-K6x0` на h5; < 0 — версия со скачком лучше. Сравнение с HAR-RV того же вида — в `SPEC_MIN.md`.",
            "- Время обучения и прогноза не мерилось (карточка, разд. 4). Независимая проверка не проводилась.", ""])


def full_md(T: dict) -> str:
    fr, inp = T["fr"], T["inp"]
    out = ["# T1S4: простая HAR-J со скачками — full принятых", "",
           "Статус: **просмотр (потолок), на выбор не влияет (70); в диссертацию без решения владельца не идёт; независимая проверка не проводилась.** Числа — из `s4_full_*.csv`, `decision.json`, `inputs.json`.", "",
           "| h | версия | что | КЛ | М17 full | точная | разность, % (> 0 — версия лучше) | цель | односторонний DM p | лет не хуже точной | бумаг не хуже |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r.h} | {r.cand} | {what(r.h, r.cand)} | {kl(r.kl)} | {f4(r.m17_full)} | {f4(r.m17_exact_full)} | {f2(r.rel_pct)} | {'достигнута' if r.goal_met else 'не достигнута'} | {f4(r.dm_p1, 3)} | "
            f"{int(r.years_ok)} из {int(r.n_years)} | {int(r.tickers_ok)} из {int(r.n_tickers)} |" for r in fr.itertuples()]
    out += [f"| {h} | {c['cand']} | **контроль, не замена**: HAR-RV | КЛ1 | {f4(c['m17_full'])} | {f4(inp[f'exact_h{h}']['m17_full'])} | — | — | — | — | — |" for h in S.HS for c in T["dec"][f"h{h}"]["controls"]]
    for h in S.HS:
        for tag, f, key, col in (("годам (М17)", T["fy"], "year", "m17"), ("бумагам (QLIKE)", T["ft"], "ticker", "qlike")):
            f = f[f["h"] == h]
            p = f.pivot(index=key, columns="cand", values=col)
            ex = f.drop_duplicates(key).set_index(key)[f"{col}_exact"]
            out += ["", f"### h = {h}, по {tag}", "", f"| {key} | точная | " + " | ".join(p.columns) + " |", "|---|---|" + "---|" * len(p.columns)]
            out += [f"| {i} | {f4(ex[i])} | " + " | ".join(f4(p.loc[i, c]) for c in p.columns) + " |" for i in p.index]
    return "\n".join(out + [""])


def build() -> dict:
    T = load()
    return {"S4_DEV.md": dev_md(T), "S4_FULL.md": full_md(T), "SPEC_MIN.md": SD.spec_md(T)}


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("usage: s4_report --write | --check", file=sys.stderr)
        return 2
    if argv[0] == "--write":
        SD.write_refs()
    T = build()
    if argv[0] == "--write":
        for n, t in T.items():
            (S.DOCS / n).write_text(t, encoding="utf-8")
        print("записано:", *T)
        return 0
    bad = [n for n, t in T.items() if not (S.DOCS / n).exists() or (S.DOCS / n).read_text(encoding="utf-8") != t]
    print("OK: отчёты совпадают с пересчётом" if not bad else f"ОТКАЗ: расходятся {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
