"""Генератор отчётов листа T1S7 из таблиц каталога (`--write`; `--check` — сверка с файлами, ничего не пишет; живых данных реестра, FIX и кода расчёта не читает: входы — `inputs.json`,
`decision.json`, `spec_refs.json`, csv; sha кода — из снимка `decision.json`, класс № 230 а). python3 -W ignore -m models_v2.gl3v.t1s7.report --write | --check.
Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.kal import render

from . import spec as S, specdoc as SD

f4, f2 = render._f, (lambda x: render._f(x, 2))
YN = lambda b: "да" if bool(b) else "нет"  # noqa: E731
OUTS = ("S7_DEV.md", "S7_FULL.md", "SPEC_MIN.md")
CONTROL_NOTE = "контроль, не замена"
EXHAUSTED = "упрощение исчерпано на действующей рекомендованной версии (ни одна из непроверенных ступеней не прошла обе базы (42))"


def load() -> dict:
    rd = lambda n: json.loads((S.DOCS / n).read_text(encoding="utf-8"))  # noqa: E731
    csv = lambda n: pd.read_csv(S.DOCS / n)  # noqa: E731
    return {"dec": rd("decision.json"), "inp": rd("inputs.json"), "var": csv("s7_dev_variants.csv"), "dy": csv("s7_dev_years.csv"), "dt": csv("s7_dev_ticks.csv"),
            "fr": csv("s7_full_rows.csv"), "fy": csv("s7_full_years.csv"), "ft": csv("s7_full_ticks.csv")}


def what(name: str) -> str:
    if name == "BASE":
        return "действующая рекомендованная (до листа)"
    if name in S.WHAT:
        return S.WHAT[name]
    return "сочетание: " + "; ".join(S.WHAT[c] for c in S.comps_of(name))


def kl(x: str) -> str:
    return x.replace("KL", "КЛ")


def verdict(D: dict, h: int) -> list:
    rec, steps = D["recommended"], [s for s in D["steps"]]
    ctrl = D["controls"][0]
    acc = [s for s in steps if s["accepted"]]
    out = []
    if rec["exhausted"]:
        out += [f"- **h = {h}: {EXHAUSTED}: {rec['id']}, {rec['params']} параметров.** Доводы по каждой проверенной ступени:"]
        out += [f"  - {s['cand']} ({what(s['cand'])}): против точной потеря {f2(s['loss_pct'])} %, граница {f2(s['upper90_pct'])} % ((а) {YN(s['cond_a'])}, (б) {YN(s['cond_b'])}); "
                f"против рекомендованной {f2(s['r_loss_pct'])} % / {f2(s['r_upper90_pct'])} % ((а) {YN(s['r_cond_a'])}, (б) {YN(s['r_cond_b'])}) — не принята." for s in steps]
    else:
        out += [f"- **h = {h}: рекомендована {rec['id']}** ({what(rec['cand'])}): {rec['params']} параметров, признаков {rec['slopes']}, гиперпараметров {rec['hyper']}, компонентов {rec['components']}, "
                f"переобучений {rec['refits']}; против точной потеря {f2(rec['loss_pct'])} %, граница {f2(rec['upper90_pct'])} %; против прежней рекомендованной {f2(rec['r_loss_pct'])} % / {f2(rec['r_upper90_pct'])} %.",
                "  - Принятые по (42) против обеих баз: " + ", ".join(f"{s['cand']} ({f2(s['loss_pct'])} / {f2(s['upper90_pct'])})" for s in acc) + "; не приняты: "
                + (", ".join(f"{s['cand']} ({f2(s['loss_pct'])} / {f2(s['upper90_pct'])})" for s in steps if not s["accepted"]) or "нет") + ".",
                "  - Выбор среди принятых — по (43): параметры → компоненты → гиперпараметры → М17 dev. Прежняя рекомендованная сохранена отдельно как сильнейшая версия."]
    out += [f"  - Контроль HAR-RV (без ln J) — {CONTROL_NOTE}: М17 dev {f4(ctrl['m17_simple'])} против {f4(D['base']['m17_simple'])} у основы; в рекомендацию не входит (Ж-317 п. 2, (101)).", ""]
    return out


def dev_table(D: dict, ex: dict, h: int) -> list:
    out = [f"Точная (FINAL + КЛ1): 26 параметров, 8 признаков; М17 dev {f4(ex['m17_dev'])}, full {f4(ex['m17_full'])}; цель {ex['goal']:.3f}. Все версии, кроме контроля, содержат скачок $\\ln J_{{i,t}}$. "
           "Принята — условия (а) потеря ≤ 0,5 % и (б) граница ≤ 1,0 % выполнены против обеих баз.", "",
           "| версия | что | скачок | признаков | параметров | гиперпараметров | компонентов | переобучений | КЛ (24) | М17 dev | потеря, % | граница, % | (а) | (б) | против рек.: потеря | граница | (а) | (б) "
           "| принята | лет лучше из 5 (точная / рек.) | бумаг лучше из 17 (точная / рек.) |", "|" + "---|" * 21]
    for s in [D["base"]] + D["steps"] + D["controls"]:
        mark = f" — {CONTROL_NOTE}" if s["role"] == "control" else ""
        out.append(f"| {s['id']}{mark} | {what(s['cand'])} | {YN(s['jump'])} | {s['slopes']} | {s['params']} | {s['hyper']} | {s['components']} | {s['refits']} | {kl(s['selected_kl'])} | {f4(s['m17_simple'])} | "
                   f"{f2(s['loss_pct'])} | {f2(s['upper90_pct'])} | {YN(s['cond_a'])} | {YN(s['cond_b'])} | {f2(s['r_loss_pct'])} | {f2(s['r_upper90_pct'])} | {YN(s['r_cond_a'])} | {YN(s['r_cond_b'])} | "
                   f"{'основа' if s['role'] == 'base' else YN(s['accepted'])} | {s['years_ok']} / {s['r_years_ok']} | {s['tickers_ok']} / {s['r_tickers_ok']} |")
    return out + [""]


def formulas(D: dict, h: int) -> list:
    out = []
    for s in D["steps"] + D["controls"]:
        sp = SD.spec_of(s["cand"], h)
        out += [f"#### {s['id']}" + (f" — {CONTROL_NOTE}" if s["role"] == "control" else ""), "", SD.equation(sp), "", SD.forecast(sp, s["selected_kl"]), ""]
        if SD.notes(sp):
            out += [SD.notes(sp), ""]
        out += [f"Признаков {s['slopes']}, параметров {s['params']}: {s['slopes']} наклонов + {s['intercepts']} свободных членов" + (" + σ̂²" if sp.sig else "") + (" + 1 калибровка" if s["selected_kl"] != "KL0" else "")
                + f"; переобучение {SD.refit_text(sp.k)}.", ""]
    return out


def stab_tables(T: dict, D: dict, h: int) -> list:
    cands = ["BASE"] + [s["cand"] for s in D["steps"]] + [s["cand"] for s in D["controls"]]
    out = []
    for tag, f, key, col in (("годам dev (М17)", T["dy"], "year", "m17"), ("бумагам dev (QLIKE)", T["dt"], "ticker", "qlike")):
        g = f[f["h"] == h]
        p = g.pivot(index=key, columns="cand", values=col)
        ex = g.drop_duplicates(key).set_index(key)[f"{col}_exact"]
        out += [f"#### по {tag}: точная — FINAL + КЛ1, «до» — действующая рекомендованная", "", f"| {key} | точная | " + " | ".join(cands) + " |", "|---|---|" + "---|" * len(cands)]
        out += [f"| {i} | {f4(ex[i])} | " + " | ".join(f4(p.loc[i, c]) for c in cands) + " |" for i in p.index]
        out += [""]
    return out


def kl_table(T: dict, h: int) -> list:
    v = T["var"][T["var"]["h"] == h]
    if not len(v):
        return ["Калибровка уровня на h = 1 не выбиралась: у основы σ̂²/2 внутри модели (K1), слой КЛ не накладывается (толкование (24), (37)).", ""]
    out = ["| кандидат | КЛ | М17 dev | М17 dev КЛ0 | снижение, % | лет лучше из 5 | DM p | принята по (24) | выбрана |", "|---|---|---|---|---|---|---|---|---|"]
    return out + [f"| {r.cand}{' — ' + CONTROL_NOTE if r.cand == S.CONTROL else ''} | {kl(r.variant)} | {f4(r.M17)} | {f4(r.M17_KL0)} | {f2(r.rel_pct)} | {r.years_better} | {f4(r.dm_p1, 3)} | {YN(r.accepted)} | {YN(r.selected)} |" for r in v.itertuples()] + [""]


def dev_md(T: dict) -> str:
    dec, inp = T["dec"], T["inp"]
    out = ["# T1S7: дополнительное упрощение HAR-J h = 1 и h = 5 — dev", "",
           f"Статус: **исследовательский результат, разработка (dev, t⁺ ≤ 31.12.2021, шкала О, М17); окно 2022–2025 просмотрено в прежних циклах (70)**. Карточка `S7_CARD.md` sha {inp['card_sha'][:12]}, "
           f"код sha {dec['code_sha'][:12]} (из снимка расчёта), B = {dec['B']}, seed {dec['seed']}. Отложенная выборка (≥ 2026-03-02) не читалась. "
           "Числа — из `decision.json`, `s7_dev_*.csv`, `inputs.json`.", "",
           "Правило: ступень принята, если выполнены (а) потеря М17 dev ≤ 0,5 % и (б) верхняя граница 90 % блочного бутстрапа ≤ 1,0 % **и против точной (FINAL + КЛ1, (59)), и против действующей рекомендованной** "
           "(задание листа). Рекомендуется простейшая из принятых и основы по (43). Проверенное ранее (П1–П28) не повторялось — `S7_CARD.md`, разд. 1.", "", "## 0. Итог", ""]
    for h in S.HS:
        out += verdict(dec[f"h{h}"], h)
    for h in S.HS:
        D = dec[f"h{h}"]
        out += [f"## h = {h}", "", "### 1. Версии: решение (42) на dev", ""] + dev_table(D, inp["exact"][str(h)], h)
        out += ["### 2. Математическая запись версий (для диссертации)", ""] + formulas(D, h)
        out += ["### 3. Устойчивость: годы и бумаги dev", ""] + stab_tables(T, D, h)
        out += ["### 4. Выбор калибровки на своём ряде (правило (24), (37))", ""] + kl_table(T, h)
    return "\n".join(out + ["## Оговорки", "",
            "- Решение по (б) зависит от seed бутстрапа (объявлен до счёта); порогов после просмотра не добавлялось. «Лет лучше» и «бумаг лучше» — описание устойчивости, не критерий (87).",
            "- Число компонентов — по карточке: модель + слой КЛ. Запас до цели допустимой потерей не считали (Ж-316 п. 4). Время обучения и прогноза не мерилось.",
            "- Независимая проверка не проводилась; в FIX ничего не выпускалось; основы и их ряды не перезаписывались.", ""])


def full_md(T: dict) -> str:
    fr, inp, dec = T["fr"], T["inp"], T["dec"]
    out = ["# T1S7: упрощение HAR-J — full принятых", "", "Статус: **просмотр (потолок), на выбор не влияет (70), (71); в диссертацию без решения владельца не идёт; независимая проверка не проводилась.** "
           "Числа — из `s7_full_*.csv`, `inputs.json`, `decision.json`. Окно full — 2017–2025.", "",
           "| версия | что | КЛ | М17 full | точная | разность против точной, % (> 0 — версия лучше) | против прежней рекомендованной, % | цель | запас до цели | DM p (одностор., против точной) | "
           "лет не хуже точной (из 9) | бумаг не хуже точной (из 17) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in S.HS:
        b = inp["base_full"][str(h)]
        out.append(f"| {S.BASE_ID[h]} (до листа) | {what('BASE')} | {kl(b['kl'])} | {f4(b['m17_full'])} | {f4(b['m17_exact_full'])} | {f2(b['rel_pct'])} | — | {b['goal']:.3f} | {f4(b['goal'] - b['m17_full'])} | "
                   f"{f4(b['dm_p1'], 3)} | {int(b['years_ok'])} | {int(b['tickers_ok'])} |")
        out += [f"| {r.id} | {what(r.cand)} | {kl(r.kl)} | {f4(r.m17_full)} | {f4(r.m17_exact_full)} | {f2(r.rel_pct)} | {f2(r.rel_rec_pct)} | {r.goal:.3f} | {f4(r.goal - r.m17_full)} | {f4(r.dm_p1, 3)} | "
                f"{int(r.years_ok)} | {int(r.tickers_ok)} |" for r in fr[fr["h"] == h].itertuples()]
    for h in S.HS:
        names = [s["cand"] for s in dec[f"h{h}"]["steps"] if s["accepted"]]
        out += ["", f"### h = {h}: принятые на dev — {', '.join(names) or 'нет; full не считался'}"]
        if not names:
            continue
        for tag, f, key, col in (("годам (М17)", T["fy"], "year", "m17"), ("бумагам (QLIKE)", T["ft"], "ticker", "qlike")):
            g = f[f["h"] == h] if "h" in f.columns else f
            p = g.pivot(index=key, columns="cand", values=col)
            ex = g.drop_duplicates(key).set_index(key)[f"{col}_exact"]
            rc = g.drop_duplicates(key).set_index(key)[f"{col}_rec"]
            out += ["", f"#### по {tag}: точная и прежняя рекомендованная", "", f"| {key} | точная | до листа | " + " | ".join(p.columns) + " |", "|---|---|---|" + "---|" * len(p.columns)]
            out += [f"| {i} | {f4(ex[i])} | {f4(rc[i])} | " + " | ".join(f4(p.loc[i, c]) for c in p.columns) + " |" for i in p.index]
    return "\n".join(out + [""])


def build() -> dict:
    T = load()
    return {"S7_DEV.md": dev_md(T), "S7_FULL.md": full_md(T), "SPEC_MIN.md": SD.spec_md(T)}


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
    bad = [n for n in OUTS if not (S.DOCS / n).exists() or (S.DOCS / n).read_text(encoding="utf-8") != T[n]]
    print("OK: отчёты совпадают с пересчётом" if not bad else f"ОТКАЗ: расходятся {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
