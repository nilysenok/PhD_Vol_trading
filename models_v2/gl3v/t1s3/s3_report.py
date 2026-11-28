"""Генератор отчётов листа T1S3 из таблиц каталога (`--write`; `--check` — сверка с файлами, ничего не пишет, живых реестра, FIX и кода не читает; входы — `inputs.json`, `spec_refs.json`).
python3 -W ignore -m models_v2.gl3v.t1s3.s3_report --write | --check"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.kal import render
from . import s3_spec as S, s3_specdoc as SD

f4, f2 = render._f, (lambda x: render._f(x, 2))
YN = lambda b: "да" if b else "нет"  # noqa: E731
OUTS = ("S3_DEV.md", "S3_FULL.md", "S3_SLOZHNOST.csv", "SPEC_MIN.md")
JNAMES = ("Aj0", "Aj1", "Aj2", "Aj3", "Aj4")


def load() -> dict:
    rd = lambda n: json.loads((S.DOCS / n).read_text(encoding="utf-8"))  # noqa: E731
    return {"dec": rd("decision.json")["h1"], "tim": rd("timing.json"), "inp": rd("inputs.json"), "refs": rd("spec_refs.json"), "var": pd.read_csv(S.DOCS / "s3_dev_variants.csv"),
            "fr": pd.read_csv(S.DOCS / "s3_full_rows.csv"), "fy": pd.read_csv(S.DOCS / "s3_full_years.csv"), "ft": pd.read_csv(S.DOCS / "s3_full_ticks.csv")}


def what(name: str) -> str:
    return S.WHAT[name] if name in S.WHAT else "сочетание: " + "; ".join(S.WHAT[c] for c in S.comps_of(name))


def kl(x: str) -> str:
    return x.replace("KL", "КЛ")


def components(T: dict) -> list:
    """Таблица «компонент — вклад — граница — нужен ли»: вклад = потеря М17 dev без компонента против точной; нужен = без компонента (42) не выполнено. Закрытые строки — из `inputs.json`."""
    st = {s["cand"]: s for s in T["dec"]["steps"]}
    c, cl = T["dec"]["control"], {s["cand"]: s for s in T["inp"]["closed_s2"]}
    s3 = next(s for s in T["inp"]["closed_s"] if s["cand"] == "S3")
    rows = [("весь блок скачков (HAR-RV; контроль, не замена)", c["loss_pct"], c["upper90_pct"], c["passed"], "Ak, ряд FIX, против FINAL")]
    names = {"Aj0": "ln J_t", "Aj1": "ln J^ann_t", "Aj2": "ln J_{t−1}", "Aj3": "ln J_{t−5}", "Aj4": "ln J_{t−22}", "Ad": "дневной член ln RV_d", "Aw": "недельный член ln RV_w",
             "Am": "месячный член ln RV_m", "Bp": "17 свободных членов (→ один общий)"}
    rows += [(names[n], st[n]["loss_pct"], st[n]["upper90_pct"], st[n]["passed"], f"{n}, против FINAL") for n in names]
    rows += [("калибровка КЛ1 (→ КЛ0)", cl["C1"]["loss_pct"], cl["C1"]["upper90_pct"], cl["C1"]["passed"], "C1, S2 (от S1), закрыто"),
             ("переобучение раз в год (→ раз в 2 года)", cl["R1"]["loss_pct"], cl["R1"]["upper90_pct"], cl["R1"]["passed"], "R1, S2 (от S1), закрыто"),
             ("переобучение раз в год (→ раз в 4 года)", cl["R2"]["loss_pct"], cl["R2"]["upper90_pct"], cl["R2"]["passed"], "R2, S2 (от S1), закрыто"),
             ("месячный член на S1", cl["F1"]["loss_pct"], cl["F1"]["upper90_pct"], cl["F1"]["passed"], "F1, S2 (от S1), закрыто"),
             ("недельный член на S1", s3["loss_pct"], s3["upper90_pct"], s3["passed"], "S3, T1/S (от S1), закрыто"),
             ("дневной член на S1", st["Dd"]["loss_pct"], st["Dd"]["upper90_pct"], st["Dd"]["passed"], "Dd, против FINAL")]
    return rows


def dev_md(T: dict) -> str:
    D, rec, st = T["dec"], T["dec"]["recommended"], {s["cand"]: s for s in T["dec"]["steps"]}
    cj, z = st["Cj"], [s for s in D["steps"] if s["cand"].startswith("Z.")]
    out = ["# T1S3: HAR-J h = 1, систематическая абляция от сильнейшей версии — dev", "",
           f"Статус: **исследовательский результат, разработка (dev, t⁺ ≤ 31.12.2021, шкала О, М17); окно 2022–2025 просмотрено в прежних циклах (70)**. Карточка `S3_CARD.md` sha {S.card_sha()[:12]}, B = 2000, seed 2811. "
           "Числа — из `decision.json`, `s3_dev_variants.csv`, `inputs.json`.", "", "## 0. Итог", "",
           f"- Скачки: " + ("ни один из пяти столбцов по отдельности не нужен" if all(st[n]["passed"] for n in JNAMES) else "часть столбцов нужна") + " ("
           + ", ".join(f"{n} {f2(st[n]['loss_pct'])} %" for n in JNAMES) + f"); весь блок (контроль HAR-RV) — {f2(D['control']['loss_pct'])} %, граница {f2(D['control']['upper90_pct'])} %. "
           f"Классическая HAR-J `Cj` (d, w, m, один скачок, общий свободный член; 6 параметров): потеря против FINAL {f2(cj['loss_pct'])} %, против S1 {f2(cj['loss_vs_s1_pct'])} % (граница {f2(cj['upper90_vs_s1_pct'])} %); "
           f"(42) для S1 против Cj: потеря {f2(cj['s1_vs_cand']['loss_pct'])} %, граница {f2(cj['s1_vs_cand']['upper90_pct'])} % — {'скачок сверх S1 не нужен' if cj['s1_vs_cand']['passed'] else 'скачок нужен'}.",
           f"- Нужны компоненты: " + ", ".join(f"{n} ({f2(st[n]['loss_pct'])} %/{f2(st[n]['upper90_pct'])} %)" for n in ("Ad", "Aw", "Am") if not st[n]["passed"]) + "; не нужны: "
           + (", ".join(n for n in ("Ad", "Aw", "Am") if st[n]["passed"]) or "из d, w, m — ни один") + f". Общий свободный член вместо 17: потеря {f2(st['Bp']['loss_pct'])} %, граница {f2(st['Bp']['upper90_pct'])} % — {'принято' if st['Bp']['passed'] else 'не принято'}.",
           "- Сочетание: " + ("; ".join(f"`{s['cand']}`, {s['params']} параметров, потеря {f2(s['loss_pct'])} %, граница {f2(s['upper90_pct'])} % — {'принято' if s['passed'] else 'не принято'}; потеря против S1 {f2(s['loss_vs_s1_pct'])} %" + ("; ряд совпадает с S1 (потеря и граница против S1 равны 0)" if abs(s["loss_vs_s1_pct"]) + abs(s["upper90_vs_s1_pct"]) < 1e-9 else "") for s in z) or "не собиралось")
           + f".", f"- Рекомендована (минимально достаточная): **{rec['cand']}**, {rec['params']} параметров, переобучений {len(range(2017, 2026, rec['refit_k']))}; потеря {f2(rec['loss_pct'])} %, граница {f2(rec['upper90_pct'])} %.", "",
           "## 1. Кандидаты: решение (42) на dev против точной (FINAL + КЛ1) и справочно против S1", "",
           "| кандидат | что меняется | КЛ (24) | параметров | М17 dev | потеря, % | граница, % | (а) ≤ 0,5 % | (б) ≤ 1,0 % | принят | лет лучше точной из 5 | бумаг лучше из 17 | потеря против S1, % | граница против S1, % |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {s['cand']} | {what(s['cand'])} | {kl(s['selected_kl'])} | {s['params']} | {f4(s['m17_simple'])} | {f2(s['loss_pct'])} | {f2(s['upper90_pct'])} | {YN(s['cond_a'])} | {YN(s['cond_b'])} | {YN(s['passed'])} | "
            f"{s['years_ok']} | {s['tickers_ok']} | {f2(s['loss_vs_s1_pct'])} | {f2(s['upper90_vs_s1_pct'])} |" for s in D["steps"]]
    c = D["control"]
    out += [f"| Ak | контроль, не замена: HAR-RV (весь блок скачков), K6x0 из FIX | {kl(c['selected_kl'])} | {c['params']} | {f4(c['m17_simple'])} | {f2(c['loss_pct'])} | {f2(c['upper90_pct'])} | {YN(c['cond_a'])} | {YN(c['cond_b'])} | {YN(c['passed'])} | — | — | — | — |"]
    out += [f"| {p['cand']} | прежняя (S, S2), не пересчитывалась | {kl(p['selected_kl'])} | {p['params']} | {f4(p['m17_simple'])} | {f2(p['loss_pct'])} | {f2(p['upper90_pct'])} | да | да | да | — | — | — | — |" for p in D["prior"]]
    out += ["", "## 2. Компонент — вклад — граница — нужен ли", "", "Вклад = потеря М17 dev без компонента против точной (> 0 — компонент помогает); «нужен» — без него правило (42) не выполнено.", "",
            "| компонент | вклад в М17 dev, % | граница, % | нужен ли | источник |", "|---|---|---|---|---|"]
    out += [f"| {n} | {f2(v)} | {f2(b)} | {YN(not ok)} | {src} |" for n, v, b, ok, src in components(T)]
    out += ["", "## 3. Выбор калибровки на кандидате (правило (24), собственный ряд, (37))", "",
            "| кандидат | КЛ | М17 dev | М17 dev КЛ0 | снижение, % | лет лучше из 5 | DM p | принята по (24) | выбрана |", "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r.cand} | {kl(r.variant)} | {f4(r.M17)} | {f4(r.M17_KL0)} | {f2(r.rel_pct)} | {r.years_better} | {f4(r.dm_p1, 3)} | {YN(r.accepted)} | {YN(r.selected)} |" for r in T["var"].itertuples()]
    return "\n".join(out + _tail())


def _tail() -> list:
    return ["", "## 4. Оговорки", "",
            "- Решение по (б) зависит от seed бутстрапа (2811, объявлен до счёта); порогов после просмотра не добавлялось. Окно dev — 5 лет: «лет лучше» и «бумаг лучше» — описание устойчивости, не критерий.",
            "- Скользящее окно обучения не считалось (карточка, разд. 0, п. 4): оно не проще по числу параметров. Строки «закрыто» — из S, S2, без пересчёта.",
            "- Выбор — на dev; full (`S3_FULL.md`) — оценка принятых, потолок. Независимая проверка не проводилась.", ""]


def full_md(T: dict) -> str:
    inp, fr = T["inp"], T["fr"]
    out = ["# T1S3: HAR-J h = 1, абляция — full принятых новых кандидатов", "",
           "Статус: **просмотр (потолок), на выбор не влияет (70); в диссертацию без решения владельца не идёт; независимая проверка не проводилась.** Числа — из `s3_full_*.csv`, `inputs.json`, `spec_refs.json`.", "",
           f"Цель {S.GOAL:.3f}. Точная {inp['exact']['series_id']} + КЛ1: М17 full {f4(inp['exact']['m17_full'])}; S1 + КЛ1: {f4(inp['s1']['m17_full'])}; R1 (S2) + КЛ1: {f4(T['refs']['s2']['m17_full_r1'])}; "
           f"контроль K6x0 + КЛ1: {f4(inp['k6']['m17_full'])} (из FIX).", "",
           "| кандидат | что | КЛ | М17 full | точная | разность, % (> 0 — кандидат лучше) | цель | односторонний DM p | лет не хуже точной | бумаг не хуже |", "|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r.cand} | {what(r.cand)} | {kl(r.kl)} | {f4(r.m17_full)} | {f4(r.m17_exact_full)} | {f2(r.rel_pct)} | {'достигнута' if r.goal_met else 'не достигнута'} | {f4(r.dm_p1, 3)} | {int(r.years_ok)} из {int(r.n_years)} | {int(r.tickers_ok)} из {int(r.n_tickers)} |"
            for r in fr.itertuples()]
    for tag, f, key, col in (("год", T["fy"], "year", "m17"), ("бумага", T["ft"], "ticker", "qlike")):
        p = f.pivot(index=key, columns="cand", values=col)
        ex = f.drop_duplicates(key).set_index(key)[f"{col}_exact"]
        out += ["", f"### По {'годам (М17)' if tag == 'год' else 'бумагам (QLIKE)'}", "", f"| {tag} | точная | " + " | ".join(p.columns) + " |", "|---|---|" + "---|" * len(p.columns)]
        out += [f"| {i} | {f4(ex[i])} | " + " | ".join(f4(p.loc[i, c]) for c in p.columns) + " |" for i in p.index]
    return "\n".join(out + [""])


def slozhnost(T: dict) -> pd.DataFrame:
    """Строки (43), (88): параметры, признаки, компоненты, переобучения, время (1 поток), Парето по (М17 dev, параметры). Время S1, R1 — снимок S2 в `spec_refs.json`."""
    tm, inp, s2 = T["tim"], T["inp"], T["refs"]["s2"]
    fr = {r.cand: r.m17_full for r in T["fr"].itertuples()}
    rows = [("T1-FULL-FINAL + КЛ1", "точная (сильнейшая)", inp["exact"]["m17_dev"], inp["exact"]["m17_full"], 25, 1, 8, 10, 9, 1, tm["exact"]),
            ("T1U.K6x0 + КЛ1", "контроль, не замена", inp["k6"]["m17_dev"], inp["k6"]["m17_full"], 20, 1, 3, 5, 9, 1, tm["Ak"]),
            ("T1S.S1 + КЛ1", "прежняя простая (55)", inp["s1"]["m17_dev"], inp["s1"]["m17_full"], 4, 1, 3, 4, 9, 1, s2["time_s1"]),
            ("T1S2.R1 + КЛ1", "прежняя принятая (S2)", T["dec"]["prior"][1]["m17_simple"], s2["m17_full_r1"], 4, 1, 3, 4, 5, 2, s2["time_r1"])]
    for s in T["dec"]["steps"]:
        if s["passed"] or s["cand"] == "Cj":
            c = S.CALIB0.get(s["selected_kl"], 1)
            rows.append((f"{s['cand']} + {kl(s['selected_kl'])}", "принят" if s["passed"] else "не принят (справочно)", s["m17_simple"], fr.get(s["cand"], "не считался"), s["params"] - c, c, s["slopes"],
                         s["components"], s["refits"], s["refit_k"], tm[s["cand"]]))
    df = pd.DataFrame([{"version": v, "role": r, "m17_dev": d, "m17_full": f, "params_model": pm, "params_calib": pc, "features": ft, "components": cm, "refits": rf, "k": k, **t}
                       for v, r, d, f, pm, pc, ft, cm, rf, k, t in rows])
    df["params_total"] = df["params_model"] + df["params_calib"]
    df["train_total_ms_2017_2025"] = (df["refits"] * df["fit_ms_panel"]).round(3)
    df["hyperparams"], df["seeds"] = 1 + (df["k"] > 1).astype(int), 1
    df["pareto"] = [YN(not ((df["m17_dev"] <= r.m17_dev) & (df["params_total"] <= r.params_total) & ((df["m17_dev"] < r.m17_dev) | (df["params_total"] < r.params_total))).any()) for r in df.itertuples()]
    return df


def build() -> dict:
    T = load()
    return {"S3_DEV.md": dev_md(T), "S3_FULL.md": full_md(T), "S3_SLOZHNOST.csv": render.csv_text(slozhnost(T)), "SPEC_MIN.md": SD.spec_md(T)}


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("usage: s3_report --write | --check", file=sys.stderr)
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
