"""Р5-SIMPLGB: отчёты S2_DEV.md и S2_FULL.md из рядов, решений и снимка сложности (генератор; числа — только из файлов).

python3 -W ignore -m models_v2.gl3v.t3s2.report --write|--check dev|full   (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
Снимок `S2_SNAPSHOT.json`: число строк реестра T3S2.* на момент записи и sha рядов (закрытый отчёт не зависит от поздних записей реестра, № 178).
"""
from __future__ import annotations

import json
import sys

from models_v2.gl3v.common import m17, reestr
from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t3c3.report import _f, _t
from models_v2.gl3v.t3s2 import chain, sel, spec as S

SNAP, CX = S.DOC / "S2_SNAPSHOT.json", S.DOC / "S2_COMPLEXITY.json"
PATH = {"dev": S.DOC / "S2_DEV.md", "full": S.DOC / "S2_FULL.md"}
YEARS = list(range(2017, 2026))
WHAT = {"KL0": "ряд US.L4 без калибровки (КЛ0)", "F12": "признаки G12 (12)", "F8": "признаки G8 (8)", "F5": "признаки G5 (5)", "T100": "потолок 100 деревьев",
        "T50": "потолок 50 деревьев", "M250": "min_child_samples 250", "M1000": "min_child_samples 1000", "H1": "общие HP на все годы (HP шага 2022)",
        "R2": "переобучение раз в 2 года (+ общие HP)", "R4": "переобучение раз в 4 года (+ общие HP)"}


def counts() -> dict:
    rows = [r for r in reestr.read() if r["id"].startswith("T3S2.")]
    return {sc: [sum(r["kind"] == "reg" and r["scope"] == sc for r in rows), sum(r["kind"] == "res" and r["scope"] == sc for r in rows)] for sc in ("dev", "full")}


def snapshot() -> dict:
    ok = [r["id"] for r in chain.status() if r["status"] == "принята" and r["dim"] != "cal"]
    return {"counts": counts(), "series_sha": {k: S.sha_files(S.paths(k, "dev")) for k in [S.BASE_ID] + [r["id"] for r in chain.load() if r["dim"] != "cal"]},
            "full_sha": {k: S.sha_files(S.paths(k, "full")) for k in ok}}


def _snap() -> dict:
    return json.loads(SNAP.read_text()) if SNAP.exists() else snapshot()


def _verdict(d: dict) -> str:
    n = d["ni"]
    return "принята (а и б)" if d["accepted"] else "не принята: " + ", ".join(t for t, ok in (("(а) потеря > 0,5 %", n["cond_a"]), ("(б) верхняя граница > 1,0 %", n["cond_b"])) if not ok)


def dev_rows(base0: dict) -> list:
    rows = [["US.L4", "23 признака, листьев 6–9, HP по годам, переобучение каждый год (рекомендована сейчас)", S.BASE_KL, _f(base0["M17"], 4), "—", "—", "—", "—", "—", "—"]]
    for r in chain.status():
        d = r.get("decision")
        if not d:
            rows.append([r["id"], WHAT[r["id"]], "—", "—", r["status"], "—", "—", "—", "—", "—"])
            continue
        b, rb = d["ni"], d["robust"]
        rows.append([("T3S2." + r["id"]), WHAT[r["id"]], d["pick"], _f(d["dev"]["M17"], 4), f"{d['base_id']} + {d['base_kl']}", f"{b['loss_pct']:+.3f}", f"{b['upper90_pct']:+.3f}",
                     f"{rb['years_ok']} из {rb['years_n']}", f"{rb['tickers_ok']} из {rb['tickers_n']}", _verdict(d)])
    return rows


def cal_tables() -> list:
    out = []
    for d in chain.load():
        if d["cal_rows"]:
            out += [f"Калибровка `T3S2.{d['id']}` на собственном ряде (правило (24), dev; база — КЛ0 этого же ряда):", ""]
            out += _t(["вариант", "снижение М17 dev, %", "лет лучше из 5", "DM p1", "принят", "выбран", "М17 dev"],
                      [[c["variant"], f"{c['rel_pct']:+.2f}", c["years_better"], _f(c["dm_p1"], 4), "да" if c["accepted"] else "нет", "да" if c["selected"] else "нет", _f(c["M17"], 4)]
                       for c in d["cal_rows"]]) + [""]
    return out


def _accepted() -> set:
    return {r["id"] for r in chain.status() if r["status"] == "принята" and r["dim"] != "cal"}


def best_dev(base0: dict) -> tuple:
    """(92): наименьший М17 dev среди базы и принятых по (42); не прошедшие (42) кандидаты точной не становятся."""
    ok = _accepted()
    return min([(base0["M17"], "US.L4")] + [(d["dev"]["M17"], "T3S2." + d["id"]) for d in chain.load() if d["dim"] != "cal" and d["id"] in ok])


def rejected_below(best: tuple) -> str:
    """Не прошедшие (42) кандидаты с М17 dev ниже точной ((92) п. 2) — текстом."""
    ok = _accepted()
    low = sorted((d["dev"]["M17"], "T3S2." + d["id"]) for d in chain.load() if d["dim"] != "cal" and d["id"] not in ok and d["dev"]["M17"] < best[0])
    return "; ".join(f"`{i}` ({v:.4f})" for v, i in low) or "таких нет"


def header(scope: str) -> list:
    sn = _snap()["counts"]
    t = "# S2_DEV — упрощение LightGBM h5, dev 2017–2021" if scope == "dev" else "# S2_FULL — упрощение LightGBM h5, full 2017–2025"
    return [t, "", f"Статус: исследовательский результат (потолок). Карточка `S2_CARD.md`, регистрация до счёта; строки реестра T3S2.*: dev reg {sn['dev'][0]} res {sn['dev'][1]}, "
            f"full reg {sn['full'][0]} res {sn['full'][1]}. Решение (42): строгое окно t⁺ ≤ 31.12.2021, `stat.boot.ni_upper` (B = 2000, seed 2811), база — наиболее точная версия (59). "
            "Ряды `data/regen/gl3v/T3/T3S2.*`; full считался только принятым; решения — `S2_DECISIONS.json`.", ""]


def build_dev() -> str:
    base0 = sel.m17_pair(S.BASE_ID, S.BASE_KL, "dev")
    head = ["версия", "что (поверх накопленного)", "КЛ (выбор на своём ряде)", "М17 dev", "база (59)", "потеря против базы, %", "верхняя 90 %, %", "лет dev не хуже базы", "бумаг не хуже базы", "вердикт (42)"]
    out = header("dev") + _t(head, dev_rows(base0)) + [""] + cal_tables()
    best = best_dev(base0)
    simp = chain.simplest_id()
    out += [f"Накопленное состояние принятых изменений: {chain.accepted_state()}. Простейшая прошедшая версия: `{'T3S2.' + simp if simp != S.BASE_ID else 'US.L4'}`. "
            f"Наиболее точная корректная (92) — наименьший М17 dev среди принятых по (42): `{best[1]}` ({best[0]:.4f}); не прошли (42) и точной не становятся: {rejected_below(best)}.", "",
            "Измерения: отказ кандидата останавливает только своё измерение (карточка §3); устойчивость (87) — графы «лет»/«бумаг» без порога.", "",
            "↺ Графы «лет»/«бумаг» сначала записаны в `S2_DECISIONS.json` с перепутанными аргументами `pair_L` (прежние значения — поле `robust_wrong_inverted`); поправлены тем же листом, "
            "тест `test_robust_counts_years_and_tickers_where_candidate_not_worse`. Решения (42), потери и границы получены из `ni_upper` и не затронуты. Правка `sel.py` (только `robust`) "
            "сделана после регистрации строк калибровки: их `code_sha` относится к `sel.py` до правки; калибровка (`rows_dev`, `calibrated`) не менялась.", ""]
    return "\n".join(out)


def _full_version(k: str) -> dict:
    d = {r["id"]: r for r in chain.load()}
    pick = S.BASE_KL if k == S.BASE_ID else d[k]["pick"]
    L = evalu.pair_L(sel.raw_frames(k, "full"), sel.final_frames(k, pick, "full"))
    yr, _ = m17.m17_by_year(L, ["a", "b"], YEARS)
    dev = sel.m17_pair(k, pick, "dev")["M17"] if k == S.BASE_ID else d[k]["dev"]["M17"]
    return {"id": k, "pick": pick, "full": sel.m17_pair(k, pick, "full")["M17"], "dev": dev, "years": {int(y): float(yr.loc[y, "a"]) for y in yr.index}}


def pareto(rows: list) -> set:
    return {r["id"] for r in rows if not any(o["dev"] <= r["dev"] and o["leaves"] <= r["leaves"] and (o["dev"], o["leaves"]) != (r["dev"], r["leaves"]) for o in rows)}


def build_full() -> str:
    ok = [S.BASE_ID] + [r["id"] for r in chain.status() if r["status"] == "принята" and r["dim"] != "cal"]
    vs = [_full_version(k) for k in ok]
    head = ["версия", "КЛ", "М17 full", "цель", "S = 100·(цель − факт)/цель, %", "цель достигнута", "М17 dev"] + [str(y) for y in YEARS]
    out = header("full") + ["М17 full 2017–2025 (КЛ каждой версии выбрана на её ряде по dev; full — результат, не выбор; 2022–2025 считались только у принятых):", ""]
    out += _t(head, [[S.series_id(v["id"]), v["pick"], _f(v["full"], 4), f"{S.GOAL:.3f}", f"{100 * (S.GOAL - v['full']) / S.GOAL:+.1f}", "да" if v["full"] <= S.GOAL else "нет", _f(v["dev"], 4)]
                     + [_f(v["years"][y], 3) for y in YEARS] for v in vs]) + [""] + cx_block(vs)
    return "\n".join(out + conclusion(vs))


def cx_block(vs: list) -> list:
    cx = json.loads(CX.read_text())
    dev = {r["id"]: r["dev"]["M17"] for r in chain.load() if r["dim"] != "cal"} | {S.BASE_ID: sel.m17_pair(S.BASE_ID, S.BASE_KL, "dev")["M17"]}
    rows = [{"id": r["id"], "dev": dev[r["id"]], "leaves": r["leaves_2021"], **r} for r in cx["rows"]]
    pf = pareto(rows)
    full = {v["id"]: v["full"] for v in vs}
    out = [f"Сложность (43), (88). Листья и время — модель шага {cx['step']}, зерно {cx['seed']}, переобучение при измерении; обучение — медиана {cx['repeats'][0]} повторов, прогноз одной бумаги "
           f"({cx['ticker']}, год {cx['step']}) — медиана {cx['repeats'][1]} повторов, `n_jobs = {cx['n_jobs']}`. Деревья — из меты рядов (число моделей — графа «моделей»; у не принятых только dev):", ""]
    out += _t(["версия", "признаков", "деревья ср. (мин–макс)", "моделей", "потолок листьев", "листьев всех деревьев", "переобучений за 9 лет", "обучение, с", "прогноз одной бумаги, мс",
               "М17 dev", "М17 full", "граница Парето (М17 dev, листья)"],
              [[S.series_id(r["id"]), r["features"], f"{r['trees_mean']:.1f} ({r['trees_min']}–{r['trees_max']})", r["n_models"], "/".join(map(str, r["leaves_cap"])), r["leaves_2021"], r["trainings_9y"],
                r["train_s"], r["predict_ms"], _f(r["dev"], 4), _f(full[r["id"]], 4) if r["id"] in full else "не считался", "да" if r["id"] in pf else "нет"] for r in rows]) + [""]
    return out


def conclusion(vs: list) -> list:
    st = {r["id"]: r for r in chain.status()}
    simp = chain.simplest_id()
    v = next(x for x in vs if x["id"] == simp)
    rej = [f"`T3S2.{k}` ({WHAT[k]}): " + _verdict(r["decision"]) + f", потеря {r['decision']['ni']['loss_pct']:+.3f} %, верхняя 90 % {r['decision']['ni']['upper90_pct']:+.3f} %"
           for k, r in st.items() if r["status"] == "не принята" and r["dim"] != "cal"]
    base = next(x for x in vs if x["id"] == S.BASE_ID)
    best = best_dev({"M17": base["dev"]})
    s_pct = 100 * (S.GOAL - v["full"]) / S.GOAL
    goal_txt = f"цель превзойдена на {s_pct:.1f} %" if v["full"] <= S.GOAL else "цель не достигнута"
    return ["**Версии (п. 5 блока).** Наиболее точная корректная и рекомендованная определены по (59), (42):", "",
            f"- рекомендованная и простейшая, достигающая цели: `{S.series_id(simp)}` + {v['pick']}, М17 full {v['full']:.4f} при цели {S.GOAL:.3f} "
            f"({goal_txt}); против US.L4: М17 dev {v['dev']:.4f} против {base['dev']:.4f}, "
            f"М17 full {v['full']:.4f} против {base['full']:.4f};",
            f"- наиболее точная корректная (92): наименьший М17 dev среди принятых по (42) — `{best[1]}` ({best[0]:.4f}); не прошли (42) и точной не становятся, хотя М17 dev ниже: {rejected_below(best)} "
            "(full для них не считался);", "- запас до цели допустимой потерей точности не считается: версия принята по (42) на dev, а не из-за запаса;", "",
            "**Почему не проще** (кандидаты проще не прошли (42)):", ""] + [f"- {t}" for t in rej] + [
            "", f"**Почему не сложнее:** версия `US.L4` (HP по годам, ежегодное переобучение) на dev хуже выбранной ({base['dev']:.4f} против {v['dev']:.4f}, "
            f"{100 * (v['dev'] / base['dev'] - 1):+.2f} %), на full лучше на {100 * (1 - base['full'] / v['full']):.2f} % ({base['full']:.4f} против {v['full']:.4f}); "
            f"разница full целиком в 2022 ({base['years'][2022]:.3f} против {v['years'][2022]:.3f}); full — результат, не выбор, решает dev (42). "
            "Усложнять сверх `US.L4` лист не пробовал (улучшение — не задача листа).", ""]


def main(a: list) -> int:
    if len(a) == 2 and a[0] in ("--write", "--check") and a[1] in PATH:
        if a[0] == "--write":
            if not SNAP.exists():
                SNAP.write_text(json.dumps(snapshot(), indent=1, sort_keys=True))
            PATH[a[1]].write_text((build_dev if a[1] == "dev" else build_full)())
            print(f"записан {PATH[a[1]].name}")
            return 0
        sn = _snap()
        shas_ok = snapshot()["series_sha"] == sn["series_sha"]
        same = PATH[a[1]].exists() and PATH[a[1]].read_text() == (build_dev if a[1] == "dev" else build_full)()
        print(f"{PATH[a[1]].name}: " + ("совпадает с пересборкой" if same and shas_ok else "РАСХОДИТСЯ с пересборкой или рядами"))
        return 0 if same and shas_ok else 1
    print("python3 -m models_v2.gl3v.t3s2.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
