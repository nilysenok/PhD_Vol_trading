"""Р4-T23S, часть 1: отчёты S_DEV.md и S_FULL.md из рядов и реестра (генератор; числа — только из рядов).

python3 -W ignore -m models_v2.gl3v.us.report --write|--check dev|full   (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
"""
from __future__ import annotations

import json
import sys

from models_v2.gl3v.common import m17
from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t3c3.report import _f, _t
from models_v2.gl3v.us import chain, sel, spec as S

FAM = {"LGB": "LightGBM h5", "XGB": "XGBoost h5"}
FULL_YEARS = list(range(2017, 2026))


def _what(k: str) -> str:
    return {"U5": "23 собств. признака, листьев 93–138 (рекомендована сейчас)", "Kv": "8 входов HARJ_D0, H0 глубина 6, ES cap 1000 (рекомендована сейчас)"}.get(k) or S.CAND[k][1]


def counts(scope: str) -> tuple:
    from models_v2.gl3v.common import reestr
    rows = [r for r in reestr.read() if r["id"].startswith("US.") and r["scope"] == scope]
    return sum(r["kind"] == "reg" for r in rows), sum(r["kind"] == "res" for r in rows)


def _verdict(r: dict) -> str:
    n = r["ni"]
    if r["state"] == "принята":
        return "принята (а и б)"
    return "не принята: " + ", ".join(t for t, ok in (("(а) потеря > 0,5 %", n["cond_a"]), ("(б) верхняя граница > 1,0 %", n["cond_b"])) if not ok)


def dev_block(fam: str) -> list:
    st, base = chain.status(fam), chain.base_row(fam)
    head = ["версия", "что", "КЛ (выбор на своём ряде)", "М17 dev", "потеря против последней принятой, %", "верхняя 90 %, %", "вердикт (42)", "справочно: против исходной точной, потеря % / верхняя %"]
    rows = [[S.series_id(base["id"]), _what(base["id"]), base["pick"], _f(base["dev"]["M17"], 4), "—", "—", "рекомендована сейчас (вход цепочки)", "—"]]
    for r in st:
        if "ni" not in r:
            rows.append([S.series_id(r["id"]), _what(r["id"]), "—", "—", "—", "—", r["state"], "—"])
            continue
        n, e = r["ni"], r["ni_exact"]
        rows.append([S.series_id(r["id"]), _what(r["id"]), r["pick"], _f(r["dev"]["M17"], 4), f"{n['loss_pct']:+.3f}", f"{n['upper90_pct']:+.3f}", _verdict(r),
                     f"{e['loss_pct']:+.2f} / {e['upper90_pct']:+.2f}"])
    out = [f"## {FAM[fam]}", ""] + _t(head, rows) + [""]
    for r in st:
        if "cal_rows" in r:
            out += [f"Калибровка `{S.series_id(r['id'])}` на собственном ряде (правило (24), dev; база — КЛ0 этого же ряда):", ""]
            out += _t(["вариант", "снижение М17 dev, %", "лет лучше из 5", "DM p1", "принят", "выбран", "М17 dev"],
                      [[c["variant"], f"{c['rel_pct']:+.2f}", c["years_better"], _f(c["dm_p1"], 4), "да" if c["accepted"] else "нет", "да" if c["selected"] else "нет", _f(c["M17"], 4)]
                       for c in r["cal_rows"]]) + [""]
    simp = chain.simplest(fam)
    return out + [f"**Простейшая прошедшая версия {FAM[fam]}: `{S.series_id(simp)}`** (последняя принятая по (42); цепочка " +
                  ("остановилась на первом не прошедшем" if any(r["state"] == "не принята" for r in st) else "исчерпана без не прошедшего") + ").", ""]


def _by_year(k: str, kl: str) -> dict:
    L = evalu.pair_L(sel.raw_frames(k), sel.final_frames(k, kl))
    yr, _ = m17.m17_by_year(L, ["a", "b"], FULL_YEARS)
    return {int(y): float(yr.loc[y, "a"]) for y in yr.index}


def _secs(k: str) -> str:
    try:
        if S.CAND.get(k, ("",))[0] == "XGB":
            return f"{sum(json.loads((S.OUT / f'Us.{k}.h5.json').read_text())['secs'].values()) / 3:.1f} с на ряд"
        if k in ("L2", "L3", "L4", "L5"):
            return f"{sum(json.loads(p.with_suffix('.json').read_text())['sec'] for p in S.paths(k)) / 3:.1f} с на ряд"
    except OSError:
        pass
    return "не измерено"


def full_block(fam: str) -> list:
    base, ids = chain.base_row(fam), [S.BASE[fam]] + [r["id"] for r in chain.status(fam) if "ni" in r]
    goal, ok = S.GOAL[fam], {r["id"]: r for r in chain.status(fam) if "ni" in r}
    head = ["версия", "КЛ", "М17 full", "цель", "S = 100·(цель − факт)/цель, %", "цель достигнута", "М17 dev"] + [str(y) for y in FULL_YEARS]
    rows = []
    for k in ids:
        r = base if k == S.BASE[fam] else ok[k]
        yr, v = _by_year(k, r["pick"]), r["full"]["M17"]
        rows.append([S.series_id(k), r["pick"], _f(v, 4), f"{goal:.3f}", f"{100 * (goal - v) / goal:+.1f}", "да" if v <= goal else "нет", _f(r["dev"]["M17"], 4)] + [_f(yr[y], 3) for y in FULL_YEARS])
    out = [f"## {FAM[fam]}", "", "М17 full 2017–2025 (КЛ каждой версии выбрана на её собственном ряде по dev; full — результат, не выбор):", ""] + _t(head, rows) + [""]
    cx = [chain.complexity(k) for k in ids]
    dev = {k: (base if k == S.BASE[fam] else ok[k])["dev"]["M17"] for k in ids}
    pareto = {k for k in ids if not any(dev[j] <= dev[k] and c["leaves_bound"] <= chain.complexity(k)["leaves_bound"] and (dev[j], c["leaves_bound"]) != (dev[k], chain.complexity(k)["leaves_bound"])
                                        for j, c in zip(ids, cx) if j != k)}
    out += ["Сложность (43). «Граница листьев» = среднее число деревьев × потолок листьев — верхняя граница, не число параметров (файлов моделей нет); время — на целый ряд (17 бумаг × 9 лет), на бумагу и горизонт не измерено:", ""]
    out += _t(["версия", "признаки", "деревья ср. (мин–макс)", "потолок листьев", "граница листьев", "зёрна", "время", "на границе Парето (М17 dev, граница листьев)"],
              [[S.series_id(c["id"]), c["features"], f"{c['trees_mean']:.1f} ({c['trees_min']}–{c['trees_max']})", f"{c['leaves_cap_mean']:.1f} ({c['leaves_cap_min']}–{c['leaves_cap_max']})",
                f"{c['leaves_bound']:.0f}", c["seeds"], _secs(c["id"]), "да" if c["id"] in pareto else "нет"] for c in cx]) + [""]
    s = chain.simplest(fam)
    v = (base if s == S.BASE[fam] else ok[s])["full"]["M17"]
    return out + [f"**{FAM[fam]}: простейшая прошедшая `{S.series_id(s)}`, М17 full {v:.4f} при цели {goal:.3f}** — " +
                  (f"цель превзойдена на {100 * (goal - v) / goal:.1f} % (принимается с фактическим результатом, решение владельца).") if v <= goal else "цель не достигнута.", ""]


def build(scope: str) -> str:
    reg, res = counts("full")
    head = "# S_DEV — проверка простоты h5 (XGBoost, LightGBM), dev 2017–2021" if scope == "dev" else "# S_FULL — проверка простоты h5, full 2017–2025"
    out = [head, "", f"Статус: исследовательский результат (потолок). Карточка `S_CARD.md` (+ `S_CARD_ADD1.md`), регистрация до счёта; строки реестра US.*: reg {reg}, res {res}. "
           "Решение по (42): на dev, строгое окно t⁺ ≤ 31.12.2021, `stat.boot.ni_upper` (B = 2000, seed 2811), база — последняя принятая версия. "
           "Ряды `data/regen/gl3v/U/Us.*` (L1 — `T3c6.U5s`). Цель на full проверяется отдельно.", ""]
    for fam in ("XGB", "LGB"):
        out += (dev_block if scope == "dev" else full_block)(fam)
    if scope == "dev":
        out += ["Справочный столбец «против исходной точной»: версия с несколькими зёрнами (кандидат и исходная точная `T3-FULL` / `T2-FULL.r2`) берётся по (61) — "
                "среднее потерь зёрен, не первое зерно (№ 222 (а)); столбцы решения (42) этим определением не затронуты.", "",
                "↺ Кандидат XGBoost «23 собственных признака» не считался: у рекомендованной простой 8 входов, 23 > 8 (`S_CARD.md` §3).", "",
                "Поправка к карточке (она зарегистрирована и не правится): в §0 у `T3c5.U5` указано «листьев 46–69»; по HP шагов (`num_leaves` 93–138) верно 93–138, "
                "46–69 — у `T3c6.U5s`. Правило и кандидаты это не меняет (листья делятся от HP U5 по годам, как в `t3c6`).", ""]
    return "\n".join(out)


PATH = {"dev": S.DOC / "S_DEV.md", "full": S.DOC / "S_FULL.md"}


def main(a: list) -> int:
    if len(a) == 2 and a[0] in ("--write", "--check") and a[1] in PATH:
        text = build(a[1])
        if a[0] == "--write":
            PATH[a[1]].write_text(text)
            print(f"записан {PATH[a[1]].name}")
            return 0
        same = PATH[a[1]].exists() and PATH[a[1]].read_text() == text
        print(f"{PATH[a[1]].name}: " + ("совпадает с пересборкой" if same else "РАСХОДИТСЯ с пересборкой"))
        return 0 if same else 1
    print("python3 -m models_v2.gl3v.us.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
