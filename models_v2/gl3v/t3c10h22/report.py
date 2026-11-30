"""T3C10H22: отчёты C10H22_DEV.md и C10H22_FULL.md из рядов и решения (генератор; числа — только из рядов, мет и `C10H22_DECISIONS.json`).

python3 -W ignore -m models_v2.gl3v.t3c10h22.report --write|--check dev|full    (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
N — по строкам `T3c10H22.*`, относящимся к решённой ступени (класс № 178/215): повторная регистрация других ступеней или `.full` отчёт закрытого этапа не меняет.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s4.report import f, tab
from models_v2.gl3v.t3c10h22 import cal, chain, spec as S

PATH = {"dev": S.DOC / "C10H22_DEV.md", "full": S.DOC / "C10H22_FULL.md"}
F3_FULL_FILE = S.OUT / f"{S.F3_FULL}.h{S.H}.s0.parquet"
YEARS = list(range(2017, 2022))


def own_ids() -> list:
    ids = [f"{S.PREFIX}.CARD"]
    if chain.decision():
        ids += [S.label()] + [f"{S.label()}.{v}" for v in S.CALS]
    return ids


def inputs_sha() -> str:
    files = [S.CARD] + ([S.DECISIONS] + S.files("dev") + chain.BASE_FILES if chain.decision() else [])
    return reg.sha_files(files)[:16]


def counts() -> int:
    have = {r["id"] for r in reestr.read() if r["kind"] == "reg" and r["h"] == str(S.H)}
    miss = [i for i in own_ids() if i not in have]
    assert not miss, f"в реестре нет строк {miss}"
    return len(own_ids())


def r2_flags(m: dict) -> list:
    return [("(а) эффект D1 ≥ 1,0 %", f"{m['gain_pct']:+.3f} %", m["gain_pct"] >= 1.0), ("(б) лет лучше базы из 5 ≥ 3", f"{m['years_better']}", m["years_better"] >= 3),
            ("(б) худший год ≥ −5,0 % (граница включена)", f"{m['worst_year_pct']:+.2f} %", m["worst_year_pct"] >= -5.0), ("(в) бумаг лучше из 17 ≥ 10", f"{m['tickers_better']}", m["tickers_better"] >= 10),
            ("(г) DM (Ньюи–Уэст, лаг 21) односторонний p < 0,10", f"{m['dm_nw_p1']:.4f}", m["dm_nw_p1"] < 0.10), ("(д) лучше на каждом из 3 зёрен", "да" if m["seeds_all_better"] else "нет", bool(m["seeds_all_better"]))]


def verdict(d: dict) -> str:
    return "принята" if d["accepted"] else "не принята R2: " + ", ".join(t for t, _, ok in r2_flags(d["r2"]) if not ok)


def year_rows(base: list, cand: list) -> list:
    fr = {f"b{i}": d for i, d in enumerate(base)} | {f"c{i}": d for i, d in enumerate(cand)}
    L = evalq.align(fr)
    L["_b"], L["_c"] = L[[f"b{i}" for i in range(len(base))]].mean(axis=1), L[[f"c{i}" for i in range(len(cand))]].mean(axis=1)
    by = evalq.by_year(L, ["_b", "_c"]).loc[YEARS]
    return [[y, f(by.loc[y, "_b"]), f(by.loc[y, "_c"]), f"{100 * (1 - by.loc[y, '_c'] / by.loc[y, '_b']):+.2f}"] for y in YEARS]


def bias_rows(base: list, cand: list) -> list:
    """Диагностика (71): средний ln(RV/F) по годам dev (среднее по зёрнам средних по строкам); минус — прогноз выше факта. Без вердикта."""
    def by_year(frames):
        return pd.concat([d[d["date"].dt.year.isin(YEARS)].assign(b=np.log(d["rv"] / d["f"])).groupby(d["date"].dt.year)["b"].mean() for d in frames], axis=1).mean(axis=1)
    b, c = by_year(base), by_year(cand)
    return [[y, f"{b.loc[y]:+.3f}", f"{c.loc[y]:+.3f}"] for y in YEARS]


def cal_table(rows: list) -> list:
    return tab(["КЛ", "М17 dev", "снижение против КЛ0, %", "лет лучше из 5", "DM p1", "принята (24)", "выбрана"],
               [[c["variant"], f(c["M17"]), f"{c['rel_pct']:+.3f}", c["years_better"], f"{c['dm_p1']:.4f}", "да" if c["accepted"] else "нет", "да" if c["selected"] else ""] for c in rows])


def base_steps() -> list:
    return json.loads((S.OUT / f"{S.BASE_ID}.h{S.H}.s42.json").read_text())["steps"]


def dev_text() -> list:
    d = chain.decision()
    head = ["# C10H22_DEV — LightGBM h22: NOES + год Y−1 в обучении (Y1), калибровка по (24), R2 против NOES, dev 2017–2021", ""]
    if d is None:
        return head + ["Решение Y1 ещё не записано (ряд dev не посчитан или не решён).", ""]
    raw, braw = chain.raw_of(), chain.base_raw()
    cand, base = cal.final_frames(raw, d["pick"], S.label()), cal.final_frames(braw, d["base_pick"], S.BASE_ID)
    m, c = d["r2"], chain.complexity()
    out = head + [f"Статус: разработка 2018–2021 (строгое окно t⁺ ≤ 31.12.2021), исследовательский результат (потолок); окно 2022–2025 просмотрено (70). Карточка `T3/C10H22/CARD.md`, регистрация до счёта; "
                  f"строк реестра `{S.PREFIX}.*` (reg, карточка и решённая ступень): {counts()}. Код ступени (spec, fit, cal, chain) sha `{reg.sha_files(S.code_files())[:16]}`; снимок входов (карточка, решение, ряды Y1, ряды базы) "
                  f"`{inputs_sha()}`. LightGBM `n_jobs = 1`; потери трёх зёрен усредняются (61). База R2 — `{S.BASE_ID}` (3 парных зерна, спецификация `T3c3.NOES`), итог цикла 3 — F3 (геометрическое среднее зёрен).", ""]
    out += tab(["ступень", "что меняется", "КЛ (выбор на своём ряде)", "М17 dev", "D1 dev", "решение"],
               [[S.BASE_ID, "база: обучение t⁺ ≤ 31.12.(Y−2), n = 1471", d["base_pick"], f(d["base_dev"]["M17"]), f(d["base_dev"]["D1"]), "—"],
                [S.label(), S.TEXT, d["pick"], f(d["dev"]["M17"]), f(d["dev"]["D1"]), verdict(d)]]) + [""]
    out += ["Правило R2 для Y1 против базы (`post.compare`, `post.r2_pass`), цель — снижение D1 dev:", ""] + tab(["условие", "значение", "выполнено"], [[t, v, "да" if ok else "нет"] for t, v, ok in r2_flags(m)]) + [""]
    out += [f"D1 dev: база {m['D1_base']:.4f}, Y1 {m['D1_cand']:.4f}; эффект по годам 2017–2021, %: " + ", ".join(f"{y} {g:+.2f}" for y, g in zip(YEARS, m["year_gain_pct"]))
            + f". М17 dev Y1 с КЛ {d['pick']}: {f(d['dev']['M17'])} ({100 * (d['dev']['M17'] / d['base_dev']['M17'] - 1):+.2f} % к базе). Порог (а) не двигается; «почти прошла» не принимается.", ""]
    out += ["Потери по годам (D1 по годам; среднее потерь трёх зёрен; с выбранными КЛ):", ""] + tab(["год", "база", "Y1", "эффект, %"], year_rows(base, cand)) + [""]
    out += ["Диагностика (71, просмотр, не для выбора): средний ln(RV/F) по годам, ряды без поправки (минус — прогноз выше факта; среднее по трём зёрнам):", ""]
    out += tab(["год", "база NOES", "Y1"], bias_rows(braw, raw)) + [""]
    for t, rows, lab in (("Y1", d["cal_rows"], S.label()), ("база NOES", d["base_cal_rows"], S.BASE_ID)):
        out += [f"Калибровки на собственном ряде `{lab}` (правило (24); КЛ0 — без поправки):", ""] + cal_table(rows) + [""]
    out += ["Сложность (43): модели Y1 — число деревьев (n_json = 1471, насыщение по `min_split_gain` — как у базы) и листьев; база — число деревьев по шагам (зерно 42).", ""]
    out += tab(["версия", "входы", f"деревьев (шаг {c['year']})", f"листьев (шаг {c['year']})", "ср. деревьев / листьев по шагам", "зёрна", "время обучения (медиана), с", f"строк обучения (шаг {c['year']})"],
               [[S.BASE_ID, 234, base_steps()[-1]["n_trees"], "—", f"{np.mean([s['n_trees'] for s in base_steps()]):.0f} / —", 3, f"{np.median([s['wall_s'] for s in base_steps()]):.2f}", base_steps()[-1]["n_fit"]],
                [S.label(), 234, c["trees_last"], c["leaves_last"], f"{c['trees_mean']:.0f} / {c['leaves_mean']:.0f}", 3, f"{c['fit_sec']:.2f}", c["n_fit_last"]]]) + [""]
    out += [("Контроли к1 и к2 — не требуются: Y1 не принята (карточка, разд. 5); full не считается (70)." if not d["accepted"] else
             "Контроли к1 и к2 — Y1 принята: контроли обязательны (карточка, разд. 5) и в этом отчёте не посчитаны — передача."), "",
            "↺ № 99 в форме применимой к дизайну: в Y1 нет ранней остановки и `eval_set`; число деревьев фиксировано (n_json базы), блок Y−1 в обучении, но не определяет n. Тест-мутант «блок Y−1 определяет остановку» — `test_gl3v_t3c10h22_fit.py`.", "",
            "↺ Очистка по t⁺ (`wf.split(mode='purged')`) — эмбарго 22 сессий от границы (пары с датой t в последние 22 сессии года Y−1 не входят); мутант «эмбарго 1» (№ 228) ловится.", "",
            "↺ До регистрации измерялось только техническое: число деревьев и время шагов базы NOES (из её мет); качества Y1, калибровок и full не считалось (карточка, разд. 1).", ""]
    return out


def geo_frames(frames: list) -> pd.DataFrame:
    """Геометрическое среднее прогнозов зёрен (как у F3): exp(mean ln f) по общим строкам (date, ticker)."""
    m = frames[0][["date", "ticker", "rv"]].copy()
    for i, fr in enumerate(frames):
        m = m.merge(fr[["date", "ticker", "f"]].rename(columns={"f": f"f{i}"}), on=["date", "ticker"], validate="one_to_one")
    m["f"] = np.exp(np.mean([np.log(m[f"f{i}"].to_numpy(float)) for i in range(len(frames))], axis=0))
    return m[["date", "ticker", "rv", "f"]]


def m17_full(frames: list) -> float:
    return sel.m17_pair(frames, frames, S.H, "full")["M17"]


def full_text() -> list:
    d = chain.decision()
    base = m17_full(sel.raw_frames([[F3_FULL_FILE]], S.H))
    g = S.GOAL
    out = ["# C10H22_FULL — LightGBM h22, цикл C10H22, full 2017–2025", "",
           f"Статус: исследовательский результат (потолок); М17 full считается только у принятых по dev ступеней (70). Цель {g:.3f}. Снимок входов `{inputs_sha()}`. Итог F3 (`{F3_FULL_FILE.name}`): "
           f"М17 full {f(base)}, нужное снижение {100 * (g - base) / base:+.2f} %.", ""]
    if d is None or not d["accepted"]:
        return out + ["Принятых ступеней нет (Y1 не прошла R2 на dev): full не считался, `.full`-строка в реестр не вносилась.", "", f"Ступень: `{S.label()}` — " + ("не решена" if d is None else verdict(d)) + ".", ""]
    files = S.files("full")
    if not all(p.exists() for p in files):
        return out + [f"`{S.label()}` принята, но ряд full ещё не посчитан (`run fullcalc`)."]
    raw = chain.raw_of("full")
    fin = cal.final_frames(raw, d["pick"], S.label())
    m = sel.m17_pair(raw, fin, S.H, "full")["M17"]
    gm = m17_full([geo_frames(fin)])
    return out + tab(["версия", "КЛ", "М17 full (среднее потерь зёрен, (61))", "М17 full (геом. среднее прогнозов, как F3)", "цель", "цель достигнута (геом.)", "S = 100·(цель − факт)/цель, %", "М17 dev"],
                     [[S.label(), d["pick"], f(m), f(gm), g, "да" if gm <= g else "нет", f"{100 * (g - gm) / g:+.1f}", f(d["dev"]["M17"])]]) + [""]


def build(scope: str) -> str:
    return "\n".join(dev_text() if scope == "dev" else full_text()) + "\n"


def check(scope: str) -> int:
    ok = PATH[scope].exists() and PATH[scope].read_text() == build(scope)
    print(f"{PATH[scope].name}: " + ("совпадает с пересборкой" if ok else "РАСХОДИТСЯ с пересборкой"))
    return 0 if ok else 1


def main(a: list) -> int:
    if len(a) == 2 and a[0] in ("--write", "--check") and a[1] in PATH:
        if a[0] == "--check":
            return check(a[1])
        PATH[a[1]].write_text(build(a[1]))
        print(f"записан {PATH[a[1]].name}")
        return 0
    print("python3 -m models_v2.gl3v.t3c10h22.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
