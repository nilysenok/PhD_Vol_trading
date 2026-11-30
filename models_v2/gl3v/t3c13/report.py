"""T3C13: отчёт C13_DEV.md из рядов и решений (генератор; числа — только из рядов, мет и `C13_DECISIONS.json`).

python3 -W ignore -m models_v2.gl3v.t3c13.report --write|--check    (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
N — по строкам решённых ступеней в решении (класс № 178/215: живой реестр не читается); sha кода — из записи расчёта (мета рядов), а не живого кода (№ 230 а).
Full (C13_FULL.md) строится отдельно и только для принятой ступени.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s4.report import f, tab
from models_v2.gl3v.t3c13 import chain, spec as S

PATH = S.DOC / "C13_DEV.md"
YEARS = list(range(2017, 2022))


def decided() -> list:
    return [k for k in S.ORDER if chain.dec(k)]


def r2_flags(m: dict) -> list:
    return [("(а) эффект D1 ≥ 1,0 %", f"{m['gain_pct']:+.3f} %", m["gain_pct"] >= 1.0), ("(б) лет лучше основы из 5 ≥ 3", f"{m['years_better']}", m["years_better"] >= 3),
            ("(б) худший год ≥ −5,0 % (граница включена)", f"{m['worst_year_pct']:+.2f} %", m["worst_year_pct"] >= -5.0), ("(в) бумаг лучше из 17 ≥ 10", f"{m['tickers_better']}", m["tickers_better"] >= 10),
            ("(г) DM (Ньюи–Уэст) односторонний p < 0,10", f"{m['dm_nw_p1']:.4f}", m["dm_nw_p1"] < 0.10), ("(д) лучше на каждом из 3 зёрен", "да" if m["seeds_all_better"] else "нет", bool(m["seeds_all_better"]))]


def verdict(d: dict) -> str:
    return "принята" if d["accepted"] else "не принята R2: " + ", ".join(t for t, _, ok in r2_flags(d["r2"]) if not ok)


def year_table(base: list, cand: list) -> list:
    L = evalq.align({f"b{i}": d for i, d in enumerate(base)} | {f"c{i}": d for i, d in enumerate(cand)})
    L["_b"], L["_c"] = L[[f"b{i}" for i in range(len(base))]].mean(axis=1), L[[f"c{i}" for i in range(len(cand))]].mean(axis=1)
    by = evalq.by_year(L, ["_b", "_c"]).loc[YEARS]
    return [[y, f(by.loc[y, "_b"]), f(by.loc[y, "_c"]), f"{100 * (1 - by.loc[y, '_c'] / by.loc[y, '_b']):+.2f}"] for y in YEARS]


def cal_table(rows: list) -> list:
    return tab(["КЛ", "М17 dev", "снижение против КЛ0, %", "лет лучше из 5", "DM p1", "принята (24)", "выбрана"],
               [[c["variant"], f(c["M17"]), f"{c['rel_pct']:+.3f}", c["years_better"], f"{c['dm_p1']:.4f}", "да" if c["accepted"] else "нет", "да" if c["selected"] else ""] for c in rows])


def code_shas() -> str:
    out = {json.loads(S.meta_path(k, "dev", s).read_text())["code_sha"][:12] for k in decided() for s in S.SEEDS if S.meta_path(k, "dev", s).exists()}
    return ", ".join(sorted(out)) or "—"


def n_rows() -> int:
    return 1 + sum(1 + len(S.cals(k)) for k in decided())


def complexity(k: str) -> list:
    md = chain.models(k)
    bs = json.loads((S.OUT / f"{S.BASE['dev']}.h22.s42.json").read_text())["steps"]
    return [S.label(k), md[0]["n_features"], f"{np.mean([m['n_trees'] for m in md]):.0f}", f"{np.mean([m['leaves'] for m in md]):.0f}", f"{sum(m['fit_sec'] for m in md):.0f}", f"{np.mean([m['n_trees'] for m in bs]):.0f}"]


def return_table() -> list:
    """Коэффициент возврата к уровню (ret0, определение архитектора В1) основы и ступеней, зерно 42, КЛ0, dev: до и после."""
    from models_v2.gl3v.t1c12 import ret0
    base = chain.read("dev")[0]
    key = base[["date", "ticker", "rv", "tp"]]
    at = lambda d: key.merge(d[["date", "ticker", "f"]], on=["date", "ticker"], how="left", validate="one_to_one")["f"].to_numpy(float)  # noqa: E731
    ser = {"NOES (основа)": np.log(base["f"].to_numpy(float))} | {S.label(k): np.log(at(chain.read("dev", k)[0])) for k in decided()}
    rows = ret0.rows_for(ser, key)
    return tab(["ряд (зерно 42, КЛ0)", "коэффициент возврата", "разрыв с фактом"], [[r["series"], f(r["return_coef"], 3), f"{r['gap_to_fact']:+.3f}"] for r in rows])


def stage_block(k: str) -> list:
    d, m = chain.dec(k), chain.dec(k)["r2"]
    raw = chain.read("dev", k)
    cand = chain.final_frames(raw, d["pick"], S.label(k))
    base = [x[chain.KEYS] for x in chain.read("dev")]
    out = [f"### {k}: {S.STAGES[k][1]}", "", f"Решение: **{verdict(d)}**. КЛ ступени {d['pick']}; М17 dev {f(d['dev']['M17'])} против основы {f(d['base_dev']['M17'])} "
           f"({100 * (d['dev']['M17'] / d['base_dev']['M17'] - 1):+.2f} %); D1 dev {m['D1_cand']:.4f} против {m['D1_base']:.4f}.", ""]
    out += tab(["условие R2", "значение", "выполнено"], [[t, v, "да" if ok else "нет"] for t, v, ok in r2_flags(m)]) + [""]
    yr = year_table(base, cand)
    out += ["Потери по годам (D1; среднее потерь трёх зёрен; с выбранной КЛ):", ""] + tab(["год", "основа", k, "эффект, %"], yr) + [""]
    g = [float(r[3]) for r in yr if r[0] in (2020, 2021)]
    out += [f"Диагностика (не решение): эффект в годах 2020–2021, где в обучении есть g5 за 2–3 года: {g[0]:+.2f} % и {g[1]:+.2f} %; в 2017–2018 g5 в обучении нет (разд. 2 карточки).", ""]
    out += [f"Калибровки на собственном ряде `{S.label(k)}` (правило (24); КЛ0 — без поправки):", ""] + cal_table(d["cal_rows"]) + [""]
    return out


def dev_text() -> list:
    ks = decided()
    out = ["# C13_DEV — LightGBM h22: собственный прогноз h5 как признак (L1, L2), dev 2017–2021", "",
           f"Статус: разработка 2018–2021 (строго t⁺ ≤ 31.12.2021), исследовательский результат (потолок); выбор по dev, full — только принятого (70). Карточка `T3/C13/CARD.md` (sha `{reg.sha_files([S.CARD])[:12]}`), "
           f"регистрация до счёта; строк реестра `T3c13.*` решённых ступеней: {n_rows()}. sha кода расчёта `{code_shas()}`. Основа — `T3c3.NOES` (234 признака, без калибровки, три зерна). Цель h22 {S.GOAL:.3f}.",
           "Вложение: код ступени без добавленных столбцов = ряды `T3c3.NOES` побитно (`C13_NEST.json`, 3 зерна × 5 шагов). PIT ряда h5 — `run h5pit` (модель года m обучена на парах, закрытых к 31.12.(m−2); не применена раньше года m).", ""]
    out += ["Решения ступеней:", ""] + tab(["ступень", "решение", "эффект D1, %", "лет лучше", "худший год, %", "бумаг лучше", "DM p1", "КЛ"],
                                           [[k, "принята" if chain.dec(k)["accepted"] else "не принята", f"{chain.dec(k)['r2']['gain_pct']:+.3f}", chain.dec(k)["r2"]["years_better"], f"{chain.dec(k)['r2']['worst_year_pct']:+.2f}",
                                             chain.dec(k)["r2"]["tickers_better"], f"{chain.dec(k)['r2']['dm_nw_p1']:.4f}", chain.dec(k)["pick"]] for k in ks]) + [""]
    for k in ks:
        out += stage_block(k)
    out += ["Коэффициент возврата к уровню (наклон (ln F − ln RV^y) на (ln RV^m − ln RV^y) внутри бумаги; dev; факт 0,479):", ""] + return_table() + [""]
    out += ["Сложность (среднее по зёрнам и шагам):", ""] + tab(["ряд", "признаков", "деревьев", "листьев", "время обучения, с", "деревьев у основы"], [complexity(k) for k in ks]) + [""]
    out += [f"Контроль к2 и full: {'принятых ступеней нет — не считались (карточка, разд. 3)' if not chain.accepted_ids() else 'принятые ступени ' + str(chain.accepted_ids()) + ' — см. C13_FULL.md'}.", ""]
    out += ["↺ Признак h5 — КЛ0-прогноз `T3S3.h5.S1` зерна 42 для всех зёрен h22 (карточка, разд. 6 п. 1). ↺ Шаг 2026 в full не считается (нет ряда h5). ↺ Ступени независимы; поправка на множественность по двум ступеням не заложена, N указан.", ""]
    return out


def outputs() -> dict:
    return {PATH: "\n".join(dev_text()) + "\n"} if len(decided()) == len(S.ORDER) else {}


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    out = outputs()
    if argv == ["--write"]:
        if not out:
            raise SystemExit("решены не все ступени — отчёт не пишется")
        for p, t in out.items():
            p.write_text(t, encoding="utf-8")
        return 0
    ok = bool(out) and all(p.exists() and p.read_text(encoding="utf-8") == t for p, t in out.items())
    print("OK" if ok else "РАСХОЖДЕНИЕ отчёта C13 с рядами и решениями")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
