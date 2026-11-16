"""W8_X: главные строки и диагностика волны W8 (план `docs/otchety/harj_struct/W8/W8_STAT_PLAN.md` разд. 3–8; Ж-284, Ж-285). Пишет только `docs/otchety/harj_struct/W8/`.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение. Ряды S, T, U только читаются; 24.02.2022 из основной оценки не удаляется; S-RCK и W1-A не заменяются.
Главные строки — «новый ряд против сохранённого канала» (H-S:lvl, H-U:A, H-T:Q2), Холм N из ключа регистрации своей команды; справочные — Бонферрони N; бутстрап B = 10 000, блок 20, seed 0.
Таблицы: W8_MAIN (главные, семейство, справочные, рекорд, диагностики дня и лет), W8_CELLS (четыре клетки U), W8_YEARS, W8_DIST, W8_DX; отчёт W8_REPORT.md — `w8x_doc`, только из таблиц.
`--write`: отказ при существующих выходах, при отсутствии ряда / ключа регистрации / ключа оценки `S.W8.X.eval`, при `w1_eval --check` ≠ ok. `--check`: только чтение (пересчёт и сверка). `--preview`: stdout, без записи.
Запуск: python3 -W ignore -m models_v2.s18.w8x --preview | --write | --check"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys  # noqa: E402

import pandas as pd  # noqa: E402

from models_v2.s16 import x1_w5_eval_t as T5  # noqa: E402
from models_v2.s18 import a_eval_stat as S  # noqa: E402
from models_v2.s18 import a_eval_tab as AT  # noqa: E402
from models_v2.s18 import a_eval_yr as AY  # noqa: E402
from models_v2.s18 import w1_eval as E  # noqa: E402
from models_v2.s18 import w1_eval_cfg as C  # noqa: E402
from models_v2.s18 import w6dx_dist as DI  # noqa: E402
from models_v2.s18 import w6dx_out as IO  # noqa: E402
from models_v2.s18 import w8x_cells as CE  # noqa: E402
from models_v2.s18 import w8x_cfg as G  # noqa: E402
from models_v2.s18 import w8x_doc as DOC  # noqa: E402
from models_v2.s18 import w8x_dx as DX  # noqa: E402
from models_v2.s18 import w8x_rows as R  # noqa: E402


def pairs(x: str) -> list:
    return [G.MAINS[x][1:]] + [p for p in G.YEAR_ROWS if x == "S" and p != G.MAINS[x][1:]]


def years(x: str, tp, ls: dict, ps) -> pd.DataFrame:
    mk, y = T5.masks(tp), AY.years(tp, ls, comps=pairs(x))
    y = y[y["base"] != "-"].copy()
    y["p_dm_period"] = [S.dm_nw(ls[r.base][mk[r.period]], ls[r.series][mk[r.period]], S.nw_lag(int(mk[r.period].sum())))["p_one"] for r in y.itertuples()]
    if AY.identity_gap(y) > 1e-10:
        raise SystemExit("тождество вкладов периодов ≠ Δ — отказ")
    f = ps.team_rep(x) / "EVAL_YEARS.csv"
    if f.exists():
        IO.cmp(y, f, ("series", "base", "kind", "period"), (), ("delta_pct", "q_series", "q_base", "contrib_pct", "delta_total_pct"), "EVAL_YEARS " + x)
    y.insert(0, "team", x)
    return y.rename(columns={"contrib_pct": "contrib_pp"}).reset_index(drop=True)


def team_part(x: str, ps, p2: dict, strict: bool) -> dict:
    inp = C.load_inputs(x, ps)
    rv, tp, N = inp["rv"], inp["tp"], inp["N"]
    ls = {**AT.losses(rv, inp["F"]), **p2}
    hid, h, b = G.MAINS[x]
    main = R.main_row(x, hid, h, b, ls, tp, N)
    rows, sp = [main], ps.team_rep(x) / "EVAL_STATS.csv"
    rows += [R.record_row(x, h, rb, ls, tp) for rb, _ in G.RECORD if rb != b]
    ins = dict(inp["inputs"])
    if sp.exists():
        st = pd.read_csv(sp, comment="#")
        main["ident"] = R.ident(main, st)
        if main["ident"] == "нет":
            raise SystemExit("%s: главная строка ≠ справочной строке оценщика (одна функция, одни потери) — отказ" % hid)
        rows += R.stat_rows(x, N, st)
        ins[str(sp.relative_to(G.ROOT))] = G.sha(sp)
    elif strict:
        raise SystemExit("нет %s — оценщик не запускался для команды %s" % (sp, x))
    else:
        print("preview: нет EVAL_STATS.csv команды %s — строки семейства и справочные не строятся, тождество не проверено" % x)
    dist = pd.DataFrame([r for p in pairs(x) for r in DI.dist_rows(p[0], p[1], ls, tp, inp["d"])])
    dist.insert(0, "team", x)
    return dict(main=R.finish(rows, ls, tp), years=years(x, tp, ls, ps), dist=dist, ins=ins, ls=ls)


def gate(ps, strict: bool) -> None:
    cp = C.read_cp(ps.ckpt)
    miss = [C.eval_key(x, ps.wave) for x in G.TEAMS if C.eval_key(x, ps.wave) not in cp]
    if miss and strict:
        raise SystemExit("нет ключей оценки %s — главные строки не строятся (план разд. 3: ключ оценки раньше таблиц)" % miss)
    if miss:
        print("preview: нет ключей оценки %s (запись и --check их требуют)" % miss)
        return
    bad = E.check(list(G.TEAMS), ps)
    if bad:
        raise SystemExit("w1_eval --check ≠ ok: %s — отказ" % "; ".join(bad))


def build(strict: bool) -> tuple:
    ps = C.Paths(wave="W8")
    gate(ps, strict)
    rk = pd.read_parquet(ps.rck)
    fr = C.frame("W5-P2", G.P2, rk)
    p2 = AT.losses(rk["rv"].to_numpy(float), {"W5-P2": fr["F"].to_numpy(float)})
    parts = {x: team_part(x, ps, p2, strict) for x in G.TEAMS}
    main = pd.concat([parts[x]["main"] for x in G.TEAMS], ignore_index=True)
    tabs = {"W8_MAIN": main, "W8_CELLS": CE.cells(main, parts["U"]["ls"]), "W8_YEARS": pd.concat([parts[x]["years"] for x in G.TEAMS], ignore_index=True),
            "W8_DIST": pd.concat([parts[x]["dist"] for x in G.TEAMS], ignore_index=True), "W8_DX": DX.dx()}
    ins = {k: v for x in G.TEAMS for k, v in parts[x]["ins"].items()}
    ins.update({str(G.P2.relative_to(G.ROOT)): G.sha(G.P2), str(ps.plan.relative_to(G.ROOT)): G.sha(ps.plan)})
    ins.update({str(p.relative_to(G.ROOT)): G.sha(p) for _, _, p, _ in G.PRIOR})
    return tabs, ins


def emit(tabs: dict, rep: str, ins: dict) -> None:
    G.OUT.mkdir(parents=True, exist_ok=True)
    for t, v in G.TABS.items():
        IO.write(G.OUT / (t + ".csv"), G.header(v, t, ins) + IO.body(tabs[t]))
    IO.write(G.REPORT, "".join("<!-- %s -->\n" % ln[2:] for ln in G.header("w8-report-1", "REPORT", ins).splitlines()) + rep)


def main(argv) -> int:
    if not set(argv) & {"--preview", "--write", "--check"}:
        print(__doc__)
        return 2
    strict = "--preview" not in argv
    outs = [G.OUT / (t + ".csv") for t in G.TABS] + [G.REPORT]
    if "--write" in argv and any(p.exists() for p in outs):
        raise SystemExit("выходы уже есть — повторная запись отказана")
    tabs, ins = build(strict)
    rep = DOC.render(tabs)
    if "--preview" in argv:
        print(rep)
        return 0
    if "--check" in argv:
        bad = [t for t in G.TABS if not (G.OUT / (t + ".csv")).exists() or IO.file_body(G.OUT / (t + ".csv")) != IO.body(tabs[t])]
        bad += [] if G.REPORT.exists() and IO.file_body(G.REPORT) == rep else ["REPORT"]
        print("check: %s" % ("ok — файлы совпадают с пересчётом" if not bad else "FAIL: " + ", ".join(bad)))
        return 1 if bad else 0
    emit(tabs, rep, ins)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
