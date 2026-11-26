"""T1-FULL: отчётный прогон цикла 1, scope full (2017–2025 + 2026), замороженная спецификация.
python3 -m models_v2.gl3v.t1.full [--dry-run | --report | --check]   (без флагов: регистрация → расчёт → таблицы → отчёт)
Ряды: К0 (diss), FINAL (К1 + К5a из phaseB_chain.csv), К3c = FINAL + поправка К3c — ДИАГНОСТИКА (К3 не принята правилом; вопрос класса A).
Результат — «исследовательский результат, не подтверждение» (протокол разд. 25)."""
from __future__ import annotations

import argparse
import json
import sys
import warnings

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, stats, wf
from models_v2.gl3v.t1 import cycle, engine, runner, spec

warnings.filterwarnings("ignore", message=".*matmul.*")
H3, SC = runner.H3, "full"
DOC = cycle.DOCS / "C1_FULL.md"
TAB = engine.OUT  # новые файлы *full*
PFX = "T1-FULL-"
PRINT = {1: 0.5241, 5: 0.7958, 22: 0.9608}
NAMES = ["K0", "FINAL", "K3c"]
METHODS = {"simple": "простое (пул строк)", "nw": "NW дневной ряд, лаг max(h−1,1)", "dk": "Дрисколл–Край, лаг max(h−1,1)"}


def final_cfg() -> dict:
    """FINAL цепочки dev (phaseB_chain.csv); обязано совпасть с замороженным {К1, К5a} на всех h."""
    ch = pd.read_csv(cycle.DOCS / "phaseB_chain.csv").query("stage=='FINAL'")
    ons = {json.dumps(json.loads(v), sort_keys=True) for v in ch["variant"]}
    frozen = json.dumps({"K1": "K1", "K5": "K5a"}, sort_keys=True)
    if ons != {frozen}:
        raise SystemExit(f"FINAL цепочки {ons} ≠ замороженной спецификации {frozen}")
    return spec.compose(json.loads(frozen))


def specs() -> dict:
    f = final_cfg()
    return {"K0": ({}, "select"), "FINAL": (f, "full"), "K3c": ({**f, "k3": "c"}, "diag")}


def n_steps() -> int:
    return 1 + len(wf.STEPS[SC])  # warm-up 2016 + 2017…2026 (freq Y)


def dry_run() -> int:
    print("T1-FULL --dry-run: ничего не считается и не регистрируется")
    for n, (cfg, role) in specs().items():
        full = engine.cfg_full(cfg)
        done = [(engine.OUT / f"{PFX}{n}_h{h}.parquet").exists() for h in H3]
        print(f"{PFX}{n} [{role}] cfg={json.dumps(full, default=str)} h={list(H3)} шагов обучения на ряд={n_steps()} уже посчитан={done}")
    print(f"всего рядов {len(NAMES) * len(H3)}, обучений ≤ {len(NAMES) * len(H3) * n_steps()} (К3c берёт базу FINAL из кэша процесса); scope {SC}")
    return 0


def frames() -> dict:
    return {h: {n: engine.for_eval(pd.read_parquet(engine.OUT / f"{PFX}{n}_h{h}.parquet")) for n in NAMES} for h in H3}


def aligned(h: int) -> pd.DataFrame:
    return evalq.align(frames()[h])


def compute() -> None:
    sp = specs()
    for h in H3:  # регистрация всех пар ДО первого расчёта
        for n, (cfg, role) in sp.items():
            runner.register(PFX + n, cfg, h, SC, role)
    for h in H3:
        for n, (cfg, role) in sp.items():
            runner.run(PFX + n, cfg, h, SC, role)
    for h in H3:  # ворота G5: К0 full = печать диссертации
        d1 = float(evalq.d1(aligned(h), ["K0"]).iloc[0])
        if round(d1, 4) != PRINT[h]:
            raise SystemExit(f"К0 full h={h}: D1 {d1:.6f} ≠ печать {PRINT[h]}")


def tables() -> dict:
    t = {k: [] for k in ("sum", "year", "tick", "dm")}
    for h in H3:
        L = aligned(h)
        assert L["date"].max() <= pd.Timestamp("2026-02-27")
        s = evalq.table(L, NAMES).rename_axis("series").reset_index()
        s["h"], s["vs_K0_D1_%"] = h, [evalq.rel_adv(r.D1, s.loc[0, "D1"]) for r in s.itertuples()]
        t["sum"].append(s)
        y = evalq.by_year(L, NAMES).T
        y["h"] = h
        t["year"].append(y.rename_axis("series").reset_index())
        k = evalq.by_ticker(L, NAMES)
        k["h"] = h
        t["tick"].append(k.reset_index())
        La = L[L["year"] <= 2025]
        for n in ("FINAL", "K3c"):
            d = stats.dm(La, "K0", n, h)
            for m in METHODS:
                t["dm"].append({"h": h, "alt": n, "method": m, "T": d["T"] if m != "simple" else d["n"], "mean_diff": d["mean_diff"],
                                "t": d[m]["t"], "p1": d[m]["p1"], "p2": d[m]["p2"]})
        d = stats.dm(La, "FINAL", "K3c", h)
        for m in METHODS:
            t["dm"].append({"h": h, "alt": "K3c vs FINAL", "method": m, "T": d["T"] if m != "simple" else d["n"], "mean_diff": d["mean_diff"],
                            "t": d[m]["t"], "p1": d[m]["p1"], "p2": d[m]["p2"]})
    out = {k: pd.concat(v, ignore_index=True) if k != "dm" else pd.DataFrame(v) for k, v in t.items()}
    dm = out["dm"]
    dm["p_holm3"], dm["p_holm6"] = np.nan, np.nan
    for m in METHODS:
        for n in ("FINAL", "K3c", "K3c vs FINAL"):
            ix = dm.index[(dm["method"] == m) & (dm["alt"] == n)]
            dm.loc[ix, "p_holm3"] = stats.holm(dm.loc[ix, "p1"].to_numpy())
        ix = dm.index[(dm["method"] == m) & dm["alt"].isin(["FINAL", "K3c"])]
        dm.loc[ix, "p_holm6"] = stats.holm(dm.loc[ix, "p1"].to_numpy())
    return out


def write_tables(t: dict) -> None:
    for k, df in t.items():
        df.to_csv(TAB / f"T1_full_{k}.csv", index=False)


def read_tables() -> dict:
    return {k: pd.read_csv(TAB / f"T1_full_{k}.csv") for k in ("sum", "year", "tick", "dm")}


def md(df: pd.DataFrame, f: dict | None = None) -> str:
    f = f or {}
    out = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("—" if pd.isna(r[c]) else (f[c](r[c]) if c in f else (r[c] if isinstance(r[c], str) else f"{r[c]:.4g}"))
                                     for c in df.columns) + " |")
    return "\n".join(out)


def build(t: dict) -> str:
    f4, f2 = (lambda x: f"{x:.4f}"), (lambda x: f"{x:+.2f}")
    s = ["# C1_FULL — T1, HAR-J, цикл 1, scope full (2017–2025 + 2026), шкала О", "",
         "**Исследовательский результат, не подтверждение.** Период 2022–2026 уже просмотрен (протокол разд. 25; два открытия 26.10): "
         "числа годятся только как диагностика следующего цикла и записываются как просмотр. Спецификация заморожена по dev "
         "(FINAL = К1 + К5a, `phaseB_chain.csv`); ничего не подбиралось на full.", "",
         "**К3c — диагностика, не кандидат:** К3 не принята правилом карточки (условие 6, контроль C-К3a); включение поправки "
         "вопреки правилу — вопрос класса A у владельца. Ряд К3c = FINAL + множитель К3c.", "",
         "Таблица сгенерирована `python3 -m models_v2.gl3v.t1.full --report` из `data/regen/gl3v/T1/T1_full_*.csv`; К0 — режим `diss`, "
         "ворота: D1 2017–2025 К0 = 0,5241 / 0,7958 / 0,9608 (печать диссертации). Δ = (1 − Q_A/Q_К0)·100 %, положительное — лучше К0.", "",
         "## 1. D1 (2017–2025), D2, 2026 отдельно", ""]
    for h in H3:
        s += [f"### h = {h}", "", md(t["sum"].query("h==@h").drop(columns="h"),
                                    {"D1": f4, "D2": f4, "Y2026": f4, "n": lambda x: f"{int(x)}", "vs_K0_D1_%": f2}), ""]
    s += ["## 2. По годам (средний QLIKE; 2026 — неполный год, отдельно, в D1/D2 не входит)", ""]
    for h in H3:
        s += [f"### h = {h}", "", md(t["year"].query("h==@h").drop(columns="h"), {c: f4 for c in t["year"].columns if c.isdigit()}), ""]
    s += ["## 3. По бумагам (QLIKE, пул 2017–2025)", ""]
    for h in H3:
        d = t["tick"].query("h==@h").drop(columns="h")
        s += [f"### h = {h}", "", md(d, {n: f4 for n in NAMES}), ""]
    s += ["## 4. DM против К0, 2017–2025 (односторонний p: альтернатива лучше; нормальное N(0,1))", "",
          "Способы L0 (`common/stats`): " + "; ".join(f"`{k}` — {v}" for k, v in METHODS.items()) + ". p_holm3 — Холм по трём горизонтам "
          "внутри способа и ряда; p_holm6 — справочно, Холм по шести (FINAL и К3c вместе). Строка «K3c vs FINAL» — вклад поправки "
          "над FINAL (диагностика, без p_holm6).", "",
          md(t["dm"], {"T": lambda x: f"{int(x)}", "mean_diff": lambda x: f"{x:.5f}", "t": lambda x: f"{x:+.2f}", "p1": f4, "p2": f4, "p_holm3": f4, "p_holm6": f4}), ""]
    s += ["## 5. Оговорки", "",
          "- Один прогон full цикла 1 по разрешению дирижёра; повторов и подбора нет. Реестр: 9 пар `T1-FULL-*` (scope full), регистрация до расчёта.",
          "- 2026 — неполный год (панель до 2026-02-27, цели t⁺ в пределах отсечки), дат мало; QLIKE 2026 чувствителен к отдельным дням.",
          "- DM — по строкам 2017–2025; зависимость между бумагами учтена только в NW по дневному среднему и в Дрисколле–Крае; "
          "простое t по пулу строк оптимистично (как в диссертации).", ""]
    return "\n".join(s) + "\n"


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(add_help=False)
    for f in ("--dry-run", "--report", "--check"):
        ap.add_argument(f, action="store_true")
    a = ap.parse_args(argv)  # неизвестный флаг: код 2 до любой записи
    if a.dry_run:
        return dry_run()
    if a.check:
        ok = DOC.read_text() == build(read_tables())
        print("full: отчёт", "ok (файл = генератор)" if ok else "FAIL")
        return 0 if ok else 1
    if not a.report:
        compute()
        write_tables(tables())
    DOC.write_text(build(read_tables()))
    print("записано", DOC.name)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
