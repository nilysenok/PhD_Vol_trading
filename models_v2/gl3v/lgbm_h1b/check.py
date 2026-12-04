"""`--check` и `--check-bounds`: ничего не обучают и не пишут. Известные ответы границ TR и PIT-поправки, ключи записанных рядов, границы dev, журнал."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h1a import feats, guard, shift
from models_v2.gl3v.lgbm_h1b import calib, run, tr
from models_v2.gl3v.t3 import eng

EXPECT = {"REPRO": 3, "VOLTR": 3, "BOTHTR": 3, "CRNG": 20}  # рядов; шагов на ряд — 5


def series_files() -> list:
    return sorted(run.OUT.glob("*.s4?.json")) if run.OUT.exists() else []


def synthetic_pairs() -> pd.DataFrame:
    d = pd.bdate_range("2014-01-01", "2021-12-30")
    return pd.DataFrame({"date": d[:-1], "tp": d[1:], "ticker": "A"}).reset_index(drop=True)


def split_problems() -> list:
    """Честный шаг TR на синтетических парах 2014–2021 чист для всех Y; пары по d вместо t⁺ в финальной модели (мутант) — ловятся."""
    pr, sp, bad = synthetic_pairs(), run.w1a.spec(), []
    for Y in guard.YEARS:
        fit, es, test, ref = eng.make_split(pr, Y, sp)
        bad += [f"{Y}: {p}" for p in tr.split_problems(pr, fit, es, ref, test, Y)]
        by_d = pr.index[pr["date"] <= pd.Timestamp(Y - 1, 12, 31)].to_numpy()
        if not tr.split_problems(pr, fit, es, by_d, test, Y) or not tr.split_problems(pr, fit, es, np.union1d(ref, test[:5]), test, Y):
            bad.append(f"{Y}: мутант границы обучения не пойман")
    return bad


def synthetic_problems() -> list:
    bad = [f"calib: {p}" for p in calib.pit_problems()] + [f"split: {p}" for p in split_problems()]
    lg = shift.lags()
    if len(lg) != 20 or lg[0] != 252 or len(set(lg)) != 20:
        bad.append(f"лаги контроля: {lg}")
    return bad


def keys_problems(ext: Path) -> list:
    """Ключ каждого записанного ряда пересчитывается из текущих спецификации, кода, данных и признаков (без обучения)."""
    bad = []
    run.w1a.use_root(ext)
    F = pd.read_parquet(run.FEAT) if series_files() else None
    for js in series_files():
        m = json.loads(js.read_text())
        fp = feats.fingerprint(F, m["cols"]) if m["cols"] else "none"
        if m["key"] != run.key_of(m["cfg"], m["seed"], m["kind"], m["cols"], m["lag"], fp):
            bad.append(f"{js.name}: ключ не совпал (спецификация, код, данные или признаки изменены)")
    return bad


def run_check(ext: Path) -> int:
    bad = synthetic_problems() + keys_problems(ext)
    print(f"--check: границы TR, PIT-поправка, лаги контроля, ключи {len(series_files())} рядов; замечаний: {bad or 0}")
    return 1 if bad else 0


def bounds() -> int:
    """G4/G7: t⁺ ≤ 2021-12-30, шаги 2017–2021, ни одной даты после 2021-12-30; запретные пути не читаются."""
    bad, tmax = [], pd.Timestamp("1900-01-01")
    for js in series_files():
        m = json.loads(js.read_text())
        tmax = max(tmax, pd.Timestamp(m["t_plus_max"]))
        if sorted(s["year"] for s in m["steps"]) != list(guard.YEARS):
            bad.append(f"{js.name}: шаги {[s['year'] for s in m['steps']]}")
        for p in (js.with_suffix(".parquet"), js.with_name(js.name.replace(".s4", ".es.s4")).with_suffix(".parquet")):
            if p.exists():
                col = pd.to_datetime(pd.read_parquet(p, columns=["date"])["date"])
                if col.max() > pd.Timestamp("2021-12-30"):
                    bad.append(f"{p.name}: дата > 2021-12-30")
        if m["kind"] == "tr" and any(s.get("max_tp_ref", "0") > "2021-12-30" for s in m["steps"]):
            bad.append(f"{js.name}: обучение TR с t⁺ > 2021-12-30")
    print(f"рядов {len(series_files())}; max t⁺ {tmax.date()}; шаги 2017–2021; отложенная выборка с {guard.FWD_FROM.date()} не читается; нарушений: {bad or 0}")
    return 1 if (bad or tmax > pd.Timestamp("2021-12-30")) else 0


def journal_counts() -> pd.Series:
    j = pd.read_csv(run.OUT / "JOURNAL.csv")
    j["group"] = j["cfg"].str.replace(r"\d+$", "", regex=True)
    return j.groupby("group")["n_trainings"].sum()


def journal_cmd() -> int:
    if not (run.OUT / "JOURNAL.csv").exists():
        print("журнала нет")
        return 1
    g = journal_counts()
    print(g.to_string(), f"\nвсего обучений: {int(g.sum())}; ожидается 15 + 15 + 15 + 100 = 145")
    return 0 if int(g.sum()) == 145 and all(int(g.get(k, 0)) == 5 * v for k, v in EXPECT.items()) else 1
