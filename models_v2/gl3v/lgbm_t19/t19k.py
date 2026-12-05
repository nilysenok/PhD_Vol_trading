"""В13-T19K: таблица теста 2019 (отдельный прогон, 4 284 строки) для H22-11.ENS.K и H22-18.ENSK1.K с календарём «как известно на d» + известный ответ со старым календарём.

  python3 -m models_v2.gl3v.lgbm_t19.t19k [--data-root …]     # обучений нет: ряды `data/regen/gl3v_lgbm/t19/h22.t19.s*.parquet` и сохранённые dev-ряды
Выход (`docs/plany/lgbm/t19/`): `T19K.csv`, `T19K_BY_TICKER.csv`, `T19K_CHECKS.csv`, `T19K_KAL_FLAGS.csv`, раздел «В13-T19K» в конце `T19.md` (прежние строки не правятся), журнал чтений `T19K_READS.jsonl`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_t19 import cut, h22, pitk, report as R, score, t19k_md

DOC, DATA = R.DOC, R.DATA
VERS = (("H22-11.ENS", "ENS", "H22-11.ENS.K"), ("H22-18.ENSK1", "ENSK1", "H22-18.ENSK1.K"))
DEV = {"ENS": DATA / "h22m/H22-11.ENS.K.h22.dev.parquet", "ENSK1": DATA / "h22m/H22-18.ENSK1.K.h22.dev.parquet"}
KEY = R.KEY


def m17_of(D: pd.DataFrame, f: np.ndarray, m: np.ndarray) -> tuple:
    """(М17, таблица по бумагам) на строках маски m (d в 2019 году) — свёртка h22: один ряд, QLIKE шкалы О."""
    base = D.loc[m, ["date", "ticker", "rv"]]
    v, _, n, tab = score.m17(score.loss_rows([base.assign(f=np.asarray(f)[m])], "loss"))
    return v, n, tab


def known_answer_old(D, m, run_old: dict, prev: pd.DataFrame, prev_by: pd.DataFrame, chk: list) -> None:
    """Старый календарь тем же кодом = прежние числа T19 (T19.csv, T19_BY_TICKER.csv): М17 по 9 знакам, по бумагам — побитно; размороженный — `m17_common_same_rows`."""
    for ver, key, _ in VERS:
        v, n, tab = m17_of(D, run_old[key][True], m)
        vl, _, _ = m17_of(D, run_old[key][False], m)
        p = prev[prev["version"] == ver].iloc[0]
        ref = prev_by[prev_by["version"] == ver].set_index("ticker")["qlike"]
        dt = float((tab["qlike"] - ref.reindex(tab.index)).abs().max())
        chk.append({"check": f"G1 {ver}: старый календарь, замороженный: М17 {round(v, 9)} против T19.csv {p['m17_t19']}; по бумагам max |Δ|", "max_dln": dt, "n": n,
                    "ok": round(v, 9) == p["m17_t19"] and dt == 0.0})
        chk.append({"check": f"G1 {ver}: старый календарь, размороженный: М17 {round(vl, 9)} против T19.csv (строки общего ряда) {p['m17_common_same_rows']}", "max_dln": vl - p["m17_common_same_rows"], "n": n,
                    "ok": round(vl, 9) == p["m17_common_same_rows"]})


def known_answer_new(D, m, run_new: dict, log: list, chk: list) -> dict:
    """Размороженный pit на 2019 против dev-ряда `.K` (все строки кадра) и против открытого full-ряда (только d в 2019)."""
    opened = {}
    for ver, key, kv in VERS:
        dev = cut.read_dated(DEV[key], ["date", "ticker", "rv", "f"], log=log)
        d, n = R.maxdln(D[KEY].assign(f=run_new[key][False]), dev)
        chk.append({"check": f"G2 {kv}: размороженный pit (новый код) против dev-ряда .K, строки кадра 2017–2019", "max_dln": d, "n": n, "ok": d == 0.0})
        op = pitk.read_open_2019(ver, log)
        d2, n2 = R.maxdln(D.loc[m, KEY].assign(f=np.asarray(run_new[key][False])[m]), op)
        chk.append({"check": f"G2 {kv}: размороженный pit против открытого full-ряда, d в 2019 году", "max_dln": d2, "n": n2, "ok": d2 == 0.0})
        opened[key] = op
    return opened


def main(ext: Path = cut.EXT) -> int:
    log, chk, rows, by, fl = [], [], [], [], []
    prev, prev_by = pd.read_csv(DOC / "T19.csv", float_precision="round_trip"), pd.read_csv(DOC / "T19_BY_TICKER.csv", float_precision="round_trip")
    fresh = h22.fresh()
    P, ext_rows = h22.read_panel(ext, log), h22.read_targets(ext, log)
    D = h22.build_frame(ext, P, fresh, log, ext_rows)
    m = (D["date"].dt.year == cut.Y_TEST).to_numpy()
    (d_old, exp), (d_new, _) = pitk.days_exp("old", ext, log), pitk.days_exp("pit", ext, log)
    old, new = pitk.run_cal(D, P, d_old, exp, ext, log), pitk.run_cal(D, P, d_new, exp, ext, log)
    known_answer_old(D, m, old, prev, prev_by, chk)
    opened = known_answer_new(D, m, new, log, chk)
    for ver, key, kv in VERS:
        v, n, tab = m17_of(D, new[key][True], m)
        vl, _, _ = m17_of(D, new[key][False], m)
        vo = score.m17(score.loss_rows([opened[key]], "loss"))[0]
        p, g = prev[prev["version"] == ver].iloc[0], R.GOALS[22]
        chk.append({"check": f"G3 {kv}: строк теста = {cut.N_TEST}; открытый full-ряд, d в 2019: строк", "max_dln": float("nan"), "n": n, "ok": n == cut.N_TEST == len(opened[key])})
        lvl = next((nm for k, nm in (("0", "цель"), ("2", "+2 %"), ("5", "+5 %")) if v <= score.bar(g, k)), "вне +5 %")
        rows.append({"version": kv, "variant": "слои и календарь заморожены на 2018-12-31, календарь PIT", "h": 22, "n_rows": n, "m17_t19k": round(v, 9), "m17_t19_prev_calendar": p["m17_t19"],
                     "delta_new_minus_prev": round(v - p["m17_t19"], 9) + 0.0, "rows_forecast_changed_2019": int((new[key][True][m] != old[key][True][m]).sum()),
                     "max_dln_new_vs_prev_2019": float(np.abs(np.log(new[key][True][m]) - np.log(old[key][True][m])).max()), "m17_common_unfrozen_pit": round(vl, 9), "m17_common_open_full_2019": round(vo, 9), "m17_common_prev_calendar": p["m17_common_same_rows"],
                     "goal": g, "vs_goal_pct": round(score.vs_goal_pct(v, g), 2), "bar_plus5": round(score.bar(g, "5"), 6), "bar_plus2": round(score.bar(g, "2"), 6), "level": lvl,
                     "status": "пересчитано с календарём PIT"})
        by.append(tab.reset_index().assign(version=kv, qlike_prev=lambda t, ver=ver: t["ticker"].map(prev_by[prev_by["version"] == ver].set_index("ticker")["qlike"])))
        fl.append(pitk.flags(old, new, D, key).assign(версия=kv))
    for _, r in prev[prev["h"].isin([1, 5])].iterrows():  # календарь в h1 / h5 не входит: прежние строки справочно, без пересчёта
        rows.append({"version": r["version"], "variant": r["variant"], "h": r["h"], "n_rows": r["n_rows"], "m17_t19k": r["m17_t19"], "m17_t19_prev_calendar": r["m17_t19"], "delta_new_minus_prev": 0.0,
                     "m17_common_unfrozen_pit": float("nan"), "m17_common_open_full_2019": float("nan"), "m17_common_prev_calendar": r["m17_common_same_rows"], "goal": r["goal"], "vs_goal_pct": r["vs_goal_pct"],
                     "bar_plus5": r["bar_plus5"], "bar_plus2": r["bar_plus2"], "level": r["level"], "status": "прежний T19: календарь не входит, не пересчитывался"})
    bad = cut.reads_problems(log)
    chk.append({"check": "G3 журнал чтений: даты ≤ 2019-12-30, цель ≤ 2020-02-10 только date/ticker/rv; календарь PIT — предикат даты", "max_dln": float("nan"), "n": len(log), "ok": not bad, "note": "; ".join(bad)})
    T, C, B, F = pd.DataFrame(rows), pd.DataFrame(chk), pd.concat(by), pd.concat(fl)
    DOC.mkdir(parents=True, exist_ok=True)
    T.to_csv(DOC / "T19K.csv", index=False)
    B.to_csv(DOC / "T19K_BY_TICKER.csv", index=False)
    C.to_csv(DOC / "T19K_CHECKS.csv", index=False)
    F.to_csv(DOC / "T19K_KAL_FLAGS.csv", index=False)
    (DOC / "T19K_READS.jsonl").write_text(json.dumps({"reads": log}, default=str) + "\n", encoding="utf-8")
    t19k_md.append(DOC / "T19.md", T, C, F)
    print(T.drop(columns=["variant", "status"]).to_string())
    print(F.to_string())
    print(C[["check", "max_dln", "n", "ok"]].to_string())
    return 0 if C["ok"].all() else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="lgbm_t19.t19k")
    ap.add_argument("--data-root", default=str(cut.EXT))
    raise SystemExit(main(Path(ap.parse_args().data_root)))
