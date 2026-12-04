"""Сборка результата листа В3-H1B из записанных рядов (обучений нет): воспроизведение `T3c10.TR` (G3), TR-версии цепочек, H1-5 на цепочках, контроль (е) для диапазона, итог по цепочкам.

Правила объявлены до счёта (`GATES.md`, карточки H1-2, H1-4, H1-5, PORYADOK разд. 1): слагаемое 0,5 %, добавка TR ≥ 0,3 %, ворота цепочки 1,5 %;
(ж): TR лучше своей цепочки и в 2020 году не хуже −1,5 % к ней. Эффект — геометрическое среднее зёрен (как лист H1A, `metrics.compare`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h1a import guard, metrics, shift
from models_v2.gl3v.lgbm_h1a import report as rep
from models_v2.gl3v.lgbm_h1b import calib, run

THR_ADD, TOL_REPRO, DEC = 0.3, 1e-6, run.ROOT / "docs/otchety/gl3v/T3/C10/C10_DECISIONS.json"
IDX_2020 = list(guard.YEARS).index(2020)
CHAINS = {"BOTH": "с диапазоном (+ оба)", "VOL": "без диапазона (+ объём)"}


def load_tr(cfg: str) -> tuple:
    """(кадры теста с t⁺ по зёрнам, ES-прогнозы по зёрнам)."""
    return [metrics.read(run.path(cfg, s)) for s in run.SEEDS], [metrics.read(run.path(cfg, s, True)) for s in run.SEEDS]


def saved_tr(ext: Path) -> tuple:
    d = ext / "data/regen/gl3v/T3"
    return ([metrics.read(d / f"T3c10.TR.h1.s{s}.parquet") for s in run.SEEDS], [metrics.read(d / f"T3c10.TR.h1.es.s{s}.parquet") for s in run.SEEDS])


def _dmax(a: pd.DataFrame, b: pd.DataFrame, col: str, keys: list) -> float:
    a, b = a.sort_values(keys).reset_index(drop=True), b.sort_values(keys).reset_index(drop=True)
    if not all(a[k].equals(b[k]) for k in keys):
        raise RuntimeError("ключи рядов расходятся")
    return float(np.abs(np.log(a[col].to_numpy(float)) - np.log(b[col].to_numpy(float))).max())


def repro(ext: Path = guard.EXT) -> dict:
    """G3: свой проход без признаков против сохранённого `T3c10.TR`: прогнозы, ES-прогнозы, М17 по вариантам КЛ, выбор (24)."""
    raw, es = load_tr("REPRO")
    sraw, ses = saved_tr(ext)
    rows, pick = calib.rows_dev(raw, es)
    dec = {r["variant"]: r["M17"] for r in next(x for x in json.loads(DEC.read_text())["decisions"] if x["id"] == "TR")["cal_rows"]}
    d_m17 = {r["variant"]: abs(r["M17"] - dec[r["variant"]]) for r in rows}
    out = {"max_dln_f": max(_dmax(a, b, "f", ["ticker", "date"]) for a, b in zip(raw, sraw)),
           "max_dln_fes": max(_dmax(a, b, "f_es", ["ticker", "date", "step"]) for a, b in zip(es, ses)),
           "m17_kl1": {r["variant"]: r["M17"] for r in rows}["KL1"], "m17_saved_kl1": dec["KL1"], "diff": d_m17, "pick": pick}
    out["ok"] = d_m17["KL1"] <= TOL_REPRO and pick == "KL1"
    return out


def ensemble(chain: dict, tr_fin: dict) -> dict:
    """H1-5: ln F = ½ ln F_цепочки + ½ ln F_TR по парам зёрен; кадры выровнены по ключам."""
    out = {}
    for s in chain:
        a, b = (chain[s].sort_values(["ticker", "date"]).reset_index(drop=True), tr_fin[s].sort_values(["ticker", "date"]).reset_index(drop=True))
        if not (a["date"].equals(b["date"]) and a["ticker"].equals(b["ticker"])):
            raise RuntimeError(f"seed {s}: ключи расходятся")
        out[s] = a.assign(f=np.exp(0.5 * np.log(a["f"]) + 0.5 * np.log(b["f"])))
    return out


def vs_chain(r_chain: dict) -> dict:
    return {"gain_chain": r_chain["gain"], "years_better_chain": r_chain["years_better"], "worst_year_chain": r_chain["worst_year"],
            "year_gain_chain": r_chain["year_gain"], "tickers_better_chain": r_chain["tickers_better"], "p_dm_chain": r_chain["p_dm"],
            "seed_gain_chain": r_chain["seed_gain"]}


def version_row(name: str, base: dict, chain: dict, cand: dict, p_ctrl) -> dict:
    """Строка версии: эффект к F2f и к своей цепочке; условия (а)–(д); (е) — контроль признаков цепочки (наследуется); добавка ≥ 0,3 % и (ж)."""
    r, rc = metrics.compare(base, cand), metrics.compare(chain, cand)
    r.update(vs_chain(rc))
    r["cond"] = metrics.conditions(r, p_ctrl=p_ctrl)
    r["cond"]["add"] = bool(rc["gain"] >= THR_ADD)
    r["cond"]["zh"] = bool(rc["gain"] > 0 and rc["year_gain"][IDX_2020] >= -1.5)
    r["cfg"], r["p_ctrl"] = name, p_ctrl
    return r


def chain_block(g: str, base: dict, ext: Path) -> dict:
    crow = rep.config_row(g, base, True)
    chain = rep.load(g)
    raw, es = load_tr(g + "TR")
    rows, pick = calib.rows_dev(raw, es)
    fin, k1p = calib.final(raw, es, pick), calib.final(raw, es, "K1p")
    tr_row = version_row(g + "+TR", base, chain, fin, crow["p_ctrl"])
    tr_row.update(pick=pick, cal_rows=rows, m17_k1p=metrics.compare(base, k1p)["m17"], gain_k1p=metrics.compare(base, k1p)["gain"])
    en_row = version_row(g + "+H1-5", base, chain, ensemble(chain, k1p), crow["p_ctrl"])
    en_row["cond"].pop("zh")  # у H1-5 нет (ж) и нет (е): признаков нет (карточка H1-5)
    en_row["cond"].pop("e")
    en_row["p_ctrl"] = None
    return {"chain": crow, "tr": tr_row, "ens": en_row}


def accepted(r: dict) -> bool:
    """Все условия версии выполнены (None — не выполнено/не посчитано)."""
    return all(v is True for v in r["cond"].values())


def control_rng(base: dict) -> dict:
    """Контроль (е) H1-2: 20 реализаций сдвига `lx`, `lx5` (те же лаги и seed, что в H1A), зерно 42; p = (1 + #{контроль ≥ реальный}) / 21."""
    r = rep.config_row("RNG", base, False)
    real = metrics.seed_gain(base, metrics.read(run.w1a.series_path("RNG", 42)), 42)
    cg = [metrics.seed_gain(base, metrics.read(run.path(run.ctrl_cfg(k), 42)), 42) for k in range(shift.N_REAL)]
    r["p_ctrl"], r["ctrl"] = metrics.control_p(real, cg), {"real42": real, "gains": cg, "lags": shift.lags()}
    r["cond"] = metrics.conditions(r, p_ctrl=r["p_ctrl"])
    return r


def pick_best(block: dict) -> dict:
    """Лучшая по М17 dev среди принятых версий цепочки: цепочка; цепочка + TR (H1-4); цепочка × TR (H1-5)."""
    cands = [("цепочка", block["chain"])]
    cands += [(n, block[k]) for n, k in (("+ TR (H1-4)", "tr"), ("× TR (H1-5)", "ens")) if accepted(block[k])]
    n, r = min(cands, key=lambda x: x[1]["m17"])
    return {"name": n, "m17": r["m17"], "gain": r["gain"], "gate": bool(r["gain"] >= metrics.THR_GATE), "all": {a: b["m17"] for a, b in cands}}


def build(ext: Path = guard.EXT) -> dict:
    base = rep.load("BASE")
    blocks = {g: chain_block(g, base, ext) for g in CHAINS}
    return {"repro": repro(ext), "rng": control_rng(base), "blocks": blocks, "best": {g: pick_best(b) for g, b in blocks.items()},
            "m17_base": blocks["BOTH"]["chain"]["m17_base"]}
