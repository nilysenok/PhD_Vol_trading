"""h1: валидация 2018 вида (N | P | O | PO) как печатает `lgbm_nh1.gate._t19` («валидация 2018»): шаг 2018 (обучение ≤ 31.12.2016, остановка и K1p — блок 2017), без до-обучения,
цепочка RG4 + K1p и TR + K1p, ансамбль ½ + ½ (`lgbm_h1f.pipe`), версия H1-5.OBA; опора строк 2018 года — файл прогона. Входы — строки с датой < 2019-01-01 (предикат при чтении);
шаг 2019 не запускается: его блок 2018 — вход остановки, а цели 2019 года не читаются.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import rng, vol
from models_v2.gl3v.lgbm_h1f import access, pipe
from models_v2.gl3v.lgbm_h1f import spec as S
from models_v2.gl3v.lgbm_nh1 import design, spec as S1, steps, support
from models_v2.gl3v.lgbm_nhv import guard, spec
from models_v2.gl3v.lgbm_t19 import score as t19score
from models_v2.gl3v.t3 import c2core, eng


def _features(c: S.Cand, panel: pd.DataFrame, ext: Path, log: list) -> pd.DataFrame:
    F = vol.volume_feats(panel)
    if c.bars:
        bars = []
        for k, t in enumerate(data.TICKERS):
            b = rng.load_bars(Path(ext), t, spec.UNTIL)
            log.append({"file": f"bars/{t}", "begin_until": str(spec.UNTIL.date()), "rows": int(len(b)), "max_begin": str(b["begin"].max())})
            bars.append(rng.lx_feats(b, k).assign(ticker=t))
        F = F.merge(pd.concat(bars, ignore_index=True), on=["date", "ticker"], how="left", validate="one_to_one")
    F = F[["date", "ticker"] + list(c.names)].sort_values(["ticker", "date"]).reset_index(drop=True)
    guard.check_loaded(F, "таблица признаков h1")
    return F


def load(ext: Path, log: list) -> tuple:
    """(inp, X2, sp, опора на строках пар): панель, признаки и бары — дата < 2019-01-01; опора — по правилу карточки (`guard.read_opora`)."""
    c, sp = S1.BASE, pipe.spec_full()
    with access.source(Path(ext), spec.UNTIL) as sh:
        inp = c2core.matrix2(1, sp["feat"], "ln", "dev")
        panel = data.load("dev", "diss")
    log.extend(sh.calls)
    guard.check_loaded(inp[0], "пары h1")
    guard.check_loaded(panel, "панель h1")
    X2 = pipe.matrix(c, inp, _features(c, panel, ext, log))
    op = guard.read_opora(spec.opora_general(1), spec.opora_run(1), S1.SUP_COLS, log)
    al = support.align(inp[0], op)
    support.check_pit(al)
    return inp, X2, sp, al


def run_view(W: tuple, view: str, threads: int = 3) -> dict:
    """Шаг 2018 вида: ряды по зёрнам ('val' — кадры строк валидации 2018 после K1p и ансамбля), мета обучений."""
    inp, X2, sp, al = W
    inp_v, X = design.apply(view, inp, X2, al)
    pr = inp_v[0]
    fit = eng.make_split(pr, 2018, sp)[0]
    guard.check_train(pr, fit[inp_v[4][fit]])
    mine = steps.run(inp_v, X, sp, (2018,), threads, False)
    tp = mine["tr_raw"][42][["date", "ticker", "tp"]].drop_duplicates(["date", "ticker"])
    val = []
    for f in mine["ens"].values():
        f = f.drop(columns=[c for c in ("tp",) if c in f.columns]).merge(tp, on=["date", "ticker"], how="left", validate="one_to_one")
        f = f[guard.val_mask(f)].reset_index(drop=True)
        guard.check_val(f, "валидация h1")
        val.append(f)
    return {"val": val, "meta": mine["meta"]}


def summarize(res: dict, seeds=spec.SEEDS) -> dict:
    """М17 валидации 2018 (ансамбль зёрен, как `--t19`: свёртка «geo»), по зёрнам, строк."""
    L = t19score.loss_rows(res["val"], "geo")
    m, _, n, _ = t19score.m17(L)
    by = {int(s): float(t19score.m17(t19score.loss_rows(f, "geo"))[0]) for s, f in zip(seeds, res["val"])}
    return {"m17": float(m), "rows": int(n), "by_seed": by, "max_tp_fit": {int(s): res["meta"][s]["tr"][0].get("max_tp_fit") for s in seeds}}
