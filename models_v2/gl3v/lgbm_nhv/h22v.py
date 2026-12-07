"""h22 (версия без сигнала H22-11.ENS): валидация 2018 вида (N | P | O | PO) как печатает `lgbm_nh22.runners.run_t19` («валидация 2018»): члены F3 и MON шагов 2017 и 2018
(`lgbm_nh22.fit.fit_step`: обучение ≤ 31.12.(Y−2), без остановки), слои версии PIT на кадре 2017–2018 (`lgbm_t19.h22.ens(freeze=False)`), оценка — строки 2018 года с целью ≤ 31.12.2018.
Опора строк 2018 года — файл прогона. Входы — дата ≤ 2018-12-31 (предикат при чтении); календарь «как известно на d» — строки с датой < 2019-01-01. K1 (версия с сигналом) не считается.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import anchors, load
from models_v2.gl3v.lgbm_h22g import frame as Fr, window as WG
from models_v2.gl3v.lgbm_h22m import window as WM
from models_v2.gl3v.lgbm_irao import probe as P
from models_v2.gl3v.lgbm_nh22 import fit as FT, fullpanel, spec as S, sup as SU
from models_v2.gl3v.lgbm_nhv import guard, spec
from models_v2.gl3v.lgbm_t19 import cut, h22, score
from models_v2.gl3v.t3 import c2final

YEARS = (2017, 2018)


def load_inputs(ext: Path, log: list) -> tuple:
    """(pr, X, y, cols, опора на строках пар, панель RV, дни торгов, экспирации): всё с датой < 2019-01-01."""
    pr, X, y, cols = fullpanel.build_matrix(ext, spec.VAL_LAST)
    log.append({"file": "features_all + features_pit_v3", "until": str(spec.UNTIL.date()), "max_date": str(pr["date"].max().date()), "max_tp": str(pr["tp"].max().date())})
    guard.check_loaded(pr, "пары h22")
    op = guard.read_opora(spec.opora_general(22), spec.opora_run(22), SU.COLS, log)
    sup = SU.align(pr, op, spec.VAL_LAST)
    Pn = cut.read_dated(Path(ext) / load.PANEL, ["date", "ticker", "rv"], until=spec.UNTIL, log=log)
    Pn = Pn[Pn["ticker"].isin(load.TICKERS)].reset_index(drop=True)
    guard.check_loaded(Pn, "панель RV h22")
    d = Fr._read_csv_until(WM.CAL_PIT, spec.UNTIL, True, parse_dates=["date", "known_from", "known_to"])
    days = d[d["trading"] == 1][["date", "known_from", "known_to"]].sort_values(["date", "known_from"], kind="stable").reset_index(drop=True)
    e = Fr._read_csv_until(Path(ext) / WG.CAL_EXPS, spec.UNTIL, True, parse_dates=["date", "known_from", "known_to"])
    log += [{"file": str(WM.CAL_PIT), "until": str(spec.UNTIL.date()), "max_date": str(days["date"].max().date())}, {"file": WG.CAL_EXPS, "until": str(spec.UNTIL.date()), "max_date": str(e["date"].max().date())}]
    return pr, X, y, cols, sup, Pn, days, e.reset_index(drop=True)


def train_members(vid: str, W: tuple, seeds=spec.SEEDS) -> tuple:
    """({(член, зерно): кадр (date, ticker, rv, f) строк шагов 2017 и 2018}, мета обучений). Обучающие пары шага Y — цель ≤ 31.12.(Y−2) (≤ 31.12.2017 проверяется)."""
    pr, X, y, cols, sup = W[:5]
    vid = S.BASE if vid == "N" else vid  # N — вид без опоры (в пакете круга 2 он называется `base`)
    out, meta = {}, []
    for m in S.MEMBERS:
        for s in seeds:
            parts = []
            for Y in YEARS:
                r = FT.fit_step(m, vid, pr, X, y, cols, Y, s, sup, 0, cut=None)
                if pd.Timestamp(r["meta"]["max_tp_fit"]) > guard.TRAIN_MAX:
                    raise guard.GuardError(f"h22 {vid} {m} s{s} y{Y}: обучающая пара с целью {r['meta']['max_tp_fit']}")
                te = P.split(pr, Y)[2]
                parts.append(pr.loc[te, ["date", "ticker"]].assign(rv=pr.loc[te, "y"].to_numpy(), f=P.f_of(r["raw"])))
                meta.append(r["meta"])
            out[(m, s)] = pd.concat(parts, ignore_index=True)
    return out, meta


def frame(Pn: pd.DataFrame, got: dict, seeds: tuple) -> pd.DataFrame:
    """Кадр слоёв по образцу `lgbm_t19.h22.build_frame`: F3 и MON (геометрическое среднее зёрен `seeds`), якоря и t⁺ по панели ≤ 2018-12-31; строка без t⁺ — отказ."""
    cut.check_panel(Pn)
    A = anchors.roll_anchors(Pn).drop(columns="rv")
    T = anchors.pairs_of(Pn)[["date", "ticker", "tp", "y"]]
    f3 = c2final.geo([got[("F3", s)] for s in seeds])
    D = f3.rename(columns={"f": "f3"}).merge(A, on=["date", "ticker"], how="left", validate="one_to_one").merge(T, on=["date", "ticker"], how="left", validate="one_to_one")
    if D["tp"].isna().any() or not np.allclose(D["rv"], D["y"], rtol=1e-12):
        raise SystemExit("отказ: кадр h22: строка без t⁺ в панели ≤ 2018-12-31 или факт ≠ RV панели дня t⁺")
    D = D[D["rv"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True)
    idx = pd.MultiIndex.from_frame(D[["date", "ticker"]])
    for s in cut.SEEDS:  # столбцы m42…m44 (у режима одного зерна — значения этого зерна): слои читают `mon`
        k = s if s in seeds else seeds[0]
        v = got[("MON", k)].set_index(["date", "ticker"])["f"].reindex(idx).to_numpy()
        if not np.isfinite(v).all():
            raise SystemExit("отказ: ключи ряда MON не совпали с рядом F3")
        D[f"m{s}"] = v
    D["mon"] = np.exp(np.mean([np.log(D[f"m{s}"]) for s in seeds], axis=0))
    D["yr"] = D["date"].dt.year
    guard.check_loaded(D, "кадр h22")
    return D


def m17_of(D: pd.DataFrame, f: np.ndarray) -> tuple:
    """(М17, строк) на строках валидации 2018 (дата 2018, цель ≤ 31.12.2018): свёртка h22 — один ряд, QLIKE шкалы О."""
    vm = guard.val_mask(D)
    guard.check_val(D[vm], "валидация h22")
    base = D.loc[vm, ["date", "ticker", "rv"]].assign(f=np.asarray(f)[vm])
    v, _, n, _ = score.m17(score.loss_rows([base], "loss"))
    return float(v), int(n)


def run_view(vid: str, W: tuple, seeds=spec.SEEDS) -> dict:
    """{'m17', 'rows', 'by_seed', 'meta'}: ансамбль зёрен и каждое зерно отдельно (слои считаются заново на каждом)."""
    pr, X, y, cols, sup, Pn, days, exp = W
    got, meta = train_members(vid, W, seeds)
    out = {"meta": meta, "by_seed": {}}
    for key, ss in (("all", seeds),) + tuple((int(s), (s,)) for s in seeds):
        D = frame(Pn, got, tuple(ss))
        _, ens = h22.ens(D, Pn, days, exp, False)
        v, n = m17_of(D, ens)
        if key == "all":
            out.update(m17=v, rows=n)
        else:
            out["by_seed"][key] = v
    return out
