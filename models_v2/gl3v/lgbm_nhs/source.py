"""Готовые ряды баз `D` и `P` и опора строки. Читаются только dev-ряды (дата цели ≤ 31.12.2021) и строки опоры с датой ≤ границы; обучений нет.

База — `Base`: кадры зёрен (date, ticker, rv, tp, F, f; у h1 и h22 один кадр) и, у h22, поправка K1 `g2` (в уровнях, по строкам кадра).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nhs import spec

KEYS = ["date", "ticker"]


class Refusal(Exception):
    """Отказ до счёта: нет опоры на оценочной строке, ключи не сошлись, дата позже предела."""


@dataclass
class Base:
    h: int
    frames: list
    g2: np.ndarray | None = None
    label: str = ""
    meta: dict = field(default_factory=dict)


def read_opora(h: int, upto: pd.Timestamp, path=None) -> pd.DataFrame:
    """date, ticker, tp, f опоры; строки с датой позже `upto` не читаются (предикат при чтении)."""
    if upto > spec.LIMIT:
        raise Refusal(f"граница чтения {upto.date()} позже предела блока")
    return pd.read_parquet(path or spec.opora_path(h), columns=["ticker", "date", "tp", "f"], filters=[("date", "<=", upto)])


def attach(frame: pd.DataFrame, op: pd.DataFrame, own_tp: bool) -> pd.DataFrame:
    """Кадр + f опоры той же бумаги и даты. Каждая оценочная строка обязана иметь опору; дата цели — своя (h22) или опоры (после сверки у h5)."""
    m = frame.merge(op.rename(columns={"tp": "tp_op"}), on=KEYS, how="left", validate="many_to_one")
    if len(m) != len(frame) or not np.array_equal(m["ticker"].to_numpy(), frame["ticker"].to_numpy()):
        raise Refusal("слияние с опорой изменило строки кадра")
    if not np.isfinite(m["f"].to_numpy(float)).all():
        raise Refusal(f"на {int((~np.isfinite(m['f'].to_numpy(float))).sum())} оценочных строках нет опоры (f)")
    if own_tp:
        out = m
    else:
        if "tp" in m and not (pd.to_datetime(m["tp"]).to_numpy() == m["tp_op"].to_numpy()).all():
            raise Refusal("дата цели ряда не равна дате цели опоры")
        out = m.assign(tp=m["tp_op"])
    if (pd.to_datetime(out["tp"]) > spec.LIMIT).any() or (out["date"] > spec.LIMIT).any():
        raise Refusal("в ряду есть даты позже 2026-02-03")
    return out[["date", "ticker", "rv", "tp", "F", "f"]].reset_index(drop=True)


def _frame(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df[["date", "ticker", "rv"] + (["tp"] if "tp" in df else [])].assign(F=df[col].to_numpy(float))


def dev_h1(form: str) -> Base:
    """h1: ряд версии — геометрическое среднее зёрен. D = `H1-5.OBA`, P = `H1N.P.dev.parquet`."""
    from models_v2.gl3v.lgbm_h1a import metrics
    from models_v2.gl3v.lgbm_h1f import devcmp
    from models_v2.gl3v.lgbm_nh1 import dev, spec as s1
    ens = devcmp.saved_dev(s1.BASE)["ens"] if form == "D" else dev.load(s1.paths("P", s1.OUT)["dev"])["ens"]
    geo = metrics.geo(ens)
    return Base(1, [attach(_frame(geo, "f"), read_opora(1, spec.CUT_DEV), False)], label=form)


def dev_h5(form: str) -> Base:
    """h5: ряд версии — `G_s*` (после КЛ1 и среза) по зёрнам. D = `H5-7.SREZ.h5.dev`, P = `DEV_P.parquet`."""
    from models_v2.gl3v.lgbm_nh5 import spec as s5
    S = pd.read_parquet(s5.REF_SERIES if form == "D" else s5.series_path("P"))
    op = read_opora(5, spec.CUT_DEV)
    return Base(5, [attach(_frame(S, f"G_s{s}"), op, False) for s in spec.SEEDS], label=form)


def dev_h22(form: str, ctx=None) -> Base:
    """h22: ряд `ENS` и поправка K1 (`g2` кадра dev). D — сохранённый dev-ряд `H22-11.ENS.K`; P — члены вида из кэша (`ctx.version`). Дата цели — `tp` кадра версии."""
    from models_v2.gl3v.lgbm_nh22 import spec as s22, tables as t22
    ctx = ctx or build_ctx()
    f = t22._act(ctx)["ENS"] if form == "D" else ctx.version("P")["ENS"]
    fr = ctx.D[["date", "ticker", "rv", "tp"]].assign(F=np.asarray(f, float))
    return Base(22, [attach(fr, read_opora(22, spec.CUT_DEV), True)], g2=np.asarray(ctx.g2, float), label=form, meta={"acting": s22.ACTING["ENS"][0]})


def build_ctx(root=spec.EXT):
    from models_v2.gl3v.lgbm_h22n import panel
    from models_v2.gl3v.lgbm_nh22 import world
    return world.Ctx(root, panel.build_matrix(root)[0])


def dev_base(h: int, form: str, ctx=None) -> Base:
    if form not in ("D", "P"):
        raise Refusal(f"база {form}: допустимы D и P")
    return {1: dev_h1, 5: dev_h5}[h](form) if h != 22 else dev_h22(form, ctx)
