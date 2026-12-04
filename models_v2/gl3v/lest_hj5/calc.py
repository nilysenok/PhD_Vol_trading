"""LEST HJ5: ряды ступеней. Движок — закрытый `upr11.harj` (расширяющееся окно `diss`, МНК, ln(y + 1e-10), якоря `t1s5.calc.anchor`); пакет только вызывает его и проверяет.

Оценка параметров шага — только по парам с закрытой целью: у якоря a обучающие пары имеют дату ≤ 31.12.(a − 2) и цель t⁺ раньше 1 января года a (`pit_problems`, вызывается перед каждым расчётом).
Окно full кончается 31.12.2025: панель обрезается сразу после загрузки (сырая панель проекта доходит до 02.2026), кадр с датой позже — отказ (`guard_dates`).
КЛ: новые ступени и варианты `.0` — КЛ0 (ряд сырой); записанные — правило (24) на собственном ряде на dev (`lad.kl_pick`), на full — та же КЛ."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.stat import series as sser
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.upr8 import evalr as E
from models_v2.gl3v.upr11 import harj as H11, lad, spec as S11

from . import spec as S

LAST = pd.Timestamp(S.LAST_DATE)
FILES = {"E2P6": ("T1/T1S7.h5.Z.E2P6.KL0.dev.parquet", "T1/T1S7.h5.Z.E2P6.KL1.full.parquet"),
         "E1": ("T1/T1c10.E1.KL0.dev.h5.parquet", "T1/T1c10.E1.KL1.full.h5.parquet")}  # сырой dev; full — f / c из файла с КЛ1 (как `fix_h_s2._t1s2_r1`)


class Beyond2025(Exception):
    """В кадре есть дата позже 31.12.2025: выборка 2026 не открывается."""


def guard_dates(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    if len(df) and pd.to_datetime(df[col]).max() > LAST:
        raise Beyond2025(f"дата {pd.to_datetime(df[col]).max().date()} позже {S.LAST_DATE}")
    return df


def _cfg() -> dict:
    return engine.cfg_full({"timing": "d0", "jump": "none", "het": "pool"})


def pit_problems(p: pd.DataFrame, k: int) -> list:
    """Обучающие пары каждого якоря (прогрев 2016 и годы full): дата ≤ 31.12.(a − 2) и цель t⁺ < 1 января года a. `harj.train_rows` берётся по имени модуля (подмена видна)."""
    pr, bad = data.pairs(p, S.H), []
    for a in H11.anchors_in(k, (2016,) + tuple(S.FULL_YEARS)):
        tr, _ = H11.train_rows(pr, _cfg(), a)
        if not len(tr):
            bad.append(f"якорь {a}: нет обучающих пар")
        elif pr.loc[tr, "tp"].max() >= pd.Timestamp(a, 1, 1) or pr.loc[tr, "date"].max() > pd.Timestamp(a - 2, 12, 31):
            bad.append(f"якорь {a}: в обучении цель t⁺ {pr.loc[tr, 'tp'].max().date()} (граница — 1 января {a})")
    return bad


class Engine:
    """Кэш панелей, сырых рядов групп и итоговых кадров ступеней (КЛ записанных — на dev, правилом (24))."""

    def __init__(self) -> None:
        self.panels, self.raws, self.picks = {}, {}, {}

    def panel(self, scope: str) -> pd.DataFrame:
        if scope not in self.panels:
            p = H11.panel(scope)
            self.panels[scope] = guard_dates(p[p["date"] <= LAST].reset_index(drop=True))
        return self.panels[scope]

    def raw(self, group: str, scope: str) -> pd.DataFrame:
        key = (group, scope)
        if key not in self.raws:
            if group in FILES:
                fr = self._file_raw(group, scope)
            else:
                cfg = S.cfg_of(group)
                bad = pit_problems(self.panel(scope), cfg.k)
                if bad:
                    raise SystemExit(f"{group} {scope}: «закрыто + 1»: {bad}")
                fr = H11.series_of(cfg, scope, p=self.panel(scope))
            self.raws[key] = guard_dates(fr)
        return self.raws[key]

    @staticmethod
    def _file_raw(group: str, scope: str) -> pd.DataFrame:
        f_dev, f_full = FILES[group]
        if scope == "dev":
            return sser.read_frame(E.R / f_dev)
        d = pd.read_parquet(E.R / f_full, filters=[("date", "<=", LAST)])
        d = d.assign(f=d["f"] / d["c"], date=pd.to_datetime(d["date"]))  # сырой ряд = f / c
        return d[d["date"].dt.year.between(2017, LAST.year)][["date", "ticker", "rv", "f"]].reset_index(drop=True)

    def final(self, st: S.Step, window: str) -> pd.DataFrame:
        """Итоговый кадр ступени в окне dev | full (с её КЛ)."""
        if st.kind in ("base", "exact"):
            return guard_dates(E.ref_frames(S.CELL, "base" if st.kind == "base" else "exact", window)[0])
        raw = self.raw(st.raw, window)
        if st.kind in ("new", "k0"):
            return raw
        if st.name not in self.picks:  # КЛ выбирается один раз, на dev
            pick, _, fin = lad.kl_pick(self.raw(st.raw, "dev"), S.H, S11.kls_of(S.cfg_of(st.raw)))
            self.picks[st.name] = (pick, fin)
        pick, fin = self.picks[st.name]
        if window == "dev":
            return fin
        return raw if pick == "KL0" else E.kl_of_full(S.CELL, raw, pick)[0]

    def pick(self, st: S.Step) -> str:
        if st.kind == "rec":
            self.final(st, "dev")
            return self.picks[st.name][0]
        return st.kl


def read_series(path) -> pd.DataFrame:
    return guard_dates(sser.read_frame(path))


def same_frames(a: pd.DataFrame, b: pd.DataFrame, tol: float = 1e-9) -> float:
    """Максимум |f_a − f_b| на общих ключах (date, ticker); NaN — если множества ключей разные."""
    m = a.merge(b, on=["date", "ticker"], suffixes=("", "_b"))
    if len(m) != len(a) or len(m) != len(b):
        return float("nan")
    return float(np.abs(m["f"] - m["f_b"]).max())
