"""Чтение рядов членов по предикату окна выбора и расчёт М17 кандидатов. QLIKE и М17 — `lgbm_h5a.score` (над `common/evalq`, `common/m17`), смесь — `lgbm_nht5.mix`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5a import score
from models_v2.gl3v.lgbm_nht5 import mix
from models_v2.gl3v.lgbm_nht7 import spec


class WindowError(Exception):
    """В расчёт выбора попала строка вне окна (дата прогноза ≥ 2019-01-01 или цель позже 31.12.2018)."""


HARD_DATE = pd.Timestamp("2019-01-01")  # предохранитель независим от spec: правка окна в spec его не сдвигает
HARD_TP = pd.Timestamp("2018-12-31")


def in_window(df: pd.DataFrame) -> pd.Series:
    return (pd.to_datetime(df["date"]) < HARD_DATE) & (pd.to_datetime(df["tp"]) <= HARD_TP)


def check_window(df: pd.DataFrame) -> None:
    """Отказ до счёта, если хоть одна строка вне окна выбора."""
    bad = int((~in_window(df)).sum())
    if bad:
        raise WindowError(f"строк вне окна выбора (дата ≥ 2019-01-01 или цель > 2018-12-31): {bad}")


def read_member(path, tp_cond: bool = True) -> pd.DataFrame:
    """Ряд члена: предикат при чтении (parquet-фильтр) — строки 2019 года и позже в память не попадают. tp_cond=False — только дата (сверка с VIDY, в выбор не входит)."""
    flt = [("date", "<", spec.DATE_LT)] + ([("tp", "<=", spec.TP_LE)] if tp_cond else [])
    d = pd.read_parquet(path, columns=spec.COLS, filters=flt)
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    if (d["date"] >= HARD_DATE).any() or (tp_cond and (d["tp"] > HARD_TP).any()):
        raise WindowError("предикат чтения не отсёк строки вне окна выбора")
    return d.sort_values(["date", "ticker"]).reset_index(drop=True)


def frames_of(d: pd.DataFrame) -> list:
    """Кадры зёрен (date, ticker, rv, tp, G)."""
    return [d[["date", "ticker", "rv", "tp"]].assign(G=d[f"G_s{s}"].to_numpy(float)) for s in spec.SEEDS]


def load_members(tp_cond: bool = True) -> dict:
    return {m: frames_of(read_member(p, tp_cond)) for m, p in spec.PATHS.items()}


def eval_candidates(per_member: dict, check: bool = True) -> list:
    """По кандидатам: имя, число членов, М17 2017–2018, 2017, 2018, строк. С `check` — проверка окна до любого счёта."""
    if check:
        for fr in per_member.values():
            for f in fr:
                check_window(f)
    out = []
    for c in spec.candidates():
        fr = mix.candidate_frames(c, per_member, None)
        L = score.table(fr, "G")
        out.append({"cand": c.name, "n": len(c.members), "m17": score.m17_of(L, spec.YEARS),
                    "y2017": score.m17_of(L, [2017]), "y2018": score.m17_of(L, [2018]), "rows": int(len(L))})
    return out


def member_years(per_member: dict) -> dict:
    """Члены: М17 2017 и 2018 по году даты прогноза (без условия на цель, как VIDY.md)."""
    res = {}
    for m, fr in per_member.items():
        L = score.table(fr, "G")
        res[m] = (score.m17_of(L, [2017]), score.m17_of(L, [2018]))
    return res


def select(scores: dict) -> str:
    """Наименьшая М17; в пределах 0,1 % от наименьшей — меньше членов, затем меньшая М17. Видит только оценки по именам 14 кандидатов."""
    cs = {c.name: c for c in spec.candidates()}
    if set(scores) != set(cs):
        raise ValueError("оценки нужны ровно по 14 кандидатам")
    best = min(scores.values())
    group = [n for n, v in scores.items() if v <= best * (1.0 + spec.TIE_REL)]
    return min(group, key=lambda n: (len(cs[n].members), scores[n]))
